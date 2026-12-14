"""H4 step 3b: fine-tune an ImageNet-pretrained ResNet-18 on RBC crops (CPU).

Folds (image-level, from tables/chula_split.csv):
  train = folds 2,3,4   val = fold 1 (pick best epoch)   test = fold 0 (only reported, never used to choose)
Augmentation: flips + 90-degree rotations (a cell's orientation does not change its class) and
mild brightness/contrast jitter (makes it harder to memorise the stain of one image).
NO scale augmentation: size is diagnostic (microcyte / macrocyte).
Class-weighted cross-entropy: rare classes count as much as Normal (same idea as the RF).

Outputs
  DATA_ROOT/models/rbc_resnet18.pt        best weights (by val macro F1)
  tables/rbc_cnn_log.csv                  loss / val macro F1 per epoch
  tables/rbc_cnn_probs.npz                softmax probabilities for val and test (for the hybrid)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torchvision.models import ResNet18_Weights, resnet18

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_ROOT, PROCESSED, SEED, TABLES  # noqa: E402

EPOCHS = 12
BATCH = 128
LR = 1e-3
TRAIN_FOLDS, VAL_FOLD, TEST_FOLD = (2, 3, 4), 1, 0
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # ImageNet statistics (the
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)   # pretrained net expects them)


def to_tensor(x):
    return (torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0 - MEAN) / STD


def augment(xb, gen):
    if torch.rand(1, generator=gen) < 0.5:
        xb = xb.flip(3)
    if torch.rand(1, generator=gen) < 0.5:
        xb = xb.flip(2)
    xb = torch.rot90(xb, int(torch.randint(0, 4, (1,), generator=gen)), dims=(2, 3))
    n = xb.shape[0]
    contrast = 1 + 0.2 * (torch.rand(n, 1, 1, 1, generator=gen) - 0.5)
    bright = 0.2 * (torch.rand(n, 1, 1, 1, generator=gen) - 0.5)
    return xb * contrast + bright


@torch.no_grad()
def predict(model, x):
    model.eval()
    out = [torch.softmax(model(to_tensor(x[i:i + 512])), 1) for i in range(0, len(x), 512)]
    return torch.cat(out).numpy()


def main():
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    d = np.load(PROCESSED / "chula_crops.npz")
    x, y, fold = d["x"], d["y"], d["fold"]
    n_cls = int(y.max()) + 1
    tr = np.isin(fold, TRAIN_FOLDS)
    va, te = fold == VAL_FOLD, fold == TEST_FOLD
    xtr, ytr = to_tensor(x[tr]), torch.from_numpy(y[tr]).long()
    print(f"train {tr.sum()}  val {va.sum()}  test {te.sum()}  classes {n_cls}")

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)  # downloads ~45 MB once
    model.fc = nn.Linear(model.fc.in_features, n_cls)          # new head for our classes
    counts = np.bincount(y[tr], minlength=n_cls)
    w = torch.tensor(len(ytr) / (n_cls * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    steps = EPOCHS * int(np.ceil(len(ytr) / BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps)

    out_dir = DATA_ROOT / "models"
    out_dir.mkdir(exist_ok=True)
    best, log = -1.0, []
    for ep in range(1, EPOCHS + 1):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(len(ytr), generator=gen)
        tot = 0.0
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            loss = loss_fn(model(augment(xtr[idx], gen)), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(idx)
        pv = predict(model, x[va])
        f1 = f1_score(y[va], pv.argmax(1), average="macro")
        log.append({"epoch": ep, "train_loss": round(tot / len(ytr), 4), "val_macro_F1": round(100 * f1, 2),
                    "sec": round(time.perf_counter() - t0)})
        print(log[-1], flush=True)
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), out_dir / "rbc_resnet18.pt")
    pd.DataFrame(log).to_csv(TABLES / "rbc_cnn_log.csv", index=False)

    model.load_state_dict(torch.load(out_dir / "rbc_resnet18.pt"))
    pv, pt = predict(model, x[va]), predict(model, x[te])
    np.savez(TABLES / "rbc_cnn_probs.npz", val_row=d["row"][va], val_prob=pv, test_row=d["row"][te], test_prob=pt)
    print(f"best val macro F1 {100 * best:.1f} | test macro F1 {100 * f1_score(y[te], pt.argmax(1), average='macro'):.1f}")


if __name__ == "__main__":
    main()
