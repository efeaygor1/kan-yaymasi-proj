"""H5 step 1b: train the RBC classifier of the full system (Random Forest + ResNet-18 + hybrid weight).

Same image-level folds as H4 (scripts/11, 13, 14): train = folds 2,3,4,
validation = fold 1 (best epoch and hybrid weight), test = fold 0 (only reported).
Two things differ: the cells come from the full system (scripts/17), and the CNN sees the light
transmission of the cell alone instead of a colour crop (see cell_patches in src/pipeline.py).
Training recipe (compared on the VALIDATION fold only, CNN alone, macro F1):
  crops at native resolution, 80 px instead of 96 -> 64 px                              69.2 -> 73.2
  24 epochs, milder class weights (square root), label smoothing, averaged weights      73.2 -> 79.0
  averaged weights (EMA): the saved network is a running mean of the weights of the last ~100 steps.
  Single epochs jump between 45 and 79 %, the mean is stable.
Augmentation: flips, 90-degree rotations, and value ** k with k in 0.8 .. 1.25. By Beer-Lambert's law
the power k scales the amount of stain, so this imitates weaker and stronger staining.

Outputs: DATA_ROOT/models/rbc_system_resnet18.pt, rbc_system_rf.joblib
         tables/rbc_system_log.csv, rbc_system_compare.csv, rbc_system_per_class.csv
"""
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torchvision.models import ResNet18_Weights, resnet18

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import DATA_ROOT, PROCESSED, SEED, TABLES  # noqa: E402
from src.datasets import CHULA_CLASSES  # noqa: E402
from src.pipeline import patches_to_input  # noqa: E402

rf_mod = __import__("11_rbc_classify_rf")
EPOCHS, BATCH, LR = 24, 128, 1e-3
EMA_DECAY = 0.99


def augment(x):
    if torch.rand(1) < 0.5:
        x = x.flip(2)
    if torch.rand(1) < 0.5:
        x = x.flip(1)
    x = torch.rot90(x, int(torch.randint(0, 4, (1,))), dims=(1, 2))
    return x ** torch.exp(torch.empty(len(x), 1, 1).uniform_(np.log(0.8), np.log(1.25)))


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([torch.softmax(model(patches_to_input(x[i:i + 512])), 1) for i in range(0, len(x), 512)]).numpy()


def main():
    torch.manual_seed(SEED)
    df = pd.read_csv(TABLES / "rbc_system_cells.csv")
    x = torch.from_numpy(np.load(PROCESSED / "chula_system.npz")["x"]).float() / 255
    y, n_cls = df.label.to_numpy(), len(CHULA_CLASSES)
    tr, va, te = df.fold.isin((2, 3, 4)).to_numpy(), (df.fold == 1).to_numpy(), (df.fold == 0).to_numpy()
    print(f"train {tr.sum()}  val {va.sum()}  test {te.sum()}")

    rf = rf_mod.make_model().fit(df.loc[tr, rf_mod.FEATURES].to_numpy(), y[tr])

    def rf_prob(m):
        p = np.zeros((m.sum(), n_cls))
        p[:, rf.classes_] = rf.predict_proba(df.loc[m, rf_mod.FEATURES].to_numpy())
        return p

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, n_cls)
    counts = np.bincount(y[tr], minlength=n_cls)
    weight = np.sqrt(tr.sum() / (n_cls * np.maximum(counts, 1)))      # rare classes count more, but not fully
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weight, dtype=torch.float32), label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    xtr, ytr = x[tr], torch.from_numpy(y[tr]).long()
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * int(np.ceil(len(ytr) / BATCH)))
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY), use_buffers=True)
    path, best, log = DATA_ROOT / "models" / "rbc_system_resnet18.pt", -1.0, []
    for ep in range(1, EPOCHS + 1):
        t0, tot = time.perf_counter(), 0.0
        model.train()
        for idx in torch.randperm(len(ytr)).split(BATCH):
            loss = loss_fn(model(patches_to_input(augment(xtr[idx]))), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            ema.update_parameters(model)
            tot += loss.item() * len(idx)
        f1 = f1_score(y[va], predict(ema.module, x[va]).argmax(1), average="macro")
        log.append({"epoch": ep, "train_loss": round(tot / len(ytr), 4), "val_macro_F1": round(100 * f1, 2),
                    "sec": round(time.perf_counter() - t0)})
        print(log[-1], flush=True)
        if f1 > best:
            best = f1
            torch.save(ema.module.state_dict(), path)
    pd.DataFrame(log).to_csv(TABLES / "rbc_system_log.csv", index=False)
    model.load_state_dict(torch.load(path))

    cnn_va, cnn_te, rf_va, rf_te = predict(model, x[va]), predict(model, x[te]), rf_prob(va), rf_prob(te)
    ws = np.round(np.arange(0, 1.01, 0.05), 2)
    w = float(ws[int(np.argmax([f1_score(y[va], (w * cnn_va + (1 - w) * rf_va).argmax(1), average="macro") for w in ws]))])
    joblib.dump({"model": rf, "features": rf_mod.FEATURES, "w": w}, DATA_ROOT / "models" / "rbc_system_rf.joblib", compress=3)

    np.savez_compressed(TABLES / "rbc_system_probs.npz", test=w * cnn_te + (1 - w) * rf_te, cnn_val=cnn_va, rf_val=rf_va)
    print("validation macro F1 of the hybrid:", round(100 * f1_score(y[va], (w * cnn_va + (1 - w) * rf_va).argmax(1), average="macro"), 2))
    preds = {"RF": rf_te.argmax(1), "CNN": cnn_te.argmax(1), f"Hibrit (w={w})": (w * cnn_te + (1 - w) * rf_te).argmax(1)}
    comp = pd.DataFrame([{"yöntem": k, "test_macro_F1": round(100 * f1_score(y[te], p, average="macro"), 1),
                          "test_accuracy": round(100 * accuracy_score(y[te], p), 1)} for k, p in preds.items()])
    comp.to_csv(TABLES / "rbc_system_compare.csv", index=False)
    print(comp.to_string(index=False))
    labels = sorted(set(y[te]))
    per = pd.DataFrame({k: 100 * f1_score(y[te], p, labels=labels, average=None) for k, p in preds.items()},
                       index=[CHULA_CLASSES[c] for c in labels]).round(1)
    per.insert(0, "n", [int((y[te] == c).sum()) for c in labels])
    per.sort_values("n", ascending=False).to_csv(TABLES / "rbc_system_per_class.csv")
    print(per.to_string())


if __name__ == "__main__":
    main()
