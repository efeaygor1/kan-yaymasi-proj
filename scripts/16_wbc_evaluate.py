"""H3 step 3: score the models trained on Colab on EVERY test set, on this machine (CPU).

Why here and not on Colab: scoring needs no GPU, and the test sets do not have to be uploaded.
Colab only sees the train and validation crops, so test images cannot influence the training.

Input : DATA_ROOT/models/lokosit_h3/<model>.pt   (weights/ folder of lokosit_h3.zip / lokosit_renkart.zip)
        PROCESSED/wbc_224/                       (scripts/15_wbc_prepare.py)
Output: tables/wbc_scores.csv                    every model x test set x normalisation
        tables/wbc_cross_dataset.csv             the H3 table: accuracy / macro F1, none vs normalised
        figures/wbc_confusion_<model>.png        confusion matrices
Usage : python scripts/16_wbc_evaluate.py [--limit N]   (--limit: N crops per set, quick check only)
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import wbc  # noqa: E402
from src.config import DATA_ROOT, FIGURES, PROCESSED, SEED, TABLES  # noqa: E402

# H3 baselines + retrained with colour augmentation (_renkart) / colour + scale augmentation (_renkolcek)
MODELS = ["efficientnet_b0", "densenet121", "efficientnet_b0_renkart", "densenet121_renkart",
          "efficientnet_b0_renkolcek"]
DATA = PROCESSED / "wbc_224"
WEIGHTS = DATA_ROOT / "models" / "lokosit_h3"
PANELS = [("Raabin TestA", "none"), ("Raabin Test-B (başka kamera)", "none"),
          ("PBC (başka laboratuvar)", "none"), ("PBC (başka laboratuvar)", "reinhard"),
          ("PBC (başka laboratuvar)", "histmatch")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only N crops per set (quick check, results not saved)")
    args = ap.parse_args()
    manifest = pd.read_csv(DATA / "manifest.csv")
    if args.limit:
        manifest = manifest.sample(frac=1, random_state=SEED).groupby("set").head(args.limit)
    targets = dict(np.load(DATA / "colour_targets.npz"))
    device = torch.device("cpu")

    tables = []
    for name in MODELS:
        w = WEIGHTS / f"{name}.pt"
        if not w.exists():
            print(f"{w} yok, atlanıyor")
            continue
        model = wbc.build_model(name.split("_ren")[0], pretrained=False)
        model.load_state_dict(torch.load(w, map_location=device))
        model.to(device)
        sc, probs = wbc.evaluate(model, DATA, manifest, targets, device, batch=64, workers=4)
        sc.insert(0, "model", name)
        print(sc.to_string(index=False), flush=True)
        tables.append(sc)
        if not args.limit:
            wbc.confusion_figure(probs, sc, PANELS, name, FIGURES / f"wbc_confusion_{name}.png")
    if not tables or args.limit:
        return
    scores = pd.concat(tables, ignore_index=True)
    scores.to_csv(TABLES / "wbc_scores.csv", index=False)
    # H3 table: rows = test set, columns = model x normalisation
    cross = scores.pivot_table(index="test_set", columns=["model", "norm"], values=["accuracy_%", "macro_F1_%"],
                               sort=False)
    cross.to_csv(TABLES / "wbc_cross_dataset.csv")
    print(cross.round(1).to_string())


if __name__ == "__main__":
    main()
