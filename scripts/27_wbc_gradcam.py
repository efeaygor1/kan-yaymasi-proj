"""Grad-CAM figure: where does the WBC classifier look?

One crop per class from Raabin TestA (the training lab) and one from PBC (another lab, Reinhard-
normalised as in the prototype). Crops are drawn at random with a fixed seed (not picked by hand),
so wrong predictions show up too. For each model: heat map over the crop + predicted class.

A good model looks at the white cell (nucleus, granules); a model that looks at the background
or at the red cells around it has learned a shortcut.

Usage : python scripts/27_wbc_gradcam.py [model ...]     (default: efficientnet_b0)
Output: figures/wbc_gradcam_<models>.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import wbc  # noqa: E402
from src.config import DATA_ROOT, FIGURES, PROCESSED, SEED  # noqa: E402

DATA = PROCESSED / "wbc_224"
WEIGHTS = DATA_ROOT / "models" / "lokosit_h3"
TR = {"neutrophil": "nötrofil", "lymphocyte": "lenfosit", "monocyte": "monosit",
      "eosinophil": "eozinofil", "basophil": "bazofil"}
SETS = [("raabin_testA", "Raabin", "none"), ("pbc", "PBC", "reinhard")]


def load(name):
    m = wbc.build_model(name.split("_ren")[0], pretrained=False)
    m.load_state_dict(torch.load(WEIGHTS / f"{name}.pt", map_location="cpu"))
    return m.eval()


def main():
    names = sys.argv[1:] or ["efficientnet_b0"]
    models = {n: load(n) for n in names}
    manifest = pd.read_csv(DATA / "manifest.csv")
    targets = dict(np.load(DATA / "colour_targets.npz"))
    cols = [(s, short, norm, n) for s, short, norm in SETS for n in [None, *names]]
    fig, axes = plt.subplots(len(wbc.CLASSES), len(cols), figsize=(2.3 * len(cols), 2.5 * len(wbc.CLASSES)))
    for i, cls in enumerate(wbc.CLASSES):
        for s, short, norm in SETS:
            f = manifest[(manifest.set == s) & (manifest.cls == cls)].sample(1, random_state=SEED).file.iloc[0]
            im = wbc.normalise(wbc.read_rgb(DATA / f), norm, targets)
            x = wbc.to_input(torch.from_numpy(im[None].copy()), torch.device("cpu"))
            for j, (s2, short2, _, n) in enumerate(cols):
                if s2 != s:
                    continue
                ax = axes[i, j]
                ax.imshow(im)
                if n is None:
                    ax.set_title(f"{short}: {TR[cls]}", fontsize=9)
                else:
                    cam, prob = wbc.grad_cam(models[n], x)
                    pred = wbc.CLASSES[int(prob.argmax())]
                    ax.imshow(cam, cmap="jet", alpha=0.45)
                    ax.set_title(f"{n}\n→ {TR[pred]} %{100 * prob.max():.0f}", fontsize=8,
                                 color="black" if pred == cls else "red")
                ax.axis("off")
    fig.suptitle("Grad-CAM: modelin karar verirken baktığı bölgeler (kırmızı başlık = yanlış tahmin)", fontsize=11)
    fig.tight_layout()
    out = FIGURES / f"wbc_gradcam_{'_'.join(names)}.png"
    fig.savefig(out, dpi=100)
    print(out)


if __name__ == "__main__":
    main()
