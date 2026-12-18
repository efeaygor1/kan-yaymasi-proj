"""Figure: what the colour (stain) augmentation of the WBC training does.

Row 1: one Raabin training crop per class, as it is.
Rows 2-4: the same crops after lab_colour_jitter (random Lab shift + contrast), i.e. what the
network sees during the '_renkart' training. Last row: PBC crops of the same classes (another
lab, never used in training) for comparison only; PBC was NOT used to choose the ranges.

Output: figures/wbc_colour_aug_examples.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import wbc  # noqa: E402
from src.config import FIGURES, PROCESSED, SEED  # noqa: E402

DATA = PROCESSED / "wbc_224"
TR = {"neutrophil": "nötrofil", "lymphocyte": "lenfosit", "monocyte": "monosit",
      "eosinophil": "eozinofil", "basophil": "bazofil"}


def main():
    m = pd.read_csv(DATA / "manifest.csv")
    rng = np.random.RandomState(SEED)
    rows = ["Raabin (ham)", "renk artırımı 1", "renk artırımı 2", "renk artırımı 3", "PBC (yalnız karşılaştırma)"]
    fig, axes = plt.subplots(len(rows), len(wbc.CLASSES), figsize=(2.1 * len(wbc.CLASSES), 2.2 * len(rows)))
    for j, cls in enumerate(wbc.CLASSES):
        tr = m[(m.set == "raabin_train") & (m.cls == cls)].sample(1, random_state=SEED).file.iloc[0]
        pb = m[(m.set == "pbc") & (m.cls == cls)].sample(1, random_state=SEED).file.iloc[0]
        im = wbc.read_rgb(DATA / tr)
        ims = [im] + [wbc.lab_colour_jitter(im, rng) for _ in range(3)] + [wbc.read_rgb(DATA / pb)]
        for i, x in enumerate(ims):
            ax = axes[i, j]
            ax.imshow(x)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(TR[cls], fontsize=11)
            if j == 0:
                ax.set_ylabel(rows[i], fontsize=9)
    fig.suptitle("Lab uzayında renk artırımı: aynı hücre, farklı boyalar", fontsize=12)
    fig.tight_layout()
    out = FIGURES / "wbc_colour_aug_examples.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
