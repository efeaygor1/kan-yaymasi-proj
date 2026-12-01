"""Exploratory data analysis for all datasets (Week 1).

Outputs (outputs/tables, outputs/figures):
  datasets_overview.csv     - image count, resolutions, format, classes
  class_distribution.png    - detection boxes / RBC classes / WBC classes
  color_samples.png         - example images side by side (stain differences)
  color_lab_scatter.png     - per-image mean colour in Lab (a*, b*) per dataset
  color_lab_stats.csv       - mean L*, a*, b* per dataset
"""
import random
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, SEED, TABLES  # noqa: E402
from src.datasets import (ALL_SETS, NICE, chula_cell_counts, crop_label, det_label_dir,  # noqa: E402
                          list_images, load_rgb, raabin_subset, yolo_box_counts)
from src.preprocessing import lab_stats  # noqa: E402

COMMON_WBC = ["neutrophil", "lymphocyte", "monocyte", "eosinophil", "basophil"]
COLORS = {"bccd": "#1f77b4", "txlpbc": "#ff7f0e", "chula": "#2ca02c", "raabin": "#d62728", "pbc": "#9467bd"}
N_COLOR = 200  # images per dataset for colour statistics


def overview():
    rows = []
    for ds in ALL_SETS:
        paths = list_images(ds)
        sizes = Counter(Image.open(p).size for p in paths)
        top = ", ".join(f"{w}x{h} ({n})" for (w, h), n in sizes.most_common(3))
        rows.append({"dataset": NICE[ds], "images": len(paths), "distinct_sizes": len(sizes),
                     "most_common_sizes": top,
                     "formats": ", ".join(sorted({p.suffix.lower() for p in paths}))})
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "datasets_overview.csv", index=False)
    print(df.to_string(index=False))


def class_distribution():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    # (a) detection sets
    det = pd.DataFrame({NICE[d]: yolo_box_counts(det_label_dir(d)) for d in ["bccd", "txlpbc"]})
    det.to_csv(TABLES / "det_box_counts.csv")
    det.plot.bar(ax=axes[0], rot=0, color=[COLORS["bccd"], COLORS["txlpbc"]])
    axes[0].set_title("Tespit setleri: kutu sayısı"); axes[0].set_ylabel("kutu")
    # (b) Chula RBC classes
    cc, labelled = chula_cell_counts()
    cs = pd.Series(cc).sort_values(ascending=False)
    cs.to_csv(TABLES / "chula_cell_counts.csv", header=["cells"])
    cs.plot.bar(ax=axes[1], color=COLORS["chula"])
    axes[1].set_yscale("log"); axes[1].set_title(f"Chula-RBC-12: hücre sınıfı (log), {labelled} etiketli görüntü")
    # (c) WBC classes in Raabin (train/testA/testB) and PBC
    wbc = {}
    for ds in ["raabin", "pbc"]:
        wbc[NICE[ds]] = Counter(crop_label(p) for p in list_images(ds))
    raabin_sub = Counter((raabin_subset(p), crop_label(p)) for p in list_images("raabin"))
    pd.Series(raabin_sub).unstack(0).to_csv(TABLES / "raabin_subsets.csv")
    w = pd.DataFrame(wbc).fillna(0).astype(int)
    w.to_csv(TABLES / "wbc_class_counts.csv")
    w.loc[COMMON_WBC].plot.bar(ax=axes[2], rot=20, color=[COLORS["raabin"], COLORS["pbc"]])
    axes[2].set_title("Lökosit setleri: ortak 5 sınıf")
    fig.tight_layout(); fig.savefig(FIGURES / "class_distribution.png", dpi=150); plt.close(fig)
    print(det, "\n", cs, "\n", w)


def color_analysis():
    rng = random.Random(SEED)
    rows, samples = [], {}
    for ds in ALL_SETS:
        paths = rng.sample(list_images(ds), N_COLOR)
        samples[ds] = paths[:3]
        for p in paths:
            m, s = lab_stats(load_rgb(p))
            rows.append({"dataset": ds, "L": m[0], "a": m[1], "b": m[2], "L_std": s[0]})
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "color_lab_per_image.csv", index=False)
    stats = df.groupby("dataset")[["L", "a", "b", "L_std"]].agg(["mean", "std"]).round(2)
    stats.index = [NICE[i] for i in stats.index]
    stats.to_csv(TABLES / "color_lab_stats.csv")
    print(stats)

    fig, ax = plt.subplots(figsize=(6, 5))
    for ds in ALL_SETS:
        d = df[df.dataset == ds]
        ax.scatter(d.a, d.b, s=8, alpha=.5, color=COLORS[ds], label=NICE[ds])
    ax.set_xlabel("ortalama a* (yeşil - kırmızı)"); ax.set_ylabel("ortalama b* (mavi - sarı)")
    ax.set_title("Görüntü başına ortalama renk (Lab)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "color_lab_scatter.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(2, len(ALL_SETS), figsize=(3 * len(ALL_SETS), 5.6))
    for j, ds in enumerate(ALL_SETS):
        for i in range(2):
            axes[i, j].imshow(load_rgb(samples[ds][i])); axes[i, j].axis("off")
        axes[0, j].set_title(NICE[ds], fontsize=11)
    fig.tight_layout(); fig.savefig(FIGURES / "color_samples.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    overview(); class_distribution(); color_analysis()
