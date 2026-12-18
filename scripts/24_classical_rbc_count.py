"""Classical red blood cell count vs the YOLO detector (same test images, same counting rule).

Classical pipeline (src/rbc_segmentation.segment_rbc, no training, no detector):
green channel + median filter -> Otsu -> opening + hole filling -> WBC removal (Lab) ->
distance transform + watershed. One watershed region = one red cell.
Two variants: two-class Otsu (as tuned on Chula for H4) and three-class (multi-level) Otsu,
which was chosen on the TXL-PBC VALIDATION split (error 50.8 -> 35.6 %; closing the broken
pallor rings before hole filling was also tried there and made it worse: 56-66 %).
Cells cut by the image edge: the SAME rule as the detector's count (src/detection.counted_rbc,
min_visible = EDGE_MIN_VISIBLE), applied to the bounding box of each region. Nothing is tuned
on the test images.

Why: the course's segmentation tools alone already give a count; the comparison shows what the
trained detector adds (and where the classical one fails: overlapping cells, cells stuck to a WBC).

Output: tables/rbc_count_classical_vs_yolo.csv  per test set: error_% / total_error_% of both
        tables/rbc_count_classical_per_image.csv
        figures/rbc_count_classical_vs_yolo.png  true vs counted per image, both methods
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from skimage.measure import regionprops  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, PROCESSED, TABLES  # noqa: E402
from src.datasets import load_rgb  # noqa: E402
from src.detection import CLASSES, EDGE_MIN_VISIBLE, counted_rbc, gt_counts, list_split  # noqa: E402
from src.pipeline import SmearAnalyzer  # noqa: E402
from src.rbc_segmentation import segment_rbc  # noqa: E402

TXL = PROCESSED / "txlpbc_yolo"
RBC = CLASSES.index("RBC")
METHODS = {"classical": "klasik: Otsu + watershed", "classical_multi": "klasik: çok düzeyli Otsu + watershed",
           "yolo": "YOLO tespiti"}


def classical_count(rgb, multi_otsu=False):
    labels = segment_rbc(rgb, multi_otsu)["labels"]
    boxes = np.array([[p.bbox[1], p.bbox[0], p.bbox[3], p.bbox[2]] for p in regionprops(labels)], float)
    return int(counted_rbc(boxes, rgb.shape).sum()) if len(boxes) else 0


def yolo_count(system, rgb):
    d = system.detect(rgb)
    return int(counted_rbc(d.loc[d.cls == "RBC", ["x1", "y1", "x2", "y2"]].to_numpy(), rgb.shape).sum())


def err(pred, true):
    has = true > 0
    return {"images": len(true), "true_cells": int(true.sum()),
            "error_%": round(float(100 * (np.abs(pred - true)[has] / true[has]).mean()), 2),
            "total_error_%": round(float(100 * abs(pred.sum() - true.sum()) / true.sum()), 2)}


def main():
    system = SmearAnalyzer(load_rbc=False)
    test = list_split(TXL / "images" / "test")
    sources = {s: {p.name for p in list_split(TXL / f"test_{s}.txt")} for s in ("BCCD", "BCDD", "PBC", "Raabin-WBC")}
    true = gt_counts(test)[:, RBC]
    rows = []
    for p, t in zip(test, true):
        rgb = load_rgb(p)
        src = next((s for s, names in sources.items() if p.name in names), "?")
        rows.append({"image": p.name, "source": src, "true": int(t),
                     "classical": classical_count(rgb), "classical_multi": classical_count(rgb, True),
                     "yolo": yolo_count(system, rgb)})
    per = pd.DataFrame(rows)
    per.to_csv(TABLES / "rbc_count_classical_per_image.csv", index=False)

    out = []
    groups = [("TXL-PBC test", per)] + [(f"TXL-PBC test, kaynak {s}", g) for s, g in per.groupby("source")]
    for name, g in groups:
        for method in METHODS:
            out.append({"test_set": name, "method": METHODS[method],
                        **err(g[method].to_numpy(), g.true.to_numpy())})
    out = pd.DataFrame(out)
    out.to_csv(TABLES / "rbc_count_classical_vs_yolo.csv", index=False)
    print(out.to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True, sharey=True)
    lim = per[["true", *METHODS]].to_numpy().max() * 1.05
    for ax, m in zip(axes, METHODS):
        for s, g in per.groupby("source"):
            ax.scatter(g.true, g[m], s=14, alpha=0.7, label=s)
        ax.plot([0, lim], [0, lim], "k--", lw=1)
        r = out[(out.test_set == "TXL-PBC test") & (out.method == METHODS[m])].iloc[0]
        ax.set_title(f"{METHODS[m]}\ngörüntü başına hata %{r['error_%']:.1f}", fontsize=11)
        ax.set_xlabel("gerçek eritrosit sayısı")
    axes[0].set_ylabel("sayılan eritrosit")
    axes[-1].legend(title="kaynak", fontsize=8)
    fig.suptitle("Eritrosit sayımı, TXL-PBC test (aynı kenar kuralı)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES / "rbc_count_classical_vs_yolo.png", dpi=130)


if __name__ == "__main__":
    main()
