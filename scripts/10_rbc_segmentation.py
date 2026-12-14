"""H4 step 1: classical RBC segmentation on Chula-RBC-12 and its evaluation.

Chula gives one POINT per labelled cell (x, y, class), not a mask, and not every cell
in an image is labelled. So we can measure:
  - hit rate   : % of labelled points that fall inside a segmented cell
  - split rate : % of labelled points whose segment contains no other labelled point
                 (if two points share a segment, two touching cells were not separated)
We can NOT measure false positives (an unlabelled segment may be a real, unlabelled cell).

Outputs
  figures/rbc_seg_steps.png        step-by-step panels for a few images
  tables/rbc_seg_eval.csv          hit / split rate overall and per class
  tables/rbc_cells_labelled.csv    measurements of every segment matched to exactly one
                                   labelled point  -> training table for the classifiers
"""
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, RAW, TABLES  # noqa: E402
from src.datasets import CHULA_CLASSES, load_rgb  # noqa: E402
from src.rbc_segmentation import match_points, measure_cells, segment_rbc  # noqa: E402

IMG_DIR = RAW / "chula" / "Dataset"
LBL_DIR = RAW / "chula" / "Label"
FIG_IDS = ["1", "200", "523", "97"]  # normal, burr cells, WBC present, WBC + target cells


def load_points(stem):
    f = LBL_DIR / f"{stem}.txt"
    if not f.exists():
        return None
    pts = [tuple(int(v) for v in line.split()[:3]) for line in f.read_text().split("\n") if len(line.split()) >= 3]
    return pts


def overlay(rgb, labels, wbc=None, points=None):
    out = rgb.copy()
    edges = cv2.morphologyEx((labels > 0).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    # watershed lines: pixels whose label differs from a neighbour
    lines = np.zeros_like(edges)
    lines[:, 1:] |= (labels[:, 1:] != labels[:, :-1]) & (labels[:, 1:] > 0) & (labels[:, :-1] > 0)
    lines[1:, :] |= (labels[1:, :] != labels[:-1, :]) & (labels[1:, :] > 0) & (labels[:-1, :] > 0)
    out[edges] = (0, 220, 0)
    out[lines] = (255, 255, 0)
    if wbc is not None and wbc.any():
        wedge = cv2.morphologyEx(wbc.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        out[wedge] = (255, 0, 255)
    if points:
        for (x, y, _), (sid, n) in zip(points, match_points(labels, points)):
            col = (0, 0, 255) if sid and n == 1 else (255, 0, 0)  # blue ok, red = missed / merged
            cv2.circle(out, (x, y), 4, col, -1)
    return out


def step_figure():
    fig, axes = plt.subplots(len(FIG_IDS), 5, figsize=(17, 3.0 * len(FIG_IDS)))
    titles = ["1) Orijinal", "2) Yeşil kanal + Otsu", "3) Delik doldurma\n(gri: merkezî solukluk)",
              "4) Mesafe dönüşümü", "5) Watershed + lökosit çıkarma"]
    for row, stem in enumerate(FIG_IDS):
        rgb = load_rgb(IMG_DIR / f"{stem}.jpg")
        res = segment_rbc(rgb)
        g = cv2.medianBlur(rgb[:, :, 1], 5)
        _, otsu = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        filled_vis = res["filled"].astype(float)
        filled_vis[res["pallor"]] = 0.5
        dist = cv2.distanceTransform((res["labels"] > 0).astype(np.uint8), cv2.DIST_L2, 5)
        panels = [rgb, otsu, filled_vis, dist, overlay(rgb, res["labels"], res["wbc"], load_points(stem))]
        for col, im in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(im, cmap="gray" if col in (1, 2) else ("magma" if col == 3 else None))
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(titles[col], fontsize=10)
        axes[row, 0].set_ylabel(f"{stem}.jpg  (r≈{res['radius']:.0f}px)", fontsize=9)
    fig.text(0.5, 0.005, "Sütun 5: yeşil = hücre sınırı, sarı = watershed kesim çizgisi, mor = lökosit (çıkarıldı); "
             "mavi nokta = etiket doğru hücrede, kırmızı = kaçırıldı / başka hücreyle birleşik", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(FIGURES / "rbc_seg_steps.png", dpi=130)
    plt.close(fig)


def evaluate():
    point_rows, cell_rows, times = [], [], []
    stems = sorted([p.stem for p in LBL_DIR.glob("*.txt")], key=lambda s: int(s) if s.isdigit() else 0)
    for stem in stems:
        img_path = IMG_DIR / f"{stem}.jpg"
        pts = load_points(stem)
        if not img_path.exists() or not pts:
            continue
        rgb = load_rgb(img_path)
        t0 = time.perf_counter()
        res = segment_rbc(rgb)
        background = ~res["filled"]
        cells = {c["cell_id"]: c for c in measure_cells(res["labels"], res["pallor"], rgb, background)}
        times.append(time.perf_counter() - t0)
        for (x, y, cls), (sid, n) in zip(pts, match_points(res["labels"], pts)):
            point_rows.append({"image": stem, "class": CHULA_CLASSES[cls], "hit": sid > 0, "split_ok": sid > 0 and n == 1})
            if sid > 0 and n == 1:
                cell_rows.append({"image": stem, "label": cls, "class": CHULA_CLASSES[cls], **cells[sid]})
    pts = pd.DataFrame(point_rows)
    by_cls = pts.groupby("class").agg(n_points=("hit", "size"), hit_pct=("hit", "mean"), split_ok_pct=("split_ok", "mean"))
    by_cls.loc["TÜMÜ"] = [len(pts), pts.hit.mean(), pts.split_ok.mean()]
    by_cls[["hit_pct", "split_ok_pct"]] = (100 * by_cls[["hit_pct", "split_ok_pct"]]).round(1)
    by_cls = by_cls.sort_values("n_points", ascending=False)
    by_cls.to_csv(TABLES / "rbc_seg_eval.csv")
    pd.DataFrame(cell_rows).to_csv(TABLES / "rbc_cells_labelled.csv", index=False)
    print(by_cls.to_string())
    print(f"\nimages: {pts.image.nunique()}  cells kept for training table: {len(cell_rows)}")
    print(f"segmentation time per image: median {1000 * np.median(times):.0f} ms, max {1000 * np.max(times):.0f} ms (CPU)")


if __name__ == "__main__":
    step_figure()
    evaluate()
