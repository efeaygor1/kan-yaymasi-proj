"""H2 improvement: a separate confidence threshold for platelets.

H2 used ONE confidence threshold for all three classes (0.65, chosen on the validation split by
the mean per-class count error). Platelets are small and rare (44 in the 128 test images), and
the best threshold for them need not be the same as for red cells.

  1. detector of the prototype (src/pipeline.py), boxes kept down to confidence 0.05
  2. platelet threshold chosen on the VALIDATION split by the lowest MAE (mean |predicted - true|
     per image over ALL images). Not by error_%: error_% skips images without platelets, so false
     alarms there would cost nothing and the threshold would drift down.
  3. test split measured once with the H2 threshold and with the chosen one
WBC and RBC counts are not touched.

Result: the best platelet threshold on validation is the H2 one (0.65), so nothing changes. The
remaining test error sits in 6 of 33 images; they are drawn for the error analysis.

Output: tables/platelet_threshold_val.csv, tables/platelet_threshold_test.csv
        figures/platelet_errors.png   test images whose platelet count is wrong (green = label, red = detection)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, PROCESSED, TABLES  # noqa: E402
from src.datasets import load_rgb  # noqa: E402
from src.detection import CLASSES, gt_counts, label_path, list_split  # noqa: E402
from src.pipeline import SmearAnalyzer  # noqa: E402

TXL = PROCESSED / "txlpbc_yolo"
PLT = CLASSES.index("Platelets")
GRID = np.round(np.arange(0.10, 0.90, 0.05), 2)


def platelet_boxes(system, images):
    out = []
    for p in images:
        d = system.detect(load_rgb(p))
        out.append(d.loc[d.cls == "Platelets", ["conf", "x1", "y1", "x2", "y2"]].to_numpy())
    return out


def error_gallery(images, boxes, true, t, path):
    bad = [(p, b[b[:, 0] >= t], n) for p, b, n in zip(images, boxes, true) if (b[:, 0] >= t).sum() != n]
    fig, axes = plt.subplots(1, len(bad), figsize=(3.2 * len(bad), 3.4), squeeze=False)
    for ax, (p, b, n) in zip(axes[0], bad):
        rgb = load_rgb(p)
        h, w = rgb.shape[:2]
        ax.imshow(rgb)
        for line in label_path(p).read_text().split("\n"):
            if line.strip() and int(line.split()[0]) == PLT:
                _, cx, cy, bw, bh = map(float, line.split())
                ax.add_patch(patches.Rectangle(((cx - bw / 2) * w, (cy - bh / 2) * h), bw * w, bh * h,
                                               fill=False, ec="lime", lw=2))
        for _, x1, y1, x2, y2 in b:
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="red", lw=1.5, ls="--"))
        ax.set_title(f"gerçek {n}, sayılan {len(b)}", fontsize=10)
        ax.axis("off")
    fig.suptitle("Trombosit sayımının yanıldığı test görüntüleri (yeşil: etiket, kırmızı: tespit)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def scores(boxes, true, t):
    pred = np.array([(b[:, 0] >= t).sum() for b in boxes])
    has = true > 0
    return {"threshold": t, "images": len(true), "images_with_platelets": int(has.sum()),
            "true_cells": int(true.sum()), "pred_cells": int(pred.sum()),
            "MAE": round(float(np.abs(pred - true).mean()), 3),
            "error_%": round(float(100 * (np.abs(pred - true)[has] / true[has]).mean()), 2),
            "total_error_%": round(float(100 * abs(pred.sum() - true.sum()) / true.sum()), 2),
            "false_alarm_images": int(((pred > 0) & ~has).sum())}


def main():
    system = SmearAnalyzer(load_rbc=False)
    h2 = system.conf
    system.conf = 0.05            # keep low-confidence boxes; thresholds are applied below
    val = list_split(TXL / "images" / "val")
    cv, tv = platelet_boxes(system, val), gt_counts(val)[:, PLT]
    curve = pd.DataFrame([scores(cv, tv, t) for t in GRID])
    curve.to_csv(TABLES / "platelet_threshold_val.csv", index=False)
    print(curve.to_string(index=False))
    best = float(curve.loc[curve.MAE.idxmin(), "threshold"])
    print(f"H2 threshold {h2}, chosen for platelets on validation: {best}")

    test = list_split(TXL / "images" / "test")
    ct, tt = platelet_boxes(system, test), gt_counts(test)[:, PLT]
    out = pd.DataFrame([{"rule": "H2 (ortak eşik)", **scores(ct, tt, h2)},
                        {"rule": "trombosite ayrı eşik", **scores(ct, tt, best)}])
    out.to_csv(TABLES / "platelet_threshold_test.csv", index=False)
    print(out.to_string(index=False))
    error_gallery(test, ct, tt, best, FIGURES / "platelet_errors.png")


if __name__ == "__main__":
    main()
