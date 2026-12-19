"""H2 improvement: platelets cut by the image edge (the platelet version of scripts/21).

Finding on the VALIDATION split: 5 of the 20 wrong platelet counts are flat slices at the image edge that
the annotators did not label. A platelet is roughly round, so shorter / longer side of its box tells how
much of it is visible.

  1. choose min_visible on the VALIDATION split (lowest MAE, all images; confidence threshold as in H2)
  2. measure the test split once, without (0) and with the chosen rule

Outputs: tables/platelet_edge_val.csv, tables/platelet_edge_test.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED, TABLES  # noqa: E402
from src.datasets import load_rgb  # noqa: E402
from src.detection import CLASSES, PLT_MIN_VISIBLE, counted_platelets, gt_counts, list_split  # noqa: E402
from src.pipeline import SmearAnalyzer  # noqa: E402

GRID = np.round(np.arange(0.30, 0.71, 0.05), 2)
TXL = PROCESSED / "txlpbc_yolo"


def platelets(system, images):
    out = []
    for p in images:
        rgb = load_rgb(p)
        d = system.detect(rgb)
        out.append((rgb.shape, d.loc[d.cls == "Platelets", ["x1", "y1", "x2", "y2"]].to_numpy()))
    return out


def score(dets, true, min_visible):
    pred = np.array([counted_platelets(b, shape, min_visible).sum() for shape, b in dets])
    off, has = np.abs(pred - true), true > 0
    return {"min_visible": min_visible, "images": len(true), "images_with_platelets": int(has.sum()),
            "true_cells": int(true.sum()), "pred_cells": int(pred.sum()), "MAE": round(off.mean(), 3),
            "error_%": round(100 * (off[has] / true[has]).mean(), 2), "wrong_images": int((off > 0).sum()),
            "false_alarm_images": int(((pred > 0) & ~has).sum())}


def main():
    system, col = SmearAnalyzer(load_rbc=False), CLASSES.index("Platelets")
    val = list_split(TXL / "images" / "val")
    dets, true = platelets(system, val), gt_counts(val)[:, col]
    curve = pd.DataFrame([score(dets, true, m) for m in [0, *GRID]])
    curve.to_csv(TABLES / "platelet_edge_val.csv", index=False)
    print(curve.to_string(index=False))
    best = float(curve.loc[curve.MAE.idxmin(), "min_visible"])
    print(f"chosen {best}, in use {PLT_MIN_VISIBLE}")

    test = list_split(TXL / "images" / "test")
    dets, true = platelets(system, test), gt_counts(test)[:, col]
    out = pd.DataFrame([score(dets, true, m) for m in (0, best)])
    out.to_csv(TABLES / "platelet_edge_test.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
