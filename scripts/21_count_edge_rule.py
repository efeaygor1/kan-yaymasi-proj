"""H2 improvement: RBC count error and the rule for cells cut by the image edge.

Finding: almost all surplus RBC boxes are real cells of which only a thin slice is visible at the image
edge; the annotators did not label them. So the detector is not wrong, a counting rule was missing.

  1. choose min_visible on the VALIDATION split (lowest RBC error_%); confidence threshold stays as in H2
  2. measure the test splits once, without (0) and with the chosen rule
The detection step of the real system (src/pipeline.py) is used, so the numbers hold for the prototype.

Outputs: tables/count_edge_rule_val.csv, tables/count_edge_rule_test.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED, TABLES  # noqa: E402
from src.datasets import load_rgb  # noqa: E402
from src.detection import EDGE_MIN_VISIBLE, count_errors, counted_rbc, gt_counts, list_split  # noqa: E402
from src.pipeline import SmearAnalyzer  # noqa: E402

GRID = [0, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
TXL = PROCESSED / "txlpbc_yolo"


def detect_all(system, images):
    """Per image: shape, RBC boxes, number of WBC, number of platelets."""
    out = []
    for p in images:
        rgb = load_rgb(p)
        d = system.detect(rgb)
        out.append((rgb.shape, d.loc[d.cls == "RBC", ["x1", "y1", "x2", "y2"]].to_numpy(),
                    (d.cls == "WBC").sum(), (d.cls == "Platelets").sum()))
    return out


def errors(dets, gt, min_visible):
    pred = np.array([[w, counted_rbc(b, shape, min_visible).sum(), p] for shape, b, w, p in dets])
    return count_errors(pred, gt)


def main():
    system = SmearAnalyzer(load_rbc=False)

    val = list_split(TXL / "images" / "val")
    dets, gt = detect_all(system, val), gt_counts(val)
    curve = pd.DataFrame([{"min_visible": f, **errors(dets, gt, f).set_index("class").loc["RBC"]} for f in GRID])
    curve.round(2).to_csv(TABLES / "count_edge_rule_val.csv", index=False)
    print(curve.round(2).to_string(index=False))
    best = float(curve.loc[curve["error_%"].idxmin(), "min_visible"])
    print(f"best on validation: {best}; used by the system: {EDGE_MIN_VISIBLE}")

    sets = {"TXL-PBC test": list_split(TXL / "images" / "test")}
    sets |= {f"TXL-PBC test, kaynak {s}": list_split(TXL / f"test_{s}.txt") for s in ("BCCD", "BCDD", "PBC", "Raabin-WBC")}
    sets["BCCD test (özgün etiket)"] = list_split(PROCESSED / "bccd_yolo" / "images" / "test")
    rows = []
    for name, images in sets.items():
        dets, gt = detect_all(system, images), gt_counts(images)
        for rule, f in (("yok", 0), ("var", EDGE_MIN_VISIBLE)):
            rows.append(errors(dets, gt, f).assign(test_set=name, kenar_kurali=rule))
    out = pd.concat(rows)[["test_set", "kenar_kurali", "class", "images", "true_cells", "pred_cells", "MAE", "error_%", "total_error_%"]]
    out.round(2).to_csv(TABLES / "count_edge_rule_test.csv", index=False)
    print(out[out["class"] == "RBC"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
