"""H2: which detector should the prototype use? (YOLO11n of H2, or the platelet-oriented plt_n / plt_s, notebook 03)

Every model goes through the prototype's own detection step (contrast stretch, second pass, edge rules).
  1. TXL-PBC VALIDATION: confidence threshold of each model = lowest mean count error over the 3 classes (as in H2)
  2. Chula VALIDATION fold: share of the labelled red cells that the model finds. Chula was never used to
     train a detector, so this shows whether the model still works on images of another laboratory.
  3. choice: lowest count error among the models that find at least as many Chula cells as the H2 model
  4. TXL-PBC TEST: count error and mAP@0.5 of all three, for the report (they do not change the choice)

The second rule was added after a failure: by count error alone plt_s wins (YOLO11s), but it misses
one labelled Chula cell in five, and more than half of them in over-bright images.

Input : DATA_ROOT/models/yolo_hafta3/{txl_ham,plt_n,plt_s}.pt  (plt_*: yolo_trombosit.zip)
Output: tables/detector_compare_{val,chula,test}.csv
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED, RAW, TABLES  # noqa: E402
from src.datasets import load_rgb  # noqa: E402
from src.detection import CLASSES, count_errors, gt_counts, list_split  # noqa: E402
from src.pipeline import MODELS, SmearAnalyzer  # noqa: E402
from src.quality import brightness  # noqa: E402

H2_DETECTOR = "txl_ham"
CANDIDATES = [H2_DETECTOR, "plt_n", "plt_s"]
GRID = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
TXL = PROCESSED / "txlpbc_yolo"


def measure(system, images, true, model, conf):
    """One row: count error per class with this confidence threshold."""
    system.conf = conf
    pred = []
    for rgb in images:
        d = system.detect(rgb)
        pred.append([int(d.counted[d.cls == c].sum()) for c in CLASSES])
    pred = np.array(pred)
    e = count_errors(pred, true).set_index("class")
    plt_free = true[:, CLASSES.index("Platelets")] == 0
    return {"model": model, "conf": conf, "mean_error_%": round(e["error_%"].mean(), 2),
            **{f"{c}_error_%": round(e.loc[c, "error_%"], 2) for c in CLASSES},
            **{f"{c}_MAE": round(e.loc[c, "MAE"], 3) for c in CLASSES},
            "platelet_false_alarm_images": int((pred[plt_free, CLASSES.index("Platelets")] > 0).sum()),
            "platelet_free_images": int(plt_free.sum())}


def chula_recall(system, model, conf):
    """Share of labelled points inside a detected RBC box, separately for over-bright images."""
    system.conf = conf
    split, rows = pd.read_csv(TABLES / "chula_split.csv"), []
    for stem in split[split.fold == 1].image:
        rgb = load_rgb(RAW / "chula" / "Dataset" / f"{stem}.jpg")
        d = system.detect(rgb)
        b = d.loc[d.cls == "RBC", ["x1", "y1", "x2", "y2"]].to_numpy()
        lines = (RAW / "chula" / "Label" / f"{stem}.txt").read_text().split("\n")
        for x, y in [map(int, s.split()[:2]) for s in lines if len(s.split()) >= 3]:
            hit = (b[:, 0] <= x) & (x <= b[:, 2]) & (b[:, 1] <= y) & (y <= b[:, 3])
            rows.append((brightness(rgb) > system.quality_thr[2], hit.any()))
    r = pd.DataFrame(rows, columns=["bright", "found"])
    share = 100 * r.groupby("bright").found.mean()
    return {"model": model, "conf": conf, "cells": len(r), "found_%": round(100 * r.found.mean(), 1),
            "found_normal_images_%": round(share[False], 1), "found_bright_images_%": round(share[True], 1)}


def test_map(net):
    folder = Path(tempfile.mkdtemp())
    (folder / "d.yaml").write_text(f"path: {TXL.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   "names:\n  0: WBC\n  1: RBC\n  2: Platelets\n")
    box = net.val(data=str(folder / "d.yaml"), split="test", device="cpu", verbose=False, plots=False, workers=0,
                  project=str(folder)).box
    return round(100 * float(box.map50), 1)


def main():
    system = SmearAnalyzer(load_rbc=False)
    paths = {s: list_split(TXL / "images" / s) for s in ("val", "test")}
    images = {s: [load_rgb(p) for p in v] for s, v in paths.items()}

    val, chula = [], []
    for m in CANDIDATES:
        system.yolo = YOLO(str(MODELS / "yolo_hafta3" / f"{m}.pt"))
        curve = [measure(system, images["val"], gt_counts(paths["val"]), m, c) for c in GRID]
        val += curve
        chula.append(chula_recall(system, m, min(curve, key=lambda r: r["mean_error_%"])["conf"]))
        print(chula[-1], flush=True)
    val, chula = pd.DataFrame(val), pd.DataFrame(chula).set_index("model")
    val.to_csv(TABLES / "detector_compare_val.csv", index=False)
    chula["val_count_error_%"] = val.groupby("model")["mean_error_%"].min()
    chula.to_csv(TABLES / "detector_compare_chula.csv")
    print(chula.to_string())
    ok = chula[chula["found_%"] >= chula.loc[H2_DETECTOR, "found_%"]]
    print("chosen:", ok["val_count_error_%"].idxmin())

    rows = []
    for m in CANDIDATES:
        system.yolo = YOLO(str(MODELS / "yolo_hafta3" / f"{m}.pt"))
        row = measure(system, images["test"], gt_counts(paths["test"]), m, float(chula.conf[m]))
        rows.append({**row, "mAP50_%": test_map(YOLO(str(MODELS / "yolo_hafta3" / f"{m}.pt")))})
    test = pd.DataFrame(rows)
    test.to_csv(TABLES / "detector_compare_test.csv", index=False)
    print(test.to_string(index=False))


if __name__ == "__main__":
    main()
