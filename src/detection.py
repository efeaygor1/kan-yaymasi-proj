"""Cell counting with a trained YOLO model, and the count error (H2: "sayım hatası ≤ %10").

mAP measures whether the boxes are right. For the report the user also cares about the COUNT:
"how many red cells are in this image?" A detector can miss one cell and add a false one and still
get the count right, or the other way round, so the count is measured separately.

Count = number of predicted boxes of a class with confidence >= a threshold. The threshold is not
guessed: it is chosen on the VALIDATION split (the one with the lowest count error) and then used
unchanged on the test split, so the test score is not tuned on the test images.
"""
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["WBC", "RBC", "Platelets"]
CONF_GRID = np.round(np.arange(0.10, 0.80, 0.05), 2)
IMG_EXT = {".jpg", ".jpeg", ".png"}


def list_split(source):
    """Images of a split: a folder (images/test) or a .txt list (one path per line)."""
    source = Path(source)
    if source.suffix == ".txt":
        return [Path(p) for p in source.read_text().split() if p]
    return sorted(p for p in source.iterdir() if p.suffix.lower() in IMG_EXT)


def label_path(img):
    """Ultralytics convention: .../images/<split>/x.png -> .../labels/<split>/x.txt"""
    parts = list(Path(img).parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def gt_counts(images):
    """True number of cells per class (rows = images, columns = CLASSES)."""
    out = np.zeros((len(images), len(CLASSES)), dtype=int)
    for r, img in enumerate(images):
        lp = label_path(img)
        if lp.exists():
            for line in lp.read_text().split("\n"):
                if line.strip():
                    out[r, int(line.split()[0])] += 1
    return out


def predict(model, images, imgsz=640, device=None, batch=16):
    """Run the detector once with a low threshold; keep (class, confidence) of every box.
    Counts for any higher threshold are then computed without running the model again."""
    preds = []
    for i in range(0, len(images), batch):
        for r in model.predict([str(p) for p in images[i:i + batch]], conf=0.05, imgsz=imgsz,
                               device=device, verbose=False, max_det=1000):
            preds.append((r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()))
    return preds


def counts_at(preds, thr):
    out = np.zeros((len(preds), len(CLASSES)), dtype=int)
    for r, (cls, conf) in enumerate(preds):
        out[r] = np.bincount(cls[conf >= thr], minlength=len(CLASSES))[:len(CLASSES)]
    return out


def count_errors(pred, gt):
    """Per class:
    - MAE: mean |predicted - true| cells per image
    - error_%: mean over images of |predicted - true| / true (images with true = 0 skipped)
    - total_error_%: |sum predicted - sum true| / sum true over the whole split
    """
    rows = []
    for c, name in enumerate(CLASSES):
        p, g = pred[:, c], gt[:, c]
        has = g > 0
        rows.append({"class": name, "images": int(len(g)), "true_cells": int(g.sum()),
                     "pred_cells": int(p.sum()), "MAE": float(np.abs(p - g).mean()),
                     "error_%": float(100 * (np.abs(p - g)[has] / g[has]).mean()) if has.any() else np.nan,
                     "total_error_%": float(100 * abs(p.sum() - g.sum()) / g.sum()) if g.sum() else np.nan})
    return pd.DataFrame(rows)


def pick_threshold(preds, gt):
    """Confidence threshold with the lowest mean per-class error_% (used on the validation split)."""
    scores = {t: count_errors(counts_at(preds, t), gt)["error_%"].mean() for t in CONF_GRID}
    best = min(scores, key=scores.get)
    return float(best), pd.Series(scores, name="mean_error_%")
