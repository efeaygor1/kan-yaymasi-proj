"""One small interface for every dataset:  list_images(name) -> paths,  load_rgb(path).

Smear sets  (whole microscope fields): bccd, txlpbc, chula
Crop sets   (one white cell per image): raabin, pbc
"""
from collections import Counter
from pathlib import Path

import cv2

from src.config import PROCESSED, RAW

SMEAR_SETS = ["bccd", "txlpbc", "chula"]
CROP_SETS = ["raabin", "pbc"]
ALL_SETS = SMEAR_SETS + CROP_SETS

NICE = {"bccd": "BCCD", "txlpbc": "TXL-PBC", "chula": "Chula-RBC-12",
        "raabin": "Raabin-WBC", "pbc": "PBC (Acevedo)"}

# common detection classes (same ids in BCCD-YOLO and TXL-PBC)
DET_CLASSES = ["WBC", "RBC", "Platelets"]
# Chula-RBC-12 class ids -> names (from the dataset README)
CHULA_CLASSES = ["Normal", "Macrocyte", "Microcyte", "Spherocyte", "Target", "Stomatocyte",
                 "Ovalocyte", "Teardrop", "Burr", "Schistocyte", "Uncategorised",
                 "Hypochromia", "Elliptocyte"]

_ROOTS = {
    "bccd": RAW / "bccd" / "BCCD" / "JPEGImages",
    "txlpbc": RAW / "txlpbc" / "TXL-PBC" / "images",
    "chula": RAW / "chula" / "Dataset",
    "raabin": RAW / "raabin",
    "pbc": RAW / "pbc" / "x" / "PBC_dataset_normal_DIB",
}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif"}


def list_images(name):
    root = _ROOTS[name]
    # skip macOS junk (__MACOSX folder, hidden ".DS_..." files found in the PBC zip)
    paths = [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT
             and "__MACOSX" not in p.parts and not p.name.startswith(".")]
    return sorted(paths)


def load_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"cannot read {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def crop_label(path):
    """Class name of a single-cell crop = its parent folder (Raabin, PBC)."""
    return Path(path).parent.name.lower()


def raabin_subset(path):
    """Train / TestA / TestB for Raabin crops."""
    return Path(path).relative_to(_ROOTS["raabin"]).parts[0]


def yolo_box_counts(label_dir):
    """Count boxes per class over all YOLO .txt files under label_dir."""
    cnt = Counter()
    for f in Path(label_dir).rglob("*.txt"):
        for line in f.read_text().split("\n"):
            if line.strip():
                cnt[DET_CLASSES[int(line.split()[0])]] += 1
    return cnt


def det_label_dir(name):
    return {"bccd": PROCESSED / "bccd_yolo" / "labels",
            "txlpbc": RAW / "txlpbc" / "TXL-PBC" / "labels"}[name]


def chula_cell_counts():
    """Per-class RBC counts. Each label line: 'x y class_id'."""
    cnt, labelled = Counter(), 0
    for f in (RAW / "chula" / "Label").glob("*.txt"):
        labelled += 1
        for line in f.read_text().split("\n"):
            parts = line.split()
            if len(parts) >= 3:
                cnt[CHULA_CLASSES[int(parts[2])]] += 1
    return cnt, labelled
