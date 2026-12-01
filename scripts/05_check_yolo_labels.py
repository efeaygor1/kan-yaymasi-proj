"""Visual check of the common YOLO format: read labels BACK from the .txt files
and draw them. If the BCCD conversion were wrong (class order, normalisation),
boxes would be misplaced or coloured differently from TXL-PBC.
"""
import random
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, PROCESSED, RAW, SEED  # noqa: E402
from src.datasets import DET_CLASSES, load_rgb  # noqa: E402

COL = {0: (255, 255, 255), 1: (220, 30, 30), 2: (30, 160, 30)}  # WBC white, RBC red, PLT green


def draw(img_path, lbl_path):
    im = load_rgb(img_path).copy()
    H, W = im.shape[:2]
    for line in Path(lbl_path).read_text().split("\n"):
        if not line.strip():
            continue
        c, x, y, w, h = line.split()
        c, x, y, w, h = int(c), float(x) * W, float(y) * H, float(w) * W, float(h) * H
        cv2.rectangle(im, (int(x - w / 2), int(y - h / 2)), (int(x + w / 2), int(y + h / 2)), COL[c], 2)
    return im


rng = random.Random(SEED)
b_root, t_root = PROCESSED / "bccd_yolo", RAW / "txlpbc" / "TXL-PBC"
b_imgs = rng.sample(sorted((b_root / "images" / "train").glob("*.jpg")), 2)
t_imgs = rng.sample(sorted((t_root / "images" / "train").glob("*.png")), 2)
fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
for ax, p, root, name in [(axes[0], b_imgs[0], b_root, "BCCD → YOLO"), (axes[1], b_imgs[1], b_root, "BCCD → YOLO"),
                          (axes[2], t_imgs[0], t_root, "TXL-PBC (orijinal YOLO)"), (axes[3], t_imgs[1], t_root, "TXL-PBC (orijinal YOLO)")]:
    ax.imshow(draw(p, root / "labels" / "train" / (p.stem + ".txt"))); ax.set_title(name); ax.axis("off")
fig.suptitle("Ortak etiket formatı: beyaz = WBC (0), kırmızı = RBC (1), yeşil = trombosit (2)", y=1.0)
fig.tight_layout(); fig.savefig(FIGURES / "yolo_label_check.png", dpi=120, bbox_inches="tight"); plt.close(fig)
print("saved", DET_CLASSES)
