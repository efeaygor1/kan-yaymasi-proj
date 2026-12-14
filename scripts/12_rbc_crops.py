"""H4 step 3a: cut one image patch per labelled RBC for the CNN.

Same cells as the RF (tables/rbc_cells_labelled.csv, border cells removed) and the same
image-level folds (tables/chula_split.csv), so RF / CNN / hybrid are compared on identical cells.

A FIXED 96x96 px window around each cell centre is cut and resized to 64x64.
The window is not scaled to the cell: then a microcyte looks small and a macrocyte
looks large to the CNN, exactly as on the slide (size is part of the diagnosis).
Output: PROCESSED/chula_crops.npz  (x: N x 64 x 64 x 3 uint8, y: class id, fold, row index)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED, RAW, TABLES  # noqa: E402
from src.datasets import load_rgb  # noqa: E402

WIN = 96
OUT = 64


def main():
    df = pd.read_csv(TABLES / "rbc_cells_labelled.csv")
    df = df[~df.border].reset_index(drop=True)
    folds = pd.read_csv(TABLES / "chula_split.csv").set_index("image")["fold"]
    df["fold"] = df.image.map(folds)
    xs = np.zeros((len(df), OUT, OUT, 3), np.uint8)
    half = WIN // 2
    for stem, g in df.groupby("image"):
        rgb = load_rgb(RAW / "chula" / "Dataset" / f"{stem}.jpg")
        pad = cv2.copyMakeBorder(rgb, half, half, half, half, cv2.BORDER_REFLECT)  # cells near the edge
        for i, r in g.iterrows():
            cx, cy = int(round(r.cx)) + half, int(round(r.cy)) + half
            xs[i] = cv2.resize(pad[cy - half:cy + half, cx - half:cx + half], (OUT, OUT), interpolation=cv2.INTER_AREA)
    np.savez_compressed(PROCESSED / "chula_crops.npz", x=xs, y=df.label.values, fold=df.fold.values,
                        row=np.arange(len(df)))
    print(f"{len(df)} crops -> {PROCESSED / 'chula_crops.npz'}")
    print(df.groupby("fold").size().to_string())
    # small preview for the report
    prev = np.vstack([np.hstack(list(xs[df.index[df.label == c][:8]])) for c in sorted(df.label.unique())
                      if (df.label == c).sum() >= 8])
    cv2.imwrite(str(PROCESSED / "chula_crops_preview.jpg"), cv2.cvtColor(prev, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
