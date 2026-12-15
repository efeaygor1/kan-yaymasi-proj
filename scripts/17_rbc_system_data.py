"""H5 step 1a: training data for the RBC classifier of the full system.

In H4 the classifiers were trained on cells cut by the Chula-only segmentation. The full system finds
and cuts the cells in another way (detector boxes -> guided watershed), and a classifier must be
trained on the same kind of input it gets later. So every Chula image goes through the system's own
steps, and a segment gets a label if exactly one labelled point falls inside it.
Cells touching the image border are left out (as in H4).

Output: PROCESSED/chula_system.npz  patches, measurements, class id, image fold
        tables/rbc_system_cells.csv one row per cell; tables/rbc_system_match.csv labelled points found
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED, RAW, TABLES  # noqa: E402
from src.datasets import load_rgb  # noqa: E402
from src.pipeline import SmearAnalyzer, cell_patches  # noqa: E402
from src.rbc_segmentation import match_points  # noqa: E402


def load_points(stem):
    lines = (RAW / "chula" / "Label" / f"{stem}.txt").read_text().split("\n")
    return [tuple(int(v) for v in s.split()[:3]) for s in lines if len(s.split()) >= 3]


def main():
    system = SmearAnalyzer(load_rbc=False)
    split = pd.read_csv(TABLES / "chula_split.csv")
    frames, patches, match = [], [], []
    for stem, fold in tqdm(split[["image", "fold"]].itertuples(index=False), total=len(split), mininterval=30):
        rgb, pts = load_rgb(RAW / "chula" / "Dataset" / f"{stem}.jpg"), load_points(stem)
        det = system.detect(rgb)
        box = {c: det.loc[det.cls == c, ["x1", "y1", "x2", "y2"]].to_numpy() for c in ("RBC", "WBC")}
        cells, seg = system.measure_rbc(rgb, box["RBC"], box["WBC"])
        if cells.empty:
            match.append({"image": stem, "fold": fold, "points": len(pts), "found": 0})
            continue
        s = seg["scale"]
        hit = match_points(seg["labels"], [(x * s, y * s, c) for x, y, c in pts])
        match.append({"image": stem, "fold": fold, "points": len(pts), "found": sum(i > 0 for i, _ in hit)})
        label = {i: c for (_, _, c), (i, n) in zip(pts, hit) if i > 0 and n == 1}
        keep = cells[cells.cell_id.isin(list(label)) & ~cells.border]
        if len(keep):
            frames.append(keep.assign(image=stem, fold=fold, label=keep.cell_id.map(label)))
            patches.append((255 * cell_patches(seg["image"], seg, keep)).round().astype(np.uint8))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(TABLES / "rbc_system_cells.csv", index=False)
    np.savez_compressed(PROCESSED / "chula_system.npz", x=np.concatenate(patches))
    m = pd.DataFrame(match)
    m.to_csv(TABLES / "rbc_system_match.csv", index=False)
    print(f"{len(df)} cells, labelled points found: {100 * m.found.sum() / m.points.sum():.1f} %")


if __name__ == "__main__":
    main()
