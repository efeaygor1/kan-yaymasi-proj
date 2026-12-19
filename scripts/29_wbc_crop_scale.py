"""H3/H5 improvement: how wide must the crop around a white cell be?

Finding: the prototype cut a window of 2.13 x the WBC's OWN box. A small lymphocyte was enlarged to the
size of an eosinophil, and all 8 PBC lymphocytes of the test were called "eosinophil", although the same
network recognises them in the original PBC photos. The training crops have a fixed width, so in them
small cells look small.

Fix: measure the window in red cells of the same image (src/pipeline.py: rbc_ruler, wbc_crop_factor).
  1. WBC_CONTEXT_RBC = crop width / median RBC box, from Raabin TRAINING crops only (40 per class)
  2. both rules compared, detector + Reinhard + CNN, on PBC and Raabin TestA (up to 60 per class)

Output: tables/wbc_crop_scale.csv  (share of correct subtypes per set and class)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import wbc  # noqa: E402
from src.config import PROCESSED, SEED, TABLES  # noqa: E402
from src.datasets import crop_label, list_images, load_rgb, raabin_subset  # noqa: E402
from src.pipeline import WBC_CONTEXT, WBC_CONTEXT_RBC, SmearAnalyzer, rbc_ruler, square_crop, wbc_crop_factor  # noqa: E402

XY = ["x1", "y1", "x2", "y2"]


def sample(manifest, n):
    return pd.concat([g.sample(min(n, len(g)), random_state=SEED) for _, g in manifest.groupby("cls")])


def detect(system, rgb):
    """Largest WBC box (or None) and the RBC ruler (or None)."""
    d = system.detect(rgb)
    w = d.loc[d.cls == "WBC", XY].to_numpy()
    box = w[(w[:, 2:] - w[:, :2]).prod(1).argmax()] if len(w) else None
    return box, rbc_ruler(d.loc[d.cls == "RBC", XY].to_numpy(), rgb.shape)


@torch.no_grad()
def subtype(system, rgb, box, factor):
    c = cv2.resize(square_crop(rgb, box, factor), (wbc.SIZE, wbc.SIZE), interpolation=cv2.INTER_AREA)
    c = wbc.normalise(c, "reinhard", system.colour)
    return wbc.CLASSES[int(system.wbc(wbc.to_input(torch.from_numpy(c[None].copy()), torch.device("cpu"))).argmax())]


def main():
    system = SmearAnalyzer(load_rbc=False)
    man = pd.read_csv(PROCESSED / "wbc_224" / "manifest.csv")
    raabin = {(raabin_subset(p), crop_label(p), p.stem): p for p in list_images("raabin")}
    pbc = {p.stem: p for p in list_images("pbc")}

    ratio = []
    for r in sample(man[man.set == "raabin_train"], 40).itertuples():
        rgb = load_rgb(raabin["Train", r.cls, Path(r.file).stem])
        ruler = detect(system, rgb)[1]
        if ruler:
            ratio.append(max(rgb.shape[:2]) / ruler)
    print(f"crop width / RBC box on {len(ratio)} training crops: median {np.median(ratio):.2f} "
          f"(quartiles {np.percentile(ratio, 25):.2f}-{np.percentile(ratio, 75):.2f}), used {WBC_CONTEXT_RBC}")

    jobs = [("PBC", pbc[Path(r.file).stem], r.cls) for r in sample(man[man.set == "pbc"], 60).itertuples()]
    jobs += [("Raabin TestA", raabin["TestA", r.cls, Path(r.file).stem], r.cls)
             for r in sample(man[(man.set == "raabin_testA") & ~man.shared_photo], 60).itertuples()]
    rows = []
    for name, path, cls in jobs:
        rgb = load_rgb(path)
        box, ruler = detect(system, rgb)
        old = new = None                                  # a cell that is not found is an error
        if box is not None:
            old = subtype(system, rgb, box, WBC_CONTEXT)
            new = subtype(system, rgb, box, wbc_crop_factor(box, ruler))
        rows.append((name, cls, 100 * (old == cls), 100 * (new == cls)))
    df = pd.DataFrame(rows, columns=["set", "cls", "wbc_box_rule_%", "rbc_ruler_rule_%"])
    per_class = df.groupby(["set", "cls"]).mean().reset_index()
    total = df.drop(columns="cls").groupby("set").mean().reset_index().assign(cls="all")
    out = pd.concat([per_class, total], ignore_index=True).round(1)
    out.insert(2, "images", [(df.set.eq(r.set) & (df.cls.eq(r.cls) | (r.cls == "all"))).sum() for r in out.itertuples()])
    out.to_csv(TABLES / "wbc_crop_scale.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
