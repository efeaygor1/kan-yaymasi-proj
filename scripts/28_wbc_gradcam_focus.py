"""Grad-CAM in numbers: does the WBC classifier look at the cell? (one figure is not evidence)

For N random crops per class: share of the heat map that lies inside the central disc. The white
cell is centred in every crop; its box is 270 of 575 px wide in Raabin (median, see WBC_CONTEXT in
src/pipeline.py), i.e. about 105 of 224 px, so the disc has that diameter. It covers 17 % of the
crop: a share near 17 % means "looks everywhere", far above means "looks at the cell".
off_cell_% = crops whose share is below that 17 % (the model looks mostly AWAY from the cell).

Also: mean Lab colour outside the disc per class in the Raabin training set (does the background
give the class away?).

Output: tables/wbc_gradcam_focus.csv, tables/wbc_background_colour.csv
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import wbc  # noqa: E402
from src.config import SEED, TABLES  # noqa: E402
from src.preprocessing import _to_lab  # noqa: E402

cam_script = importlib.import_module("27_wbc_gradcam")
DATA, SETS, load = cam_script.DATA, cam_script.SETS, cam_script.load
MODELS = ["efficientnet_b0", "efficientnet_b0_renkart", "efficientnet_b0_renkolcek", "densenet121", "densenet121_renkart"]
N = 60
yy, xx = np.mgrid[:wbc.SIZE, :wbc.SIZE]
DISC = np.hypot(yy - wbc.SIZE / 2, xx - wbc.SIZE / 2) <= 105 / 2


def main():
    m = pd.read_csv(DATA / "manifest.csv")
    targets = dict(np.load(DATA / "colour_targets.npz"))

    bg = []
    for cls in wbc.CLASSES:
        sub = m[(m.set == "raabin_train") & (m.cls == cls)]
        c = np.array([_to_lab(wbc.read_rgb(DATA / f))[~DISC].mean(0) for f in sub.sample(min(200, len(sub)), random_state=SEED).file])
        bg.append({"cls": cls, "n": len(c), **{f"{k}_mean": c[:, i].mean() for i, k in enumerate("Lab")},
                   **{f"{k}_std": c[:, i].std() for i, k in enumerate("Lab")}})
    bg = pd.DataFrame(bg).round(1)
    bg.to_csv(TABLES / "wbc_background_colour.csv", index=False)
    print(bg.to_string(index=False), flush=True)

    rows = []
    for name in MODELS:
        model = load(name)
        for s, short, norm in SETS:
            for k, cls in enumerate(wbc.CLASSES):
                sub = m[(m.set == s) & (m.cls == cls)]
                shares, ok = [], []
                for f in sub.sample(min(N, len(sub)), random_state=SEED).file:
                    im = wbc.normalise(wbc.read_rgb(DATA / f), norm, targets)
                    cam, p = wbc.grad_cam(model, wbc.to_input(torch.from_numpy(im[None].copy()), torch.device("cpu")))
                    if cam.sum() > 0:
                        shares.append(100 * cam[DISC].sum() / cam.sum())
                        ok.append(p.argmax() == k)
                rows.append({"model": name, "set": short, "cls": cls, "n": len(shares), "correct_%": 100 * np.mean(ok),
                             "on_cell_median_%": np.median(shares), "off_cell_%": 100 * np.mean(np.array(shares) < 100 * DISC.mean())})
    out = pd.DataFrame(rows).round(1)
    out.to_csv(TABLES / "wbc_gradcam_focus.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
