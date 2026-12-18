"""H3 extra: is the cross-dataset drop of the WBC classifier caused by SCALE as well as colour?

1. Ruler: red blood cells have nearly the same physical size (~7.5 um) in every smear, so the
   median diameter (pixels) of the whole, round red cells in the background of the WBC crops
   tells how large one micrometre is in each dataset. No labels are used.
   Segmentation (classical): green channel + Gaussian blur -> Otsu (cells are darker than the
   background) -> hole filling (central pallor) -> opening -> connected components; keep
   components not cut by the crop border, not the white cell in the centre, circularity
   4*pi*A/P^2 >= 0.8. Diameter = equivalent diameter 2*sqrt(A/pi).
2. Scale normalisation: zoom every crop of a test set by d_train / d_test, so that its red
   cells have the training size, then score the trained models (with each colour normalisation).
   Like Reinhard, it uses only the unlabelled test images.

Input : PROCESSED/wbc_224/, DATA_ROOT/models/lokosit_h3/<model>.pt
Output: tables/wbc_scale_ruler.csv   red-cell diameter per set
        tables/wbc_scale_scores.csv  scores with zoom = 1 and zoom = ruler ratio
Usage : python scripts/23_wbc_scale_ruler.py [--limit N]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import wbc  # noqa: E402
from src.config import DATA_ROOT, PROCESSED, SEED, TABLES  # noqa: E402

DATA = PROCESSED / "wbc_224"
WEIGHTS = DATA_ROOT / "models" / "lokosit_h3"
MODELS = ["efficientnet_b0", "densenet121", "efficientnet_b0_renkart", "densenet121_renkart",
          "efficientnet_b0_renkolcek"]
RULER_CROPS = 400      # crops per set used to measure red cells
MIN_RBC = 300          # fewer measured red cells -> ruler not trusted
MAX_IQR_REL = 0.25     # interquartile range / median above this -> ruler not trusted


def red_cell_diameters(rgb):
    g = cv2.GaussianBlur(rgb[..., 1], (5, 5), 0)
    _, fg = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    fg = ndi.binary_fill_holes(fg > 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
    h, w = fg.shape
    out = []
    for k in range(1, n):
        x, y, bw, bh, a = st[k]
        if x == 0 or y == 0 or x + bw >= w or y + bh >= h or lab[h // 2, w // 2] == k or a < 100:
            continue
        cnt, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        p = cv2.arcLength(cnt[0], True)
        if p > 0 and 4 * np.pi * a / p ** 2 >= 0.8:
            out.append(2 * np.sqrt(a / np.pi))
    return out


def ruler(manifest):
    rows = []
    for s in ["raabin_train", "raabin_testA", "raabin_testB", "pbc"]:
        sub = manifest[manifest.set == s].sample(RULER_CROPS, random_state=SEED)
        d = np.array([v for f in sub.file for v in red_cell_diameters(wbc.read_rgb(DATA / f))])
        q1, med, q3 = np.percentile(d, [25, 50, 75])
        rows.append({"set": s, "red_cells": len(d), "median_diam_px": round(med, 1),
                     "q1": round(q1, 1), "q3": round(q3, 1),
                     "trusted": bool(len(d) >= MIN_RBC and (q3 - q1) / med <= MAX_IQR_REL)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only N test crops (quick check, nothing saved)")
    args = ap.parse_args()
    manifest = pd.read_csv(DATA / "manifest.csv")
    r = ruler(manifest)
    print(r.to_string(index=False), flush=True)
    d_train = r.loc[r.set == "raabin_train", "median_diam_px"].item()
    r["zoom_to_train"] = (d_train / r.median_diam_px).round(3)
    if not args.limit:
        r.to_csv(TABLES / "wbc_scale_ruler.csv", index=False)

    targets = dict(np.load(DATA / "colour_targets.npz"))
    device = torch.device("cpu")
    tests = {"Raabin Test-B (başka kamera)": "raabin_testB", "PBC (başka laboratuvar)": "pbc"}
    rows = []
    for name in MODELS:
        w = WEIGHTS / f"{name}.pt"
        if not w.exists():
            print(f"{w.name} yok, atlanıyor")
            continue
        model = wbc.build_model(name.split("_ren")[0], pretrained=False)
        model.load_state_dict(torch.load(w, map_location=device))
        model.to(device)
        for test_name, s in tests.items():
            row = r[r.set == s].iloc[0]
            if not row.trusted:
                print(f"{test_name}: cetvel güvenilir değil, ölçek düzeltmesi yapılmadı")
                continue
            df = manifest[manifest.set == s]
            if args.limit:
                df = df.sample(min(args.limit, len(df)), random_state=SEED)
            present = sorted(df.label.unique())
            for z in (1.0, float(row.zoom_to_train)):
                for norm in wbc.NORMS:
                    dl = torch.utils.data.DataLoader(wbc.CropSet(DATA, df, norm, targets, test_zoom=z),
                                                     batch_size=64, num_workers=4)
                    p = wbc.predict(model, dl, device)
                    rows.append({"model": name, "test_set": test_name, "zoom": z, "norm": norm,
                                 **wbc.scores(df.label.to_numpy(), p, present)})
                    print(rows[-1], flush=True)
    if rows and not args.limit:
        pd.DataFrame(rows).to_csv(TABLES / "wbc_scale_scores.csv", index=False)


if __name__ == "__main__":
    main()
