"""H4: what does every classical step contribute to the RBC segmentation? (Chula-RBC-12)

  ladder   : start with one threshold, add the steps one by one
  leave-out: the complete method without one step (a step can look useless in the ladder and still be needed)
  channels : the complete method on another channel than green

Chula has one labelled point per cell (not all cells are labelled), so two things are measured:
  alone_%   : labelled points inside a segment that contains no other labelled point = cell found AND separated
  fragments : pieces per image smaller than 1/4 of a typical cell (noise, platelets, debris counted as cells)
Everything that had to be chosen (fixed threshold, polarity of a channel, best channel) is chosen on the
odd-numbered images; the table reports the even-numbered ones.

Output: tables/rbc_ladder.csv, tables/rbc_channels.csv, figures/rbc_ladder.png
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.measure import regionprops
from skimage.morphology import remove_small_holes, remove_small_objects

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, RAW, TABLES  # noqa: E402
from src.datasets import load_rgb  # noqa: E402
from src.rbc_segmentation import (HOLE_AREA_FRAC, MIN_AREA_FRAC, _typical_radius, match_points,  # noqa: E402
                                  remove_wbc, segment_rbc, split_touching)

IMG, LBL = RAW / "chula" / "Dataset", RAW / "chula" / "Label"
STEPS = ["median", "opening", "holes", "size", "wbc", "watershed"]
NAMES = {"median": "Medyan filtre", "opening": "Açma", "holes": "Delik doldurma", "size": "Küçük parçaları silme",
         "wbc": "Lökositi çıkarma (Lab)", "watershed": "Mesafe dönüşümü + watershed"}
FIXED = list(range(90, 211, 10))
CHANNELS = ["Kırmızı (R)", "Yeşil (G)", "Mavi (B)", "Gri", "HSV S", "HSV V", "Lab L", "Lab a", "Lab b"]


def segment(rgb, channel, steps, fixed=None):
    """segment_rbc() with switchable steps. With all steps on the green channel the result is identical."""
    g = cv2.medianBlur(channel, 5) if "median" in steps else channel
    if fixed is None:
        raw = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    else:
        raw = (g <= fixed).astype(np.uint8)
    if "opening" in steps:
        raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = raw.astype(bool)
    r = _typical_radius(ndi.binary_fill_holes(mask))
    if r > min(mask.shape) / 8:          # "cells" wider than a quarter of the image: background and cells are swapped
        return np.zeros(mask.shape, np.int32)
    area = np.pi * r * r
    if "holes" in steps:
        mask = remove_small_holes(mask, max_size=int(HOLE_AREA_FRAC * area))
    if "size" in steps:
        mask = remove_small_objects(mask, max_size=int(MIN_AREA_FRAC * area))
    if "wbc" in steps:
        mask, _ = remove_wbc(mask, rgb, r)
    labels = split_touching(mask, r) if "watershed" in steps else ndi.label(mask)[0]
    if "watershed" in steps and "size" in steps:
        for p in regionprops(labels):
            if p.area < MIN_AREA_FRAC * area:
                labels[labels == p.label] = 0
    return labels


def channels(rgb):
    hsv, lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    return dict(zip(CHANNELS, [rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2], cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
                               hsv[:, :, 1], hsv[:, :, 2], lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]]))


def stretch(c):
    """Use the whole 0..255 range, so that channels with few grey levels (Lab a, b) are not at a disadvantage."""
    lo, hi = np.percentile(c, [0.5, 99.5])
    return np.clip((c - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)


def one_image(stem):
    rgb = load_rgb(IMG / f"{stem}.jpg")
    pts = [tuple(int(v) for v in s.split()[:3]) for s in (LBL / f"{stem}.txt").read_text().split("\n") if len(s.split()) >= 3]
    g, rows = rgb[:, :, 1], []
    r_full = segment_rbc(rgb)["radius"]                       # the same yardstick for every variant

    def add(part, name, labels):
        m = match_points(labels, pts)
        size = np.bincount(labels.ravel())[1:]
        rows.append({"image": int(stem), "part": part, "variant": name, "points": len(pts),
                     "alone": sum(i > 0 and n == 1 for i, n in m),
                     "fragments": int(((size > 0) & (size < MIN_AREA_FRAC * np.pi * r_full ** 2)).sum())})

    full = segment(rgb, g, STEPS)
    assert np.array_equal(full > 0, segment_rbc(rgb)["labels"] > 0)
    for t in FIXED:
        add("fixed", t, segment(rgb, g, [], t))
    for k in range(len(STEPS) + 1):
        add("ladder", k, segment(rgb, g, STEPS[:k]) if k < len(STEPS) else full)
    for s in STEPS:
        add("leave_out", s, segment(rgb, g, [x for x in STEPS if x != s]))
    for name, c in channels(rgb).items():
        c = stretch(c)
        add("channel", f"{name}|koyu", segment(rgb, c, STEPS))
        add("channel", f"{name}|açık", segment(rgb, 255 - c, STEPS))
    return rows


def main():
    stems = [p.stem for p in LBL.glob("*.txt") if (IMG / f"{p.stem}.jpg").exists() and p.read_text().strip()]
    with Pool(8) as pool:
        d = pd.DataFrame([r for rows in pool.imap_unordered(one_image, stems, chunksize=8) for r in rows])
    d["half"] = np.where(d.image % 2, "odd", "even")
    g = d.groupby(["half", "part", "variant"])
    s = pd.DataFrame({"alone_%": 100 * g.alone.sum() / g.points.sum(), "fragments": g.fragments.mean()})
    print(f"{d.image.nunique()} images, even: {d[d.half == 'even'].image.nunique()} images, "
          f"{d[(d.half == 'even') & (d.part == 'ladder') & (d.variant == 0)].points.sum()} labelled cells")

    best = s.loc[("odd", "fixed")]["alone_%"].idxmax()
    even = s.loc["even"]
    rows = [("merdiven", f"Sabit eşik ({best}, tek sayılı görüntülerde en iyisi)", *even.loc[("fixed", best)])]
    names = ["Otsu eşikleme"] + ["+ " + NAMES[x] for x in STEPS]
    rows += [("merdiven", n, *even.loc[("ladder", k)]) for k, n in enumerate(names)]
    rows += [("eksiltme", "Tam yöntem, eksik adım: " + NAMES[x], *even.loc[("leave_out", x)]) for x in STEPS]
    out = pd.DataFrame(rows, columns=["deney", "adım", "tek_basina_bulunan_%", "kucuk_parca_goruntu_basina"]).round(1)
    out.to_csv(TABLES / "rbc_ladder.csv", index=False)
    print(out.to_string(index=False))

    ch = []
    for c in CHANNELS:
        pol = max(("koyu", "açık"), key=lambda p: s.loc[("odd", "channel", f"{c}|{p}"), "alone_%"])
        ch.append({"kanal": c, "hücre arka plandan": pol, "secim_%": s.loc[("odd", "channel", f"{c}|{pol}"), "alone_%"],
                   "olcum_%": s.loc[("even", "channel", f"{c}|{pol}"), "alone_%"]})
    ch = pd.DataFrame(ch).round(1).sort_values("secim_%", ascending=False)
    ch.to_csv(TABLES / "rbc_channels.csv", index=False)
    print(ch.to_string(index=False))

    lad = out[out.deney == "merdiven"].iloc[::-1]
    labels = ["Sabit eşik"] + names
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for a, col, title in ((ax[0], "tek_basina_bulunan_%", "Doğru bulunan ve ayrılan hücre (%)"),
                          (ax[1], "kucuk_parca_goruntu_basina", "Hücre sanılan küçük parça (görüntü başına)")):
        a.barh(range(len(lad)), lad[col], color="#2a6fc9", height=0.62)
        for y, v in enumerate(lad[col]):
            a.text(v, y, f" {v:.1f}".replace(".", ","), va="center", fontsize=9)
        a.set_title(title, fontsize=10.5, loc="left")
        a.set_yticks(range(len(lad)), labels[::-1])
        a.set_xlim(0, lad[col].max() * 1.13)
        a.xaxis.set_visible(False)
        a.spines[["top", "right", "bottom"]].set_visible(False)
        a.tick_params(left=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "rbc_ladder.png", dpi=160)


if __name__ == "__main__":
    main()
