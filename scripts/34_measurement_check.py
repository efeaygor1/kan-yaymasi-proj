"""H4 check: do the measurements give the right numbers on shapes whose true values are known?

No data set contains the true area or outline of a cell, so synthetic smears are drawn: dark ellipses on a
bright background, slightly blurred and noisy like a photo. They go through the SAME code as a real image
(segment_rbc + measure_cells) and the results are compared with the formulas.

  part 1: separate cells, axis ratio 1.0 .. 0.4, radius 14 .. 24 px, random angle, half of them with pallor
          truth: area = pi*a*b, eccentricity = sqrt(1 - (b/a)^2), circularity = 4*pi*A / P^2 (P: elliptic integral)
  part 2: pairs of round cells that overlap more and more -> are they still counted as two?

Output: tables/measurement_check.csv, tables/measurement_check_pairs.csv, figures/measurement_check.png
"""
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from scipy.special import ellipe

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, SEED, TABLES  # noqa: E402
from src.rbc_segmentation import measure_cells, segment_rbc  # noqa: E402

GLASS, CELL, PALLOR = (205, 215, 205), (170, 125, 150), (200, 205, 200)   # RGB, similar to Chula
H, W, STEP = 500, 700, 100          # STEP: far enough apart that single cells never touch
FINE = 8              # shapes are drawn 8 times larger and shrunk, so that their edges are exact
RATIOS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]


def draw(cells, rng):
    """cells: list of (cx, cy, a, b, angle in degrees, pallor scale or 0)."""
    im = np.full((H * FINE, W * FINE, 3), GLASS, np.uint8)
    for scale, colour in ((1.0, CELL), (None, PALLOR)):
        for cx, cy, a, b, ang, pal in cells:
            s = pal if scale is None else scale
            if s:
                box = ((cx * FINE, cy * FINE), (2 * a * s * FINE, 2 * b * s * FINE), ang)
                cv2.ellipse(im, box, colour, -1)
    im = cv2.GaussianBlur(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA), (0, 0), 1.0)
    return np.clip(im + rng.normal(0, 3, im.shape), 0, 255).astype(np.uint8)


def run(rgb):
    seg = segment_rbc(rgb)
    return seg, pd.DataFrame(measure_cells(seg["labels"], seg["pallor"], rgb, ~seg["filled"]))


def single_cells(rng):
    rows, example = [], None
    for ratio in RATIOS:
        for _ in range(4):
            cells = []
            for cy in range(STEP // 2, H, STEP):
                for cx in range(STEP // 2, W, STEP):
                    r = rng.uniform(14, 24)                                  # equal-area radius
                    a, b = r / np.sqrt(ratio), r * np.sqrt(ratio)
                    cells.append((cx + rng.uniform(-3, 3), cy + rng.uniform(-3, 3), a, b, rng.uniform(0, 180),
                                  0.4 if rng.random() < 0.5 else 0))
            rgb = draw(cells, rng)
            seg, m = run(rgb)
            if ratio == 0.7 and example is None:
                example = rgb, seg["labels"]
            for cx, cy, a, b, _, pal in cells:
                k = seg["labels"][int(round(cy)), int(round(cx))]
                row = {"axis_ratio": ratio, "found": k > 0}
                if k:
                    c, ecc = m[m.cell_id == k].iloc[0], np.sqrt(1 - ratio ** 2)
                    area, perim = np.pi * a * b, 4 * a * ellipe(ecc ** 2)
                    row |= {"area_err_%": 100 * (c.area - area) / area,
                            "diameter_err_%": 100 * (c.eq_diameter - 2 * np.sqrt(a * b)) / (2 * np.sqrt(a * b)),
                            "circularity_true": 4 * np.pi * area / perim ** 2, "circularity": c.circularity,
                            "eccentricity_true": ecc, "eccentricity": c.eccentricity,
                            "pallor_err": c.pallor_ratio - pal ** 2,
                            "cut_in_two": (c.area - area) / area < -0.2}
                rows.append(row)
    return pd.DataFrame(rows), example


def pairs(rng, r=18):
    rows, n = [], 48
    for overlap in (0, 10, 20, 30, 40, 50, 60, 70):                     # % of the diameter that is shared
        two = 0
        for _ in range(n // 12):
            cells, centres = [], []
            for cy in range(60, H, 120):
                for cx in range(80, W, 213):
                    t, half = rng.uniform(0, np.pi), r * (1 - overlap / 100)
                    ends = [(cx + s * half * np.cos(t), cy + s * half * np.sin(t)) for s in (-1, 1)]
                    cells += [(x, y, r, r, 0, 0) for x, y in ends]
                    centres.append(ends)
            lab = segment_rbc(draw(cells, rng))["labels"]
            for (x1, y1), (x2, y2) in centres:
                i, j = lab[int(y1), int(x1)], lab[int(y2), int(x2)]
                two += i > 0 and j > 0 and i != j
        rows.append({"overlap_%_of_diameter": overlap, "pairs": n, "split_%": round(100 * two / n, 1)})
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED)
    d, (rgb, lab) = single_cells(rng)
    d["circ_err"], d["ecc_err"] = d.circularity - d.circularity_true, d.eccentricity - d.eccentricity_true
    g = d.groupby("axis_ratio")
    t = pd.DataFrame({"cells": g.size(), "found_%": 100 * g.found.mean(), "area_err_%": g["area_err_%"].mean(),
                      "area_abs_err_%": g["area_err_%"].apply(lambda s: s.abs().mean()),
                      "diameter_abs_err_%": g["diameter_err_%"].apply(lambda s: s.abs().mean()),
                      "circularity_true": g.circularity_true.mean(), "circularity_measured": g.circularity.mean(),
                      "eccentricity_true": g.eccentricity_true.mean(), "eccentricity_measured": g.eccentricity.mean(),
                      "cut_in_two_%": 100 * g.cut_in_two.mean(), "pallor_abs_err": g.pallor_err.apply(lambda s: s.abs().mean())})
    t = t.sort_index(ascending=False).round(3)
    t.to_csv(TABLES / "measurement_check.csv")
    print(t.to_string())
    print(f"all: |area error| mean {d['area_err_%'].abs().mean():.2f} %, max {d['area_err_%'].abs().max():.2f} %; "
          f"|circularity error| mean {d.circ_err.abs().mean():.3f}; |eccentricity error| mean {d.ecc_err.abs().mean():.3f}")
    p = pairs(rng)
    p.to_csv(TABLES / "measurement_check_pairs.csv", index=False)
    print(p.to_string(index=False))

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    edge = cv2.morphologyEx((lab > 0).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    shown = rgb.copy()
    shown[edge] = (0, 170, 0)
    ax[0].imshow(shown[:320, :420]); ax[0].axis("off"); ax[0].set_title("Yapay hücreler ve bulunan sınır")
    for a, name, tr in ((ax[1], "circularity", "Dairesellik"), (ax[2], "eccentricity", "Eksantriklik")):
        a.plot([0, 1.02], [0, 1.02], color="0.6", lw=1, ls="--")
        a.scatter(d[f"{name}_true"], d[name], s=10, alpha=0.25, color="#2a6fc9", linewidths=0)
        lo = 0.6 if name == "circularity" else -0.02
        a.set(xlim=(lo, 1.02), ylim=(lo, 1.02), xlabel="formülden gerçek değer", ylabel="ölçülen değer", title=tr)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "measurement_check.png", dpi=150)


if __name__ == "__main__":
    main()
