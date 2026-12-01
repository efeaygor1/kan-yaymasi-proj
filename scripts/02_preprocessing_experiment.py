"""H1 comparative experiment: what does each pre-processing step change?

A) Colour normalisation -> does the colour gap between datasets shrink?
   Reference = the dataset the model will be TRAINED on in later weeks:
     smear sets : TXL-PBC, Chula  -> reference BCCD     (detection, week 3)
     WBC crops  : PBC             -> reference Raabin-Train (WBC classifier, week 4)
   Metrics (lower = more similar to the reference):
     dE   : CIE76 colour difference between dataset-mean Lab and reference-mean Lab
     Bhat : Bhattacharyya distance between pooled a*/b* histograms (avg of the two)
B) CLAHE on L -> contrast (std of L) and Otsu separability eta = sigma_B^2 / sigma_T^2
   on the green channel (how well cells separate from background; used in week 5).
C) Median vs Gaussian filter -> estimated noise sigma and edge preservation
   (focus score kept, %). A good denoiser lowers noise but keeps edges.

Reference images / test images are disjoint random samples (fixed seed).
"""
import random
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.filters import threshold_otsu
from skimage.restoration import estimate_sigma

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, SEED, TABLES  # noqa: E402
from src.datasets import NICE, list_images, load_rgb, raabin_subset  # noqa: E402
from src.preprocessing import (_to_lab, clahe_l, dataset_lab_stats, histogram_match,  # noqa: E402
                               median_denoise, reinhard_normalize)
from src.quality import focus_score  # noqa: E402

N = 100
rng = random.Random(SEED)
BINS = np.linspace(-60, 60, 121)


def sample(paths, n):
    return rng.sample(paths, min(n, len(paths)))


def ab_hist(images):
    """Pooled, normalised a* and b* histograms of a list of RGB images."""
    ha, hb = np.zeros(len(BINS) - 1), np.zeros(len(BINS) - 1)
    for im in images:
        lab = _to_lab(im)
        ha += np.histogram(lab[..., 1], BINS)[0]
        hb += np.histogram(lab[..., 2], BINS)[0]
    return ha / ha.sum(), hb / hb.sum()


def bhattacharyya(p, q):
    return float(-np.log(np.sum(np.sqrt(p * q)) + 1e-12))


def mean_lab(images):
    return np.mean([_to_lab(im).reshape(-1, 3).mean(0) for im in images], axis=0)


def part_a():
    groups = [("bccd", lambda p: True, ["txlpbc", "chula"]),
              ("raabin", lambda p: raabin_subset(p) == "Train", ["pbc"])]
    rows, hist_store, examples = [], {}, {}
    for ref, ref_filter, targets in groups:
        ref_paths = sample([p for p in list_images(ref) if ref_filter(p)], 2 * N)
        ref_imgs = [load_rgb(p) for p in ref_paths[:N]]
        t_mean, t_std = dataset_lab_stats(ref_imgs)
        ref_lab = mean_lab(ref_imgs)
        ref_ha, ref_hb = ab_hist(ref_imgs)
        # histogram-matching reference: the reference image closest to the reference mean colour
        hm_ref = min(ref_imgs, key=lambda im: np.linalg.norm(_to_lab(im).reshape(-1, 3).mean(0) - ref_lab))
        hist_store[ref] = (ref_ha, ref_hb)
        # sanity row: a second, disjoint sample of the reference set itself (the "floor")
        floor_imgs = [load_rgb(p) for p in ref_paths[N:]]
        fa, fb = ab_hist(floor_imgs)
        rows.append({"reference": NICE[ref], "dataset": NICE[ref] + " (2. orneklem)", "method": "yok",
                     "dE": np.linalg.norm(mean_lab(floor_imgs) - ref_lab),
                     "Bhat": (bhattacharyya(fa, ref_ha) + bhattacharyya(fb, ref_hb)) / 2})
        for ds in targets:
            imgs = [load_rgb(p) for p in sample(list_images(ds), N)]
            variants = {"yok": imgs,
                        "Reinhard": [reinhard_normalize(im, t_mean, t_std) for im in imgs],
                        "Histogram esleme": [histogram_match(im, hm_ref) for im in imgs]}
            for m, ims in variants.items():
                ha, hb = ab_hist(ims)
                hist_store[(ds, m)] = (ha, hb)
                rows.append({"reference": NICE[ref], "dataset": NICE[ds], "method": m,
                             "dE": np.linalg.norm(mean_lab(ims) - ref_lab),
                             "Bhat": (bhattacharyya(ha, ref_ha) + bhattacharyya(hb, ref_hb)) / 2})
            examples[ds] = (ref_imgs[0], imgs[0], variants["Reinhard"][0], variants["Histogram esleme"][0])
    df = pd.DataFrame(rows).round(3)
    df.to_csv(TABLES / "prep_color_gap.csv", index=False)
    print(df.to_string(index=False))

    # figure 1: before/after examples
    fig, axes = plt.subplots(len(examples), 4, figsize=(12, 3 * len(examples)))
    for i, (ds, ims) in enumerate(examples.items()):
        ref_name = "BCCD" if ds != "pbc" else "Raabin-Train"
        for j, (im, t) in enumerate(zip(ims, [f"referans: {ref_name}", f"{NICE[ds]}: ham",
                                              "Reinhard", "Histogram eşleme"])):
            axes[i, j].imshow(im); axes[i, j].set_title(t, fontsize=10); axes[i, j].axis("off")
    fig.tight_layout(); fig.savefig(FIGURES / "prep_color_examples.png", dpi=120); plt.close(fig)

    # figure 2: a* histograms before/after
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.4))
    x = (BINS[:-1] + BINS[1:]) / 2
    for ax, ds in zip(axes, ["txlpbc", "chula", "pbc"]):
        ref = "raabin" if ds == "pbc" else "bccd"
        ax.plot(x, hist_store[ref][0], "k", lw=2, label=f"referans ({NICE[ref]})")
        for m, c in [("yok", "#d62728"), ("Reinhard", "#1f77b4"), ("Histogram esleme", "#2ca02c")]:
            ax.plot(x, hist_store[(ds, m)][0], color=c, label=m.replace("esleme", "eşleme"))
        ax.set_title(f"{NICE[ds]}: a* histogramı"); ax.set_xlim(-25, 45); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIGURES / "prep_color_hist.png", dpi=140); plt.close(fig)


def otsu_eta(gray):
    """Otsu separability: between-class variance / total variance (0..1)."""
    g = gray.astype(np.float64)
    t = threshold_otsu(g)
    a, b = g[g <= t], g[g > t]
    w0, w1 = a.size / g.size, b.size / g.size
    return w0 * w1 * (a.mean() - b.mean()) ** 2 / g.var()


def part_b_c():
    rows_b, rows_c = [], []
    for ds in ["bccd", "chula", "txlpbc"]:
        for p in sample(list_images(ds), N):
            im = load_rgb(p)
            cl = clahe_l(im)
            L0 = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[..., 0]
            L1 = cv2.cvtColor(cl, cv2.COLOR_RGB2LAB)[..., 0]
            rows_b.append({"dataset": NICE[ds], "contrast_before": L0.std(), "contrast_after": L1.std(),
                           "eta_before": otsu_eta(im[..., 1]), "eta_after": otsu_eta(cl[..., 1])})
            f0, s0 = focus_score(im), estimate_sigma(im, channel_axis=-1, average_sigmas=True)
            for name, out in [("Medyan 3x3", median_denoise(im, 3)),
                              ("Gauss 3x3", cv2.GaussianBlur(im, (3, 3), 0))]:
                rows_c.append({"dataset": NICE[ds], "filter": name,
                               "noise_reduction_%": 100 * (1 - estimate_sigma(out, channel_axis=-1, average_sigmas=True) / s0),
                               "edge_kept_%": 100 * focus_score(out) / f0})
    b = pd.DataFrame(rows_b).groupby("dataset").mean().round(3)
    c = pd.DataFrame(rows_c).groupby(["dataset", "filter"]).mean().round(1)
    b.to_csv(TABLES / "prep_clahe.csv"); c.to_csv(TABLES / "prep_denoise.csv")
    print(b); print(c)

    im = load_rgb(sample(list_images("bccd"), 1)[0])
    out = median_denoise(clahe_l(im))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].imshow(im); axes[0].set_title("BCCD ham"); axes[0].axis("off")
    axes[1].imshow(out); axes[1].set_title("CLAHE (L) + medyan"); axes[1].axis("off")
    axes[2].hist(cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[..., 0].ravel(), 64, alpha=.6, label="ham")
    axes[2].hist(cv2.cvtColor(out, cv2.COLOR_RGB2LAB)[..., 0].ravel(), 64, alpha=.6, label="CLAHE+medyan")
    axes[2].set_title("L kanalı histogramı"); axes[2].legend()
    fig.tight_layout(); fig.savefig(FIGURES / "prep_clahe_example.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    part_a(); part_b_c()
