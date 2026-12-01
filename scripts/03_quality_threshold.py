"""Measure quality-check thresholds from real data (no guessing).

Idea: original smear images are assumed acceptable. We create degraded copies:
  - blur  : Gaussian blur, sigma = 1, 2, 3   (out-of-focus microscope)
  - dark  : intensity x 0.45                 (under-exposed / thick smear)
  - bright: washed-out  (img*0.4 + 255*0.6)  (over-exposed / weak stain)
Then for each score we pick the threshold that best separates "good" from
"bad" using Youden's J = TPR - FPR (= sensitivity + specificity - 1).

Images are split 50/50 (fixed seed): thresholds are chosen on the first half
and the detection rates are reported on the second half, so the reported
numbers are not measured on the same images used to choose the threshold.
"""
import random
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, SEED, TABLES  # noqa: E402
from src.datasets import SMEAR_SETS, list_images, load_rgb  # noqa: E402
from src.quality import brightness, focus_score  # noqa: E402

N_PER_SET = 150
BLUR_SIGMAS = [1, 2, 3]
TARGET_SIGMA = 2  # sigma >= 2 is treated as "should be rejected"


def degrade(rgb):
    out = {"orig": rgb}
    for s in BLUR_SIGMAS:
        out[f"blur{s}"] = cv2.GaussianBlur(rgb, (0, 0), s)
    out["dark"] = (rgb.astype(np.float32) * 0.45).astype(np.uint8)
    out["bright"] = (rgb.astype(np.float32) * 0.4 + 255 * 0.6).astype(np.uint8)
    return out


def youden(good, bad, bad_is_low=True):
    """Best threshold separating two score arrays. Returns (thr, J)."""
    good, bad = np.asarray(good), np.asarray(bad)
    cands = np.unique(np.concatenate([good, bad]))
    best = (None, -1)
    for t in cands:
        if bad_is_low:
            tpr, fpr = (bad < t).mean(), (good < t).mean()
        else:
            tpr, fpr = (bad > t).mean(), (good > t).mean()
        if tpr - fpr > best[1]:
            best = (float(t), float(tpr - fpr))
    return best


def main():
    rng = random.Random(SEED)
    rows = []
    for ds in SMEAR_SETS:
        paths = list_images(ds)
        paths = rng.sample(paths, min(N_PER_SET, len(paths)))
        for i, p in enumerate(paths):
            half = "tune" if i % 2 == 0 else "eval"
            for kind, im in degrade(load_rgb(p)).items():
                rows.append({"dataset": ds, "half": half, "kind": kind,
                             "focus": focus_score(im), "bright": brightness(im)})
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "quality_scores.csv", index=False)

    tune, ev = df[df.half == "tune"], df[df.half == "eval"]
    good_t = tune[tune.kind == "orig"]
    f_thr, f_j = youden(good_t.focus, tune[tune.kind.isin([f"blur{s}" for s in BLUR_SIGMAS if s >= TARGET_SIGMA])].focus)
    lo_thr, lo_j = youden(good_t.bright, tune[tune.kind == "dark"].bright, bad_is_low=True)
    hi_thr, hi_j = youden(good_t.bright, tune[tune.kind == "bright"].bright, bad_is_low=False)

    # evaluation on the held-out half
    res = []
    for kind, g in ev.groupby("kind"):
        flagged = (g.focus < f_thr) | (g.bright < lo_thr) | (g.bright > hi_thr)
        res.append({"kind": kind, "n": len(g), "flagged_%": round(100 * flagged.mean(), 1),
                    "focus_median": round(g.focus.median(), 1), "bright_median": round(g.bright.median(), 1)})
    res = pd.DataFrame(res).set_index("kind").loc[["orig"] + [f"blur{s}" for s in BLUR_SIGMAS] + ["dark", "bright"]]
    thr = pd.DataFrame([{"score": "focus (Laplacian var.)", "threshold": round(f_thr, 1), "youden_J": round(f_j, 3)},
                        {"score": "brightness low (L)", "threshold": round(lo_thr, 1), "youden_J": round(lo_j, 3)},
                        {"score": "brightness high (L)", "threshold": round(hi_thr, 1), "youden_J": round(hi_j, 3)}])
    thr.to_csv(TABLES / "quality_thresholds.csv", index=False)
    res.to_csv(TABLES / "quality_eval.csv")
    per_ds = ev[ev.kind == "orig"].groupby("dataset").apply(
        lambda g: round(100 * ((g.focus < f_thr) | (g.bright < lo_thr) | (g.bright > hi_thr)).mean(), 1),
        include_groups=False)
    per_ds.to_csv(TABLES / "quality_false_alarm_by_dataset.csv", header=["false_alarm_%"])
    print(thr.to_string(index=False)); print(); print(res.to_string()); print(); print("false alarm on originals:", per_ds.to_dict())

    # figure: focus score distributions (log scale) with the threshold
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    bins = np.logspace(np.log10(max(df.focus.min(), 0.1)), np.log10(df.focus.max()), 50)
    for kind, c in [("orig", "#2a7"), ("blur1", "#9bd"), ("blur2", "#57b"), ("blur3", "#225")]:
        axes[0].hist(df[df.kind == kind].focus, bins=bins, alpha=.6, label=kind, color=c)
    axes[0].axvline(f_thr, color="red", ls="--", label=f"eşik={f_thr:.0f}")
    axes[0].set_xscale("log"); axes[0].set_xlabel("Laplacian varyansı (log)"); axes[0].set_ylabel("görüntü sayısı")
    axes[0].set_title("Odak skoru: net vs. bulanıklaştırılmış"); axes[0].legend(fontsize=8)
    for kind, c in [("orig", "#2a7"), ("dark", "#333"), ("bright", "#db3")]:
        axes[1].hist(df[df.kind == kind].bright, bins=40, alpha=.6, label=kind, color=c)
    for t in (lo_thr, hi_thr):
        axes[1].axvline(t, color="red", ls="--")
    axes[1].set_xlabel("ortalama L (Lab)"); axes[1].set_title("Parlaklık: normal vs. karanlık / soluk"); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "quality_thresholds.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
