"""Easy-to-read figures for the report.

No new experiment here: numbers come from outputs/tables/*.csv (scripts 01-05).
Only a few images are loaded again to SHOW what the numbers mean.
"""
import random
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.filters import threshold_otsu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, SEED, TABLES  # noqa: E402
from src.datasets import list_images, load_rgb  # noqa: E402
from src.preprocessing import clahe_l  # noqa: E402
from src.quality import brightness, focus_score  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
C_RAW, C_REI, C_HM = "#9CA3AF", "#2563EB", "#16A34A"
OK, BAD = "#16A34A", "#DC2626"
tr1 = lambda v: f"{v:.1f}".replace(".", ",")  # noqa: E731


def bar_labels(ax, bars, fmt="{:.0f}", horizontal=False):
    for b in bars:
        v = b.get_width() if horizontal else b.get_height()
        if horizontal:
            ax.text(v, b.get_y() + b.get_height() / 2, " " + fmt.format(v).replace(".", ","), va="center", fontsize=8)
        else:
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v).replace(".", ","), ha="center", va="bottom", fontsize=8)


# ------------------------------------------------------------ 1. class distribution
def fig_classes():
    det = pd.read_csv(TABLES / "det_box_counts.csv", index_col=0)
    chula = pd.read_csv(TABLES / "chula_cell_counts.csv", index_col=0)["cells"]
    wbc = pd.read_csv(TABLES / "wbc_class_counts.csv", index_col=0)
    tr_rbc = {"Normal": "Normal", "Spherocyte": "Sferosit", "Target": "Hedef hücre", "Ovalocyte": "Ovalosit",
              "Stomatocyte": "Stomatosit", "Hypochromia": "Hipokromi", "Elliptocyte": "Eliptosit",
              "Schistocyte": "Şistosit", "Burr": "Burr (ekinosit)", "Macrocyte": "Makrosit",
              "Microcyte": "Mikrosit", "Teardrop": "Gözyaşı hücresi", "Uncategorised": "Sınıflanmamış"}
    tr_wbc = {"neutrophil": "Nötrofil", "lymphocyte": "Lenfosit", "monocyte": "Monosit",
              "eosinophil": "Eozinofil", "basophil": "Bazofil"}

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), gridspec_kw={"width_ratios": [1, 1.2, 1.1]})
    ax = axes[0]
    names = {"WBC": "Lökosit\n(WBC)", "RBC": "Eritrosit\n(RBC)", "Platelets": "Trombosit"}
    x = np.arange(3); w = .38
    for k, (col, c) in enumerate([("BCCD", "#60A5FA"), ("TXL-PBC", "#F59E0B")]):
        bar_labels(ax, ax.bar(x + (k - .5) * w, det.loc[list(names), col], w, label=col, color=c))
    ax.set_xticks(x, names.values()); ax.legend(); ax.set_ylabel("etiketli hücre (kutu) sayısı")
    ax.set_title("(a) Tespit setleri: hangi hücreden kaç tane?", loc="left", fontsize=10.5)

    ax = axes[1]
    s = chula.rename(index=tr_rbc).sort_values()
    bar_labels(ax, ax.barh(s.index, s.values, color="#34D399"), horizontal=True)
    ax.set_xlabel("hücre sayısı"); ax.set_xlim(0, s.max() * 1.18)
    ax.set_title("(b) Chula-RBC-12: eritrosit şekil sınıfları", loc="left", fontsize=10.5)

    ax = axes[2]
    s = wbc.loc[list(tr_wbc)].rename(index=tr_wbc)
    y = np.arange(5)
    for k, (col, c) in enumerate([("Raabin-WBC", "#F87171"), ("PBC (Acevedo)", "#A78BFA")]):
        bar_labels(ax, ax.barh(y + (k - .5) * w, s[col], w, label=col, color=c), horizontal=True)
    ax.set_yticks(y, s.index); ax.invert_yaxis(); ax.legend(loc="lower right"); ax.set_xlim(0, s.values.max() * 1.2)
    ax.set_xlabel("görüntü sayısı"); ax.set_title("(c) Lökosit setleri: ortak 5 alt tip", loc="left", fontsize=10.5)
    fig.tight_layout(); fig.savefig(FIGURES / "r_class_distribution.png", dpi=150); plt.close(fig)


# ------------------------------------------------------------ 2. colour gap (Delta E)
def fig_color_gap():
    gap = pd.read_csv(TABLES / "prep_color_gap.csv")
    groups = [("TXL-PBC", "BCCD"), ("Chula-RBC-12", "BCCD"), ("PBC (Acevedo)", "Raabin-WBC")]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(groups)); w = .26
    for k, (m, lab, c) in enumerate([("yok", "Ham (işlemsiz)", C_RAW), ("Reinhard", "Reinhard", C_REI),
                                     ("Histogram esleme", "Histogram eşleme", C_HM)]):
        vals = [gap[(gap.dataset == d) & (gap.method == m)].dE.iloc[0] for d, _ in groups]
        bar_labels(ax, ax.bar(x + (k - 1) * w, vals, w, label=lab, color=c), fmt="{:.1f}")
    ax.axhline(2.3, color="#111", ls="--", lw=1)
    ax.text(2.45, 2.6, "≈2,3: gözün zor fark\nettiği renk farkı", fontsize=8, ha="right")
    ax.set_xticks(x, [f"{d}\n(referans: {r})" for d, r in groups])
    ax.set_ylabel("ΔE (renk uzaklığı)")
    ax.set_title("Referans setin rengine uzaklık: çubuk ne kadar kısaysa renkler o kadar benzer", loc="left", fontsize=10.5)
    ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES / "r_color_gap.png", dpi=150); plt.close(fig)


# ------------------------------------------------------------ 3. CLAHE -> easier cell/background split
def otsu_mask(rgb):
    g = rgb[..., 1].astype(float)  # green channel: stained cells are darker than background
    t = threshold_otsu(g)
    a, b = g[g <= t], g[g > t]
    eta = (a.size / g.size) * (b.size / g.size) * (a.mean() - b.mean()) ** 2 / g.var()
    return g <= t, eta


def fig_clahe():
    paths = list_images("bccd")
    im = load_rgb(random.Random(SEED + 1).choice(paths))
    cl = clahe_l(im)
    (m0, e0), (m1, e1) = otsu_mask(im), otsu_mask(cl)
    L0 = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[..., 0].std()
    L1 = cv2.cvtColor(cl, cv2.COLOR_RGB2LAB)[..., 0].std()
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.6))
    for ax, img, t in [(axes[0, 0], im, f"Ham görüntü (kontrast = {L0:.0f})"),
                       (axes[0, 1], cl, f"CLAHE sonrası (kontrast = {L1:.0f})"),
                       (axes[1, 0], m0, f"Ham → Otsu maskesi (η = {e0:.2f})".replace(".", ",")),
                       (axes[1, 1], m1, f"CLAHE → Otsu maskesi (η = {e1:.2f})".replace(".", ","))]:
        ax.imshow(img, cmap="gray"); ax.set_title(t, fontsize=10); ax.axis("off")
    fig.text(.5, .005, "Maskede beyaz = Otsu'nun 'hücre' dediği pikseller, siyah = arka plan. "
                       "η 1'e ne kadar yakınsa ayrım o kadar temiz.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(FIGURES / "r_clahe_otsu.png", dpi=130); plt.close(fig)


# ------------------------------------------------------------ 4. quality check: what does it see?
def degrade(rgb):
    return [("Orijinal", rgb),
            ("Hafif bulanık\n(σ=1)", cv2.GaussianBlur(rgb, (0, 0), 1)),
            ("Bulanık\n(σ=2)", cv2.GaussianBlur(rgb, (0, 0), 2)),
            ("Çok bulanık\n(σ=3)", cv2.GaussianBlur(rgb, (0, 0), 3)),
            ("Karartılmış", (rgb.astype(np.float32) * .45).astype(np.uint8)),
            ("Soluklaştırılmış", (rgb.astype(np.float32) * .4 + 255 * .6).astype(np.uint8))]


def fig_quality_examples():
    thr = pd.read_csv(TABLES / "quality_thresholds.csv").set_index("score")["threshold"]
    f_thr, lo, hi = thr["focus (Laplacian var.)"], thr["brightness low (L)"], thr["brightness high (L)"]
    # a typical sharp BCCD image: the one with the median focus score in a fixed random sample
    cands = random.Random(SEED).sample(list_images("bccd"), 40)
    scored = sorted((focus_score(load_rgb(p)), p) for p in cands)
    im = load_rgb(scored[len(scored) // 2][1])
    fig, axes = plt.subplots(2, 3, figsize=(11, 8))
    h, w = im.shape[:2]
    for ax, (name, v) in zip(axes.ravel(), degrade(im)):
        f, b = focus_score(v), brightness(v)
        reasons = (["bulanık"] if f < f_thr else []) + (["karanlık"] if b < lo else []) + (["soluk"] if b > hi else [])
        ax.imshow(v[h // 4: 3 * h // 4, w // 4: 3 * w // 4]); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(name.replace("\n", " "), fontsize=12)
        verdict = "GEÇTİ" if not reasons else "UYARI: " + ", ".join(reasons)
        col = OK if not reasons else BAD
        ax.set_xlabel(f"odak = {tr1(f)}  (eşik {f_thr:.0f})\nparlaklık = {b:.0f}  ({lo:.0f}–{hi:.0f})\n{verdict}",
                      fontsize=11, color=col)
        for s in ax.spines.values():
            s.set_edgecolor(col); s.set_linewidth(3); s.set_visible(True)
    fig.tight_layout(); fig.savefig(FIGURES / "r_quality_examples.png", dpi=130); plt.close(fig)


def fig_quality_threshold():
    df = pd.read_csv(TABLES / "quality_scores.csv")
    f_thr = pd.read_csv(TABLES / "quality_thresholds.csv").set_index("score")["threshold"]["focus (Laplacian var.)"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    bins = np.logspace(0, 2, 45)
    good, bad = df[df.kind == "orig"].focus, df[df.kind.isin(["blur2", "blur3"])].focus
    ax.hist(good, bins=bins, color=OK, alpha=.7, label="orijinal (net) görüntüler")
    ax.hist(bad, bins=bins, color="#1E3A8A", alpha=.6, label="bulanıklaştırılmış kopyalar (σ=2, 3)")
    ax.axvspan(1, f_thr, color=BAD, alpha=.07)
    ax.axvline(f_thr, color=BAD, ls="--")
    ax.text(f_thr * .93, ax.get_ylim()[1] * .9, f"eşik = {f_thr:.0f}\n← bu taraf 'bulanık' uyarısı alır",
            color=BAD, ha="right", va="top", fontsize=9)
    ax.set_xscale("log"); ax.set_xlim(1, 100)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
    ax.set_xlabel("odak skoru (Laplacian varyansı) — sağa gidildikçe görüntü daha net")
    ax.set_ylabel("görüntü sayısı"); ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(FIGURES / "r_quality_threshold.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    fig_classes(); fig_color_gap(); fig_clahe(); fig_quality_examples(); fig_quality_threshold()
    print("ok")
