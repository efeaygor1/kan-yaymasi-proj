"""Step-by-step figures for the second report. Every figure answers one question on real images.

No new experiment: the models and settings are those of the prototype, the images are examples chosen to
SHOW an effect (the averages are in the tables). The numbers written in the panels are also saved, so that
the report text can quote them.

Output: figures/r2_*.png, tables/report2_examples.json
"""
import importlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src import wbc as wbc_mod  # noqa: E402
from src.config import FIGURES, PROCESSED, RAW, SEED, TABLES  # noqa: E402
from src.datasets import crop_label, list_images, load_rgb  # noqa: E402
from src.pipeline import MODELS, SmearAnalyzer, square_crop  # noqa: E402
from src.preprocessing import stretch_contrast  # noqa: E402
from src.rbc_segmentation import foreground_mask, segment_rbc, split_touching  # noqa: E402
from src.report import COLOURS, WBC_TR, html_report, num  # noqa: E402

ladder = importlib.import_module("35_segmentation_ladder")
ku = importlib.import_module("31_wbc_ku_optofil")

INK, MUTED, BAD, GOOD = "#1c2024", "#4b5563", "#c62828", "#1b7f3b"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
CHULA, TXL = RAW / "chula" / "Dataset", PROCESSED / "txlpbc_yolo" / "images" / "test"
shown = {}                                     # numbers that appear in the figures


# ------------------------------------------------------------------ drawing helpers
def panels(images, titles, notes, name, cols=None, arrows=True, colours=None, width=9.0):
    """A chain of panels: method name above, what we see below, arrows in between.
    width in inches: the figure is printed about 6.5 inches wide, so a wider one gets unreadable text."""
    cols = cols or len(images)
    size = width / cols
    rows = -(-len(images) // cols)
    ratio = images[0].shape[0] / images[0].shape[1]
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols, rows * (size * ratio + 0.75)), squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(images):]:
        ax.axis("off")
    for i, (ax, im) in enumerate(zip(axes, images)):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(titles[i], fontsize=10.5, fontweight="bold", color=INK, loc="left")
        ax.text(0, -0.04, notes[i], transform=ax.transAxes, va="top", fontsize=9.5, color=(colours or {}).get(i, MUTED))
    fig.tight_layout(w_pad=1.8, h_pad=1.0)
    if arrows:
        for i in range(len(images) - 1):
            if (i + 1) % cols:
                fig.add_artist(ConnectionPatch((1, 0.5), (0, 0.5), axes[i].transAxes, axes[i + 1].transAxes,
                                               arrowstyle="-|>", color=INK, lw=1.8, mutation_scale=15, shrinkA=1, shrinkB=1))
    fig.savefig(FIGURES / name, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def boxes_on(rgb, det, colour=None, width=3):
    out = rgb.copy()
    for d in det.itertuples():
        c = colour or (COLOURS[d.cls] if d.counted else (220, 30, 30))
        cv2.rectangle(out, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), c, width)
    return out


def contours_on(rgb, labels, colour=(255, 200, 0), width=2):
    out = rgb.copy()
    for i in np.unique(labels[labels > 0]):
        cs, _ = cv2.findContours((labels == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, colour, width)
    return out


# ------------------------------------------------------------------ 1. the method in one diagram
def method_diagram():
    fig, ax = plt.subplots(figsize=(10.2, 8.9))
    ax.set_xlim(-1, 121); ax.set_ylim(0, 102); ax.axis("off")
    classic, deep, plain = ("#e3eefc", "#2a6fc9"), ("#fdebd8", "#d9731a"), ("#f1f3f5", "#8a94a0")

    def box(x, y, w, h, head, text, kind):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=kind[0], ec=kind[1], lw=1.6))
        lines = text.count("\n") + 1 if text else 0
        ax.text(x + w / 2, y + h / 2 + 1.35 * lines, head, ha="center", va="center", fontsize=12.5, fontweight="bold", color=INK)
        if text:
            ax.text(x + w / 2, y + h / 2 - 1.5, text, ha="center", va="center", fontsize=10, color=INK, linespacing=1.3)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, lw=1.7, color=INK, shrinkA=0, shrinkB=0))

    box(42, 96, 36, 5.5, "Yayma görüntüsü", "", plain)
    box(20, 84.5, 80, 8.5, "1. Kalite kontrolü", "Laplacian varyansı (odak), ortalama parlaklık → kötüyse uyarı", classic)
    box(20, 73, 80, 8.5, "2. Kontrast germe", "yalnızca aşırı parlak görüntüde ve yalnızca tespitten önce", classic)
    box(20, 61.5, 80, 8.5, "3. Hücre tespiti ve sayımı: YOLO", "üç sınıf: eritrosit, lökosit, trombosit; kenar kuralıyla sayım", deep)
    for y in (96, 84.5, 73):
        arrow(60, y, 60, y - 3)

    ax.plot([19, 106.5], [58.3, 58.3], color=INK, lw=1.7)
    ax.plot([60, 60], [61.5, 58.3], color=INK, lw=1.7)
    for x, t, c in ((19, "Lökosit kutuları", "#8228c8"), (64.5, "Eritrosit kutuları", "#1e9646"), (106.5, "Trombosit kutuları", "#c96400")):
        arrow(x, 58.3, x, 53.6)
        ax.text(x, 51.8, t, ha="center", va="center", fontsize=12, color=c, fontweight="bold")

    box(0, 39.5, 37, 9.5, "Reinhard (Lab)", "kesitin rengi eğitim setinin\nboyasına benzetilir", classic)
    box(0, 24, 37, 11.5, "DenseNet-121 (CNN)", "5 alt tip: nötrofil, lenfosit,\nmonosit, eozinofil, bazofil", deep)
    arrow(19, 39.5, 19, 35.5)

    box(40, 39.5, 49, 9.5, "Bölütleme", "yeşil kanal, medyan, Otsu, açma,\ndelik doldurma, watershed", classic)
    box(40, 17, 27, 18.5, "Ölçüm", "göreli alan,\ndairesellik, eksantriklik,\nmerkezî solukluk\n→ Random Forest", classic)
    box(70, 17, 19, 18.5, "ResNet-18", "CNN; girdisi\nhücre görüntüsü", deep)
    arrow(53.5, 39.5, 53.5, 35.5); arrow(79.5, 39.5, 79.5, 35.5)

    box(94, 39.5, 25, 9.5, "Sayım", "başka ölçüm\nyapılmaz", classic)

    box(20, 0.8, 80, 7.5, "Dijital yayma raporu", "sayımlar, lökosit alt tipleri, eritrosit ölçümleri ve uyarılar", plain)
    ax.plot([19, 106.5], [11.3, 11.3], color=INK, lw=1.7)
    ax.plot([19, 19], [24, 11.3], color=INK, lw=1.7); ax.plot([106.5, 106.5], [39.5, 11.3], color=INK, lw=1.7)
    for x in (53.5, 79.5):
        ax.plot([x, x], [17, 11.3], color=INK, lw=1.7)
    arrow(60, 11.3, 60, 8.3)

    for y, (fc, ec), t in ((98, classic, "Klasik yöntem"), (93.5, deep, "Derin öğrenme")):
        ax.add_patch(FancyBboxPatch((98, y), 3.5, 2.4, boxstyle="round,pad=0,rounding_size=0.5", fc=fc, ec=ec, lw=1.6))
        ax.text(103, y + 1.2, t, va="center", fontsize=11.5, color=INK)
    fig.savefig(FIGURES / "r2_method.png", dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ journey (scripts/36) re-arranged for a page
def journey():
    """Same panels as journey.png, three per row instead of five, otherwise the text is too small on paper."""
    im = plt.imread(FIGURES / "journey.png")[:, :, :3]
    step, top = 444, (0, 520, 1050)
    cell = lambda row, col, h: im[top[row]:top[row] + h, 12 + col * step:12 + col * step + step]  # noqa: E731
    j = pd.read_csv(TABLES / "journey.csv").set_index("name").value
    rows = [np.hstack([cell(0, c, 490) for c in range(3)]), np.hstack([cell(1, c, 480) for c in range(3)]),
            np.hstack([cell(1, 3, 480)[45:], cell(1, 4, 480)[45:], np.ones_like(cell(1, 4, 480)[45:])]),
            np.hstack([cell(2, c, 590) for c in range(3)])]
    page = np.vstack(rows)
    fig = plt.figure(figsize=(page.shape[1] / 150, page.shape[0] / 150))
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(page); ax.axis("off")
    x0, y0 = 2 * step + 25, 490 + 480 + 30
    ax.text(x0, y0, "Ölçülen iki eritrosit", fontsize=12.5, fontweight="bold", color=INK)
    lines = [("", "A", "B")] + [(t, num(f(float(j[f"A_{k}"])), 2), num(f(float(j[f"B_{k}"])), 2)) for t, k, f in (
        ("Göreli alan", "rel_area", float), ("Dairesellik", "circularity", float), ("Eksantriklik", "eccentricity", float),
        ("Merkezî solukluk", "pallor_ratio", float))]
    for i, (t, a, b) in enumerate(lines):
        y = y0 + 55 + 48 * i
        for x, v, ha in ((x0, t, "left"), (x0 + 300, a, "right"), (x0 + 385, b, "right")):
            ax.text(x, y, v, fontsize=11, ha=ha, color=INK, fontweight="bold" if i == 0 else "normal")
        ax.plot([x0, x0 + 385], [y + 15] * 2, color="#dfe3e8", lw=1)
    ax.set_xlim(0, page.shape[1]); ax.set_ylim(page.shape[0], 0)
    fig.savefig(FIGURES / "r2_journey.png", dpi=200, facecolor="white")
    plt.close(fig)


def ladder_chart():
    d = pd.read_csv(TABLES / "rbc_ladder.csv")
    up = d[d.deney == "merdiven"]
    no_open = d[d["adım"].str.endswith("eksik adım: Açma")].iloc[0]
    names = ["Sabit eşik", *up["adım"].iloc[1:], "Tam yöntem, açma çıkarılınca"]
    found = [*up["tek_basina_bulunan_%"], no_open["tek_basina_bulunan_%"]]
    bits = [*up["kucuk_parca_goruntu_basina"], no_open["kucuk_parca_goruntu_basina"]]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7), sharey=True, width_ratios=[1.5, 1])
    for ax, v, t in zip(axes, (found, bits), ("Bulunan ve ayrılan hücre (%)", "Sahte küçük parça (adet)")):
        ax.barh(range(len(v)), v, color=["#2a6fc9"] * (len(v) - 1) + ["#d9731a"], height=0.62)
        for y, x in enumerate(v):
            ax.text(x, y, " " + num(x), va="center", fontsize=9.5, color=INK)
        ax.set_title(t, fontsize=10.5, loc="left", fontweight="bold", color=INK)
        ax.set_yticks(range(len(v)), names, fontsize=9.5)
        ax.set_xlim(0, max(v) * 1.2); ax.xaxis.set_visible(False); ax.tick_params(left=False)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIGURES / "r2_ladder.png", dpi=220, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ the report the prototype writes
def smear_report(system):
    """Screenshot of the HTML report of the journey image (headless Edge), upper part only."""
    rgb = load_rgb(CHULA / "46.jpg")
    limits = json.loads((TABLES / "pipeline_alert_limits.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "rapor.html"
        page.write_text(html_report(rgb, system.analyze(rgb), limits), encoding="utf-8")
        subprocess.run([EDGE, "--headless", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2", f"--user-data-dir={tmp}/p",
                        "--window-size=840,880", f"--screenshot={FIGURES / 'r2_report.png'}", page.as_uri()], check=True, timeout=120)


# ------------------------------------------------------------------ 2. quality / contrast stretch
def bright(system):
    rgb = load_rgb(CHULA / "735.jpg")
    det = system.detect(rgb)
    limits, system.quality_thr = system.quality_thr, (*system.quality_thr[:2], np.inf)   # switch the stretch off
    raw = system.detect(rgb)
    system.quality_thr = limits
    n0, n1 = int((raw.cls == "RBC").sum()), int((det.cls == "RBC").sum())
    shown["bright"] = {"raw": n0, "stretched": n1}
    s = stretch_contrast(rgb)
    panels([boxes_on(rgb, raw), s, boxes_on(s, det)], ["YOLO, özgün görüntüde", "Kontrast germe", "YOLO, gerilmiş kopyada"],
           [f"{n0} eritrosit bulundu", "her kanal 60–230 aralığına yayılır", f"{n1} eritrosit bulundu"], "r2_bright.png",
           colours={0: BAD, 2: GOOD})


# ------------------------------------------------------------------ 3. why a detector: Otsu fails next to a WBC
def otsu_vs_yolo(system):
    name = "be3902bdb5475308b8d023413e119916.png"
    rgb = load_rgb(TXL / name)
    per = pd.read_csv(TABLES / "rbc_count_classical_per_image.csv").set_index("image").loc[name]
    g = cv2.medianBlur(rgb[:, :, 1], 5)
    raw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    det = system.detect(rgb)
    n = int(((det.cls == "RBC") & det.counted).sum())
    shown["otsu"] = {"true": int(per.true), "classical": int(per.classical), "yolo": n}
    panels([rgb, g, raw, boxes_on(rgb, det[det.counted])], ["Yayma görüntüsü", "Yeşil kanal + medyan", "Otsu", "YOLO"],
           [f"etikette {per.true} eritrosit", "lökosit çok koyu,\neritrosit açık gri", f"yalnızca lökosit ayrıldı;\nsayılan eritrosit: {per.classical}",
            f"{n} eritrosit, 1 lökosit"], "r2_otsu_yolo.png", colours={2: BAD, 3: GOOD})


# ------------------------------------------------------------------ 4. cells cut by the edge
def edge(system):
    name = "8d50f1971dd85882aa50d72988889b94.png"
    rgb = load_rgb(TXL / name)
    det = system.detect(rgb)
    rbc = det[det.cls == "RBC"]
    true = int(pd.read_csv(TABLES / "rbc_count_classical_per_image.csv").set_index("image").true[name])
    shown["edge"] = {"true": true, "all": len(rbc), "counted": int(rbc.counted.sum())}
    panels([rgb, boxes_on(rgb, rbc, COLOURS["RBC"]), boxes_on(rgb, rbc)], ["Yayma görüntüsü", "YOLO, kuralsız", "Kenar kuralı"],
           [f"etikette {true} eritrosit", f"{len(rbc)} eritrosit", f"{int(rbc.counted.sum())} eritrosit (kırmızı: sayılmayan)"],
           "r2_edge.png", colours={1: BAD, 2: GOOD})


# ------------------------------------------------------------------ 5. touching cells
def touching():
    rgb = load_rgb(CHULA / "523.jpg")
    cut = np.s_[0:165, 330:550]
    g = cv2.medianBlur(rgb[:, :, 1], 5)
    raw = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    filled, pallor, r = foreground_mask(rgb)
    dist = cv2.distanceTransform(filled.astype(np.uint8), cv2.DIST_L2, 5)
    labels = split_touching(filled, r)
    blobs, cells = ndi.label(filled[cut])[1], len(np.unique(labels[cut])) - 1
    shown["touching"] = {"blobs": blobs, "cells": cells}
    fill = np.dstack([np.where(filled, 255, 0).astype(np.uint8)] * 3)
    fill[pallor] = (240, 170, 60)
    heat = cv2.applyColorMap((255 * dist / dist[cut].max()).clip(0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[:, :, ::-1]
    panels([rgb[cut], g[cut], 255 * raw[cut].astype(np.uint8), fill[cut], heat[cut], contours_on(rgb, labels, width=1)[cut]],
           ["Yayma görüntüsü", "Yeşil kanal + medyan", "Otsu + açma", "Delik doldurma", "Mesafe dönüşümü", "Watershed"],
           ["birbirine değen hücreler var", "eritrosit yeşil ışığı soğurur,\nkoyu görünür", "soluk merkezler delik kaldı",
            f"turuncu: doldurulan merkez;\n{blobs} ayrı parça", "parlak tepe: hücre merkezi", f"tepelerden başlayan bölgeler;\n{cells} ayrı hücre"],
           "r2_touching.png", cols=3, colours={3: BAD, 5: GOOD})


# ------------------------------------------------------------------ 6. the opening step does harm
def opening():
    rgb = load_rgb(CHULA / "36.jpg")
    cut = np.s_[0:130, 90:290]
    g = rgb[:, :, 1]
    masks = [255 * (ladder.segment(rgb, g, s) > 0).astype(np.uint8)[cut] for s in
             (["median"], ["median", "opening"], ["median", "opening", "holes"], ["median", "holes"])]
    panels([rgb[cut], *masks], ["Yayma görüntüsü", "Otsu", "Otsu + açma", "Açma, sonra\ndelik doldurma", "Açma yok,\ndelik doldurma"],
           ["merkezi çok soluk\nhücreler", "ince halkalar", "halkalar koptu", "delik kapanmadı", "çoğu hücre dolu"],
           "r2_opening.png", arrows=False, colours={2: BAD, 3: BAD, 4: GOOD})


# ------------------------------------------------------------------ 7. stain colour and the WBC subtype
@torch.no_grad()
def classify(model, rgb224):
    p = torch.softmax(model(wbc_mod.to_input(torch.from_numpy(rgb224[None].copy()), torch.device("cpu"))), 1)[0].numpy()
    return wbc_mod.CLASSES[int(p.argmax())], float(p.max())


def small(rgb):
    return cv2.resize(rgb, (wbc_mod.SIZE, wbc_mod.SIZE), interpolation=cv2.INTER_AREA)


def stain(rgb):
    """Typical background colour (brightest quarter of the pixels) and nucleus colour (darkest 8 %)."""
    L = rgb.mean(2)
    return [np.median(rgb[m], axis=0) / 255 for m in (L > np.percentile(L, 75), L < np.percentile(L, 8))]


def colour(system):
    """Top: one monocyte of another hospital before / after Reinhard, next to a monocyte of the training set.
    Bottom: the same step on all test images (macro F1 of the chosen model). Both cells were picked by eye because
    they are sharp; the KU-Optofil cell is one that the model gets wrong without and right with Reinhard."""
    ref = load_rgb(PROCESSED / "wbc_224" / "raabin_train/monocyte/95-8-3-2_450_1.jpg")
    df = ku.test_images()
    raw = small(load_rgb(df[df.file.astype(str).str.endswith("1604330650_012.jpg")].file.iloc[0]))
    rei = wbc_mod.normalise(raw, "reinhard", system.colour)
    (a, pa), (b, pb) = classify(system.wbc, raw), classify(system.wbc, rei)
    assert a == "basophil" and b == "monocyte"
    shown["colour_monocyte"] = {"raw": WBC_TR[a].lower(), "raw_prob": round(100 * pa), "reinhard": WBC_TR[b].lower(), "reinhard_prob": round(100 * pb)}

    fig = plt.figure(figsize=(8.6, 5.15))
    top = fig.add_gridspec(1, 3, left=0.01, right=0.99, top=0.91, bottom=0.42, wspace=0.16)
    axes = [fig.add_subplot(g) for g in top]
    info = [("1. Modelin öğrendiği renkler", "Eğitim setinden bir monosit", "", INK),
            ("2. Başka hastaneden bir monosit", f"Model: {WBC_TR[a].lower()} (%{100 * pa:.0f})", "  ✗ yanlış", BAD),
            ("3. Aynı hücre, renkleri düzeltilmiş", f"Model: {WBC_TR[b].lower()} (%{100 * pb:.0f})", "  ✓ doğru", GOOD)]
    for ax, im, (title, text, mark, c) in zip(axes, (ref, raw, rei), info):
        ax.imshow(im[12:212, 2:222]); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=INK)
        ax.text(0.5, -0.05, text + mark, transform=ax.transAxes, ha="center", va="top", fontsize=10.5, color=c, fontweight="bold" if mark else "normal")
        for x, (name, col) in zip((0.10, 0.55), zip(("zemin", "çekirdek"), stain(im))):
            ax.add_patch(plt.Rectangle((x, -0.27), 0.09, 0.09, transform=ax.transAxes, fc=col, ec=MUTED, lw=0.8, clip_on=False))
            ax.text(x + 0.115, -0.225, name, transform=ax.transAxes, va="center", fontsize=9.5, color=MUTED)
    fig.add_artist(ConnectionPatch((1, 0.5), (0, 0.5), axes[1].transAxes, axes[2].transAxes, arrowstyle="-|>", color=INK, lw=2, mutation_scale=16, shrinkA=1, shrinkB=1))

    w = pd.concat([pd.read_csv(TABLES / "wbc_scores.csv"), pd.read_csv(TABLES / "wbc_ku_optofil.csv")])
    w = w[w.model == "densenet121_renkart"].set_index(["test_set", "norm"])["macro_F1_%"]
    ax = fig.add_axes([0.06, 0.035, 0.88, 0.205])
    for i, (key, label) in enumerate((("Raabin Test-B (başka kamera)", "Raabin, başka kamera"), ("PBC (başka laboratuvar)", "PBC (İspanya)"), ("KU-Optofil (Türkiye)", "KU-Optofil (Türkiye)"))):
        for dx, norm, c in ((-0.2, "none", "#9aa3ad"), (0.2, "reinhard", "#2a6fc9")):
            ax.bar(i + dx, w[key, norm], width=0.36, color=c, label={"none": "özgün renkler", "reinhard": "renkleri düzeltilmiş"}[norm] if i == 0 else None)
            ax.text(i + dx, w[key, norm] + 2, num(w[key, norm] + 1e-6), ha="center", fontsize=9.5, color=INK)
        ax.text(i, -5, label, ha="center", va="top", fontsize=9.5, color=INK)
    ax.set_ylim(0, 100); ax.set_xlim(-0.6, 2.6); ax.set_yticks([]); ax.set_xticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.98), ncols=2, frameon=False, fontsize=9.5, borderaxespad=0)
    ax.text(-0.6, 108, "Bütün test görüntülerinde makro F1 (%)", fontsize=10.5, fontweight="bold", color=INK)
    fig.savefig(FIGURES / "r2_colour.png", dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ------------------------------------------------------------------ 8. where does the network look?
def gradcam(system):
    man = pd.read_csv(PROCESSED / "wbc_224" / "manifest.csv")
    f = man[(man.set == "raabin_testA") & (man.cls == "basophil") & ~man.shared_photo].sample(1, random_state=SEED).file.iloc[0]
    im = load_rgb(PROCESSED / "wbc_224" / f)
    old = wbc_mod.build_model("efficientnet_b0", pretrained=False)
    old.load_state_dict(torch.load(MODELS / "lokosit_h3" / "efficientnet_b0.pt", map_location="cpu"))
    out, notes = [im], ["Raabin, bazofil"]
    for m in (old, system.wbc):
        cam, p = wbc_mod.grad_cam(m, wbc_mod.to_input(torch.from_numpy(im[None].copy()), torch.device("cpu")))
        heat = cv2.applyColorMap((255 * cam).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
        out.append((0.55 * im + 0.45 * heat).astype(np.uint8))
        notes.append(f"{WBC_TR[wbc_mod.CLASSES[int(p.argmax())]].lower()} (%{100 * p.max():.0f})")
    panels(out, ["Lökosit kesiti", "İlk EfficientNet-B0", "Renk artırımlı\nDenseNet-121"], notes, "r2_gradcam.png", width=7.2, arrows=False)


# ------------------------------------------------------------------ 9. known mistakes of the prototype
def failures(system):
    ims, notes = [], []

    def add(rgb, box, text, f=1.7):
        ims.append(small(square_crop(rgb, box, f)))
        notes.append(text)

    rgb = load_rgb(ROOT / "examples" / "1_bccd.jpg")
    r = system.analyze(rgb)
    w = r["wbc"].iloc[0]
    add(rgb, (w.x1, w.y1, w.x2, w.y2), f"görünüm: nötrofil\nsistem: {WBC_TR[w.subtype].lower()} (%{100 * w.prob:.0f})", 1.3)
    shown["failure_bccd"] = {"subtype": WBC_TR[w.subtype].lower(), "prob": round(100 * float(w.prob))}
    for k in ("167", "653"):                   # two of the four cells named in the README
        rgb = load_rgb(CHULA / f"{k}.jpg")
        d = system.detect(rgb)
        b = d[d.cls == "WBC"].iloc[0]
        add(rgb, (b.x1, b.y1, b.x2, b.y2), "görünüm: eritrosit\nsistem: lökosit")
    t = pd.read_csv(TABLES / "pipeline_wbc.csv")
    t = t[(t.source == "PBC") & (t.cls == "monocyte") & (t.pred == "basophil")].iloc[0]
    rgb = load_rgb(TXL / t.image)
    b = system.detect(rgb).query("cls == 'WBC'").iloc[0]
    add(rgb, (b.x1, b.y1, b.x2, b.y2), "etiket: monosit\nsistem: bazofil")
    t = pd.read_csv(TABLES / "wbc_ku_optofil_prototype.csv")
    t = t[(t.cls == "eosinophil") & (t.pred == "neutrophil")].iloc[0]
    df = ku.test_images()
    rgb = load_rgb(next(f for f in df[df.cls == "eosinophil"].file if Path(f).name == t.image))
    b = system.detect(rgb).query("cls == 'WBC'").iloc[0]
    add(rgb, (b.x1, b.y1, b.x2, b.y2), "etiket: eozinofil\nsistem: nötrofil")
    panels(ims, ["BCCD", "Chula", "Chula", "PBC", "KU-Optofil"], notes, "r2_failures.png", arrows=False)


# ------------------------------------------------------------------ numbers that only scripts/20 printed
def alert_test():
    """Sensitivity / specificity of the "many abnormal cells" warning on the Chula test images (as in scripts/20)."""
    ev = importlib.import_module("20_pipeline_evaluate")
    d = pd.read_csv(TABLES / "pipeline_images.csv")
    d = d[(d.source == "Chula") & (d.part == "test") & d.reliable & (d.measured >= ev.MIN_CELLS)]
    truth = d.image.map(ev.true_abnormal_pct) > 50
    alarm = d.abnormal_pct > json.loads((TABLES / "pipeline_alert_limits.json").read_text())["abnormal_pct"]
    shown["alert"] = {"sensitivity": round(100 * float(alarm[truth].mean()), 1), "abnormal_images": int(truth.sum()),
                      "specificity": round(100 * float((~alarm)[~truth].mean()), 1), "other_images": int((~truth).sum())}


def main():
    method_diagram()
    journey()
    ladder_chart()
    touching()
    opening()
    alert_test()
    system = SmearAnalyzer()
    for f in (smear_report, bright, otsu_vs_yolo, edge, colour, gradcam, failures):
        f(system)
        print(f.__name__, flush=True)
    (TABLES / "report2_examples.json").write_text(json.dumps(shown, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(shown, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
