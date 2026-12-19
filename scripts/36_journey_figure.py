"""Report figure: one image travels through the whole system, every step shows its real output.

Image 46 of Chula-RBC-12 (test fold, no model was trained on it): sharp, one whole white blood cell. It is a
GOOD example, chosen because the red cell classes agree with the labels (counted below, written to the table);
the average performance is in rbc_system_compare.csv. All panels are real intermediate results of SmearAnalyzer.

Output: figures/journey.png, tables/journey.csv (the numbers shown, for the caption)
"""
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import ConnectionPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import wbc as wbc_mod  # noqa: E402
from src.config import FIGURES, RAW, TABLES  # noqa: E402
from src.datasets import CHULA_CLASSES, load_rgb  # noqa: E402
from src.pipeline import SmearAnalyzer  # noqa: E402
from src.report import ABNORMAL_RBC, COLOURS, RBC_TR, WBC_TR, num  # noqa: E402

IMAGE = "46"
ZOOM = (0, 170, 310, 402)          # x1, y1, x2, y2 in the original image: the part shown in row 2
INK, MUTED = "#1c2024", "#5b6470"


def outline(im, labels, colour_of):
    out = im.copy()
    for i in np.unique(labels[labels > 0]):
        cs, _ = cv2.findContours((labels == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, colour_of(i), 2)
    return out


def main():
    rgb = load_rgb(RAW / "chula" / "Dataset" / f"{IMAGE}.jpg")
    system = SmearAnalyzer()
    r = system.analyze(rgb)
    seg, cells, n = r["seg"], r["rbc"], r["counts"]
    x1, y1, x2, y2 = [int(v * seg["scale"]) for v in ZOOM]
    cut = np.s_[y1:y2, x1:x2]
    im = seg["image"][cut]

    boxes = rgb.copy()
    for d in r["detections"].itertuples():
        if d.counted:
            cv2.rectangle(boxes, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), COLOURS[d.cls], 2)

    by_id = cells.set_index("cell_id")
    def colour(i):
        if i not in by_id.index or not by_id.reliable[i]:
            return (150, 150, 150)
        return COLOURS["RBC"] if by_id.morphology[i] == "Normal" else ABNORMAL_RBC
    filled = np.where(seg["otsu"], 255, 0).astype(np.uint8)
    filled = np.dstack([filled] * 3)
    filled[seg["pallor"]] = (240, 170, 60)

    crop = r["wbc_crops"][0]
    norm = wbc_mod.normalise(crop, "reinhard", system.colour)
    x = wbc_mod.to_input(torch.from_numpy(norm[None]), torch.device("cpu"))
    cam = np.asarray(wbc_mod.grad_cam(system.wbc, x)[0]).squeeze()
    cam = cv2.resize(cam.astype(np.float32), norm.shape[1::-1])
    cam = (cam - cam.min()) / max(np.ptp(cam), 1e-6)
    heat = cv2.applyColorMap((255 * cam).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    heat = (0.6 * norm + 0.4 * heat).astype(np.uint8)

    # two whole cells inside the zoom window: the least and the most elongated one
    inside = cells[cells.reliable & cells.cx.between(x1 + 25, x2 - 25) & cells.cy.between(y1 + 25, y2 - 25)]
    a, b = inside.loc[inside.eccentricity.idxmin()], inside.loc[inside.eccentricity.idxmax()]

    fig = plt.figure(figsize=(15, 11.4))
    W, H, GAP, Y = 0.178, 0.235, 0.0195, (0.700, 0.405, 0.095)   # panel size, gap, bottom of each row

    def panel(row, col, image, title, note="", **kw):
        ax = fig.add_axes([0.012 + col * (W + GAP), Y[row], W, H])
        ax.imshow(image, **kw)
        ax.set_anchor("N")                 # wide and square panels start at the same height
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=13, color=INK, fontweight="bold", loc="left")
        ax.text(0, -0.035, note, transform=ax.transAxes, va="top", fontsize=10.5, color=MUTED)
        return ax

    def arrow(p, q, start=(1, 0.5), end=(0, 0.5), colour=INK):
        fig.add_artist(ConnectionPatch(start, end, p.transAxes, q.transAxes, arrowstyle="-|>", color=colour,
                                       lw=1.8, mutation_scale=15, shrinkA=1, shrinkB=1))

    lap = np.abs(cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F))
    p0 = panel(0, 0, rgb, "Yayma görüntüsü", "640 × 480 piksel")
    p1 = panel(0, 1, np.clip(lap * 4, 0, 255), "Laplacian (odak)",
               f"Odak skoru {num(r['quality']['focus'], 0)}, sınır {num(system.quality_thr[0], 0)}:\n"
               + ("görüntü güvenilir" if r["quality"]["reliable"] else "görüntü güvenilir değil"), cmap="gray")
    p2 = panel(0, 2, boxes, "YOLO (hücre tespiti)",
               f"{n['RBC']} eritrosit (yeşil), {n['WBC']} lökosit (mor),\n{n['Platelets']} trombosit (turuncu)")
    p2.add_patch(Rectangle(ZOOM[:2], ZOOM[2] - ZOOM[0], ZOOM[3] - ZOOM[1], fill=False, ec="black", lw=1.6, ls="--"))
    arrow(p0, p1); arrow(p1, p2)

    q = [panel(1, 0, cv2.medianBlur(im[:, :, 1], 5), "Yeşil kanal + medyan", "Eritrosit yeşil ışığı emer,\nkoyu görünür", cmap="gray"),
         panel(1, 1, seg["otsu"][cut], "Otsu + açma", "Eşik bu görüntüden\notomatik seçilir", cmap="gray"),
         panel(1, 2, filled[cut], "Delik doldurma", "Turuncu: doldurulan\nsoluk merkez"),
         panel(1, 3, outline(im, seg["labels"][cut], lambda i: (255, 200, 0)), "Watershed", "Her eritrosit kutusu bir\nbaşlangıç noktası; lökosit dışarıda"),
         panel(1, 4, outline(im, seg["labels"][cut], colour), "Ölçüm + sınıflandırma",
               "Yeşil: normal, kırmızı: biçimi farklı,\ngri: ölçümü güvenilir değil")]
    for c, name in ((a, "A"), (b, "B")):
        q[4].text(c.cx - x1, c.cy - y1, name, ha="center", va="center", fontsize=13, fontweight="bold", color="white",
                  bbox={"boxstyle": "circle,pad=0.15", "fc": INK, "ec": "none"})
    for s, e in zip(q, q[1:]):
        arrow(s, e)

    t = fig.add_axes([0.012 + 3 * (W + GAP), Y[0] + 0.02, 2 * W + GAP, H - 0.02])
    t.axis("off")
    t.set_title("Ölçülen iki eritrosit", fontsize=13, color=INK, fontweight="bold", loc="left")
    rows = [("", "Hücre A", "Hücre B"),
            ("Çap (görüntü ortancası = 1)", *[num(np.sqrt(c.rel_area), 2) for c in (a, b)]),
            ("Dairesellik", num(a.circularity, 2), num(b.circularity, 2)),
            ("Eksantriklik", num(a.eccentricity, 2), num(b.eccentricity, 2)),
            ("Merkezî solukluk", *[f"%{num(100 * c.pallor_ratio, 0)}" for c in (a, b)]),
            ("Sınıf (hibrit)", RBC_TR[a.morphology], RBC_TR[b.morphology])]
    for i, row in enumerate(rows):
        for xx, s, ha in zip((0, 0.72, 1.0), row, ("left", "right", "right")):
            t.text(xx, 0.9 - i * 0.155, s, transform=t.transAxes, ha=ha, va="center", fontsize=12, color=INK,
                   fontweight="bold" if i in (0, 5) else "normal")
        t.plot([0, 1], [0.825 - i * 0.155] * 2, color="#dfe3e8", lw=1, transform=t.transAxes, clip_on=False)
    t.set_xlim(0, 1); t.set_ylim(0, 1)

    k = r["wbc"].iloc[0]
    w = [panel(2, 0, crop, "Lökosit kesiti", "Genişliği eritrosit boyuna\ngöre seçilir"),
         panel(2, 1, norm, "Reinhard", "Renkler eğitim setinin\nboyasına benzetilir"),
         panel(2, 2, heat, "DenseNet-121 + Grad-CAM", "Kırmızı: kararı en çok\netkileyen bölge")]
    for s, e in zip(w, w[1:]):
        arrow(s, e)
    prob = pd.Series(r["wbc_prob"][0], index=[WBC_TR[c] for c in wbc_mod.CLASSES]).sort_values()
    z = fig.add_axes([0.012 + 3 * (W + GAP) + 0.075, Y[2], 2 * W + GAP - 0.115, H])
    z.barh(prob.index, prob, color=["#a9b1bb"] * 4 + ["#8228c8"], height=0.6)
    for i, v in enumerate(prob):
        z.text(v, i, f" %{num(100 * v, 0)}", va="center", fontsize=11, color=INK)
    z.set_title("Alt tip olasılığı", fontsize=13, color=INK, fontweight="bold", loc="left")
    z.set_xlim(0, 1.1); z.xaxis.set_visible(False)
    z.tick_params(left=False, labelsize=11.5)
    z.spines[["top", "right", "bottom"]].set_visible(False)

    # branches: the dashed window goes to row 2, the WBC box to row 3
    fig.text(0.012, 0.973, "1. Görüntü kontrolü ve hücrelerin bulunması", fontsize=13.5, color="#2a6fc9", fontweight="bold")
    fig.text(0.012, 0.678, "2. Eritrositler (kesikli çerçevenin içi büyütülmüş)", fontsize=13.5, color="#2a6fc9", fontweight="bold")
    fig.text(0.012, 0.368, "3. Lökosit (mor kutu)", fontsize=13.5, color="#2a6fc9", fontweight="bold")
    fig.savefig(FIGURES / "journey.png", dpi=150, facecolor="white")

    labelled = []
    for line in (RAW / "chula" / "Label" / f"{IMAGE}.txt").read_text().split("\n"):
        if len(line.split()) >= 3:
            px, py, c = [int(v) for v in line.split()[:3]]
            i = seg["labels"][min(int(py * seg["scale"]), seg["labels"].shape[0] - 1),
                              min(int(px * seg["scale"]), seg["labels"].shape[1] - 1)]
            labelled.append(i in by_id.index and by_id.morphology[i] == CHULA_CLASSES[c])

    pd.Series({"focus": round(r["quality"]["focus"], 1), **n, "rbc_measured": int(cells.reliable.sum()),
               "rbc_called_normal": int((cells[cells.reliable].morphology == "Normal").sum()),
               "labelled_cells": len(labelled), "labelled_correct": sum(labelled),
               "wbc": k.subtype, "wbc_prob": round(k.prob, 3), "seconds": round(r["times"]["total"], 2),
               **{f"{m}_{c}": v for m, s in (("A", a), ("B", b)) for c, v in
                  s[["rel_area", "circularity", "eccentricity", "pallor_ratio", "morphology", "prob"]].items()}},
              name="value").to_csv(TABLES / "journey.csv", index_label="name")
    print(pd.read_csv(TABLES / "journey.csv").to_string(index=False))


if __name__ == "__main__":
    main()
