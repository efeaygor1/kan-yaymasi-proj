"""Turn the result of SmearAnalyzer.analyze() into the "digital smear report" (Turkish text).

  annotate()    image with the detected cells marked
  findings()    warnings with the number that caused them, so the reader can check the reason
  html_report() one self-contained HTML file (images are embedded), can be saved or printed
"""
import base64
import html

import cv2

WBC_TR = {"neutrophil": "Nötrofil", "lymphocyte": "Lenfosit", "monocyte": "Monosit",
          "eosinophil": "Eozinofil", "basophil": "Bazofil", "uncertain": "Belirsiz"}
RBC_TR = {"Normal": "Normal", "Macrocyte": "Makrosit", "Microcyte": "Mikrosit", "Spherocyte": "Sferosit",
          "Target": "Hedef hücre", "Stomatocyte": "Stomatosit", "Ovalocyte": "Ovalosit", "Teardrop": "Gözyaşı hücresi",
          "Burr": "Ekinosit (burr)", "Schistocyte": "Şistosit", "Uncategorised": "Sınıflanamayan",
          "Hypochromia": "Hipokrom", "Elliptocyte": "Eliptosit"}
COLOURS = {"WBC": (130, 40, 200), "RBC": (30, 150, 70), "Platelets": (230, 120, 0)}
ABNORMAL_RBC = (220, 30, 30)
NOT_COUNTED = (150, 150, 150)
# Morphology classes are shown only if at least this many RBCs could be measured. High-magnification
# fields (BCCD, PBC, Raabin: 4-6 cells) stay below it: there the classes are also NOT valid, because the
# classifier was trained on Chula only and calls more than half of mostly healthy cells abnormal (scripts/20).
MIN_CELLS = 20
DISCLAIMER = ("Bu rapor tanı koymaz. Laboratuvar uzmanına ön değerlendirme sunar; "
              "sonuçlar uzman tarafından mikroskopta doğrulanmalıdır.")


def annotate(rgb, result):
    """Box for WBC (with subtype) and platelets; RBC green = normal / not measured, red = abnormal shape,
    grey = thin slice at the image edge, not counted."""
    out = rgb.copy()
    if max(out.shape[:2]) < 900:                        # small images: enlarge, otherwise text is unreadable
        f = 900 / max(out.shape[:2])
        out = cv2.resize(out, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    else:
        f = 1.0
    cells = result["rbc"]
    abnormal = set()
    if len(cells) and cells.reliable.sum() >= MIN_CELLS:
        bad = cells[cells.reliable & ~cells.morphology.isin(["Normal", "Uncategorised"])]
        abnormal = set(bad.cell_id - 1)                 # cell_id - 1 = position among the RBC boxes
    det = result["detections"]
    i_rbc = i_wbc = 0
    for d in det.itertuples():
        p1, p2 = (int(d.x1 * f), int(d.y1 * f)), (int(d.x2 * f), int(d.y2 * f))
        if d.cls == "RBC":
            colour = ABNORMAL_RBC if i_rbc in abnormal else COLOURS["RBC"] if d.counted else NOT_COUNTED
            cv2.rectangle(out, p1, p2, colour, 2)
            i_rbc += 1
            continue
        cv2.rectangle(out, p1, p2, COLOURS[d.cls], 3)
        if d.cls == "WBC":
            w = result["wbc"].iloc[i_wbc]
            i_wbc += 1
            text = f"{w.subtype} {100 * w.prob:.0f}%"   # cv2 fonts have no Turkish letters -> English names
            y = p1[1] - 7 if p1[1] > 25 else p2[1] + 20     # no room above the box -> below it
            cv2.putText(out, text, (p1[0], y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 5, cv2.LINE_AA)
            cv2.putText(out, text, (p1[0], y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOURS["WBC"], 2, cv2.LINE_AA)
    return out


def num(x, digits=1):
    """Number with a decimal comma (Turkish)."""
    return f"{x:.{digits}f}".replace(".", ",")


def rbc_summary(cells):
    """Statistics over the cells whose outline is trusted (whole cell, segment agrees with detector)."""
    if not len(cells) or not cells.reliable.any():
        return {"measured": 0}
    c = cells[cells.reliable]
    return {"measured": len(c),
            "diameter_cv": float(100 * c.eq_diameter.std(ddof=0) / c.eq_diameter.mean()),
            "circularity": float(c.circularity.median()),
            "eccentricity": float(c.eccentricity.median()),
            "pallor": float(100 * c.pallor_ratio.median()),
            "classes": c.morphology.value_counts()}


def findings(result, limits):
    """List of (level, text). limits: upper bounds chosen on Chula validation images (scripts/20)."""
    out = [("uyarı", f"{w}. Aşağıdaki sonuçlar güvenilir değildir.") for w in result["quality"]["warnings"]]
    n = result["counts"]
    if n["RBC"] == 0:
        out.append(("uyarı", "Görüntüde eritrosit bulunamadı; kan yayması görüntüsü olduğundan emin olun."))
    unsure = int((result["wbc"].subtype == "uncertain").sum())
    if unsure:
        out.append(("bilgi", f"{unsure} lökositin alt tipi belirlenemedi (model olasılığı %60'ın altında)."))
    s = rbc_summary(result["rbc"])
    if n["RBC"] and s["measured"] < MIN_CELLS:
        out.append(("bilgi", f"Ölçülebilen eritrosit sayısı az ({s['measured']}); biçim sınıflandırması gösterilmedi (en az {MIN_CELLS} hücre gerekir)."))
    elif s["measured"]:
        if s["diameter_cv"] > limits["diameter_cv"]:
            out.append(("uyarı", f"Eritrosit boyutları düzensiz (anizositoz): çap değişkenliği %{num(s['diameter_cv'])}, "
                                 f"sınır %{num(limits['diameter_cv'])}."))
        ab = s["classes"].drop(["Normal", "Uncategorised"], errors="ignore")
        share = 100 * ab.sum() / s["measured"]
        if share > limits["abnormal_pct"]:
            top = ", ".join(f"{RBC_TR[k]} {v}" for k, v in ab.head(3).items())
            out.append(("uyarı", f"Anormal biçimli eritrosit oranı yüksek: %{share:.0f}, sınır "
                                 f"%{limits['abnormal_pct']:.0f}. En sık: {top}."))
    return out or [("normal", "Belirlenen sınırların dışında bir bulgu yok.")]


def _img(rgb, quality=88):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def _table(rows, head):
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{th}</tr>{tr}</table>"


CSS = """
.smear{font-family:system-ui,'Segoe UI',sans-serif;color:#1f2733;background:#fff;max-width:960px;margin:auto;padding:20px;line-height:1.5}
.smear h1{font-size:1.5rem;margin:0;color:#1f2733}.smear h2{font-size:1.1rem;margin:26px 0 8px;color:#1f2733}
.smear *{color:#1f2733 !important}
.smear .counts{display:flex;flex-wrap:wrap;gap:28px;margin:16px 0}.smear .counts b{display:block;font-size:1.9rem;line-height:1.1}
.smear table{border-collapse:collapse;width:100%;font-size:.93rem}.smear th,.smear td{text-align:left;padding:6px 10px;border-bottom:1px solid #dde2e8}
.smear img.main{width:100%;max-width:760px;border-radius:6px}.smear .crops{display:flex;flex-wrap:wrap;gap:14px}
.smear figure{margin:0;width:132px;font-size:.85rem}.smear figure img{width:132px;border-radius:6px}
.smear .f{padding:9px 13px;border-radius:6px;margin:6px 0;color:#1f2733}.smear .uyarı{background:#fdeaea}.smear .bilgi{background:#eef2f7}.smear .normal{background:#e8f5ec}
.smear .note{font-size:.87rem;color:#566273 !important}
"""


def html_body(rgb, result, limits):
    n, s = result["counts"], rbc_summary(result["rbc"])
    parts = ["<style>" + CSS + "</style><div class='smear'><h1>Dijital yayma raporu</h1>",
             f"<p class='note'>{DISCLAIMER}</p>"]
    parts += [f"<div class='f {lv}'>{html.escape(t)}</div>" for lv, t in findings(result, limits)]
    parts.append("<div class='counts'>" + "".join(
        f"<div><b>{n[k]}</b>{t}</div>" for k, t in (("RBC", "eritrosit"), ("WBC", "lökosit"), ("Platelets", "trombosit"))) + "</div>")
    parts.append(f"<img class='main' alt='İşaretlenmiş yayma görüntüsü' src='{_img(annotate(rgb, result))}'>"
                 "<p class='note'>Mor: lökosit. Turuncu: trombosit. Yeşil: eritrosit. Kırmızı: biçimi normal dışı sınıflanan eritrosit. "
                 "Gri: kenarda yalnızca ince bir dilimi görünen, sayılmayan eritrosit.</p>")
    if len(result["wbc"]):
        parts.append("<h2>Lökositler</h2><div class='crops'>")
        for crop, w in zip(result["wbc_crops"], result["wbc"].itertuples()):
            parts.append(f"<figure><img alt='' src='{_img(crop)}'><figcaption>{WBC_TR[w.subtype]}<br>olasılık %{100 * w.prob:.0f}</figcaption></figure>")
        parts.append("</div>")
        cnt = result["wbc"].subtype.value_counts()
        parts.append(_table([(WBC_TR[k], v, f"%{100 * v / len(result['wbc']):.0f}") for k, v in cnt.items()], ("Alt tip", "Sayı", "Oran")))
        if len(result["wbc"]) < 100:
            parts.append("<p class='note'>Alt tip modeli Raabin-WBC görüntüleriyle eğitildi; farklı mikroskop ve boyada hata oranı "
                         "belirgin biçimde yüksektir. Klinikte lökosit oranı en az 100 hücre sayılarak verilir; "
                         "tek görüntüdeki oran yalnızca bu alanı anlatır.</p>")
    if s["measured"]:
        parts.append("<h2>Eritrosit ölçümleri</h2>")
        parts.append(_table([("Ölçülen hücre (sınırı güvenilir)", f"{s['measured']} / {n['RBC']}"),
                             ("Çap değişkenliği (standart sapma / ortalama)", f"%{num(s['diameter_cv'])}"),
                             ("Dairesellik, ortanca (1 = tam daire)", f"{num(s['circularity'], 2)}"),
                             ("Eksantriklik, ortanca (0 = daire)", f"{num(s['eccentricity'], 2)}"),
                             ("Merkezî solukluk alanı, ortanca", f"%{s['pallor']:.0f}")], ("Ölçüm", "Değer")))
        if s["measured"] >= MIN_CELLS:
            parts.append("<h2>Eritrosit biçimleri</h2>")
            parts.append(_table([(RBC_TR[k], v, f"%{100 * v / s['measured']:.0f}") for k, v in s["classes"].items()], ("Biçim", "Sayı", "Oran")))
        parts.append("<p class='note'>Kenara değen ve sınırı güvenilir çıkarılamayan hücreler ölçümlere girmez. Kenardaki hücre, yeterince görünüyorsa sayılır. "
                     "Boyut, aynı görüntüdeki diğer hücrelere göre değerlendirilir.</p>")
    q, t = result["quality"], result["times"]
    parts.append(f"<p class='note'>Odak skoru {num(q['focus'])}, parlaklık {num(q['brightness'])}. Analiz süresi {num(t['total'])} sn (CPU).</p></div>")
    return "".join(parts)


def html_report(rgb, result, limits):
    return ("<!doctype html><html lang='tr'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>Dijital yayma raporu</title></head><body style='margin:0;background:#fff'>" + html_body(rgb, result, limits) + "</body></html>")
