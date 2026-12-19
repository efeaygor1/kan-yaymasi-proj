"""Fill the course's report template (Sablon-2, the same one as for report 1) with the results of H1-H5.

Results are read from outputs/tables and outputs/yolo_hafta3/tables, not typed by hand. Personal data comes from
the local, git-ignored report_info.json (see scripts/06_make_report.py).
Run scripts/37_report2_figures.py first.
Usage: python scripts/38_make_report2.py <template.docx>
"""
import copy
import json
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import docx
import pandas as pd
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, OUTPUTS, PROJECT_ROOT, RAW, TABLES  # noqa: E402

TEMPLATE = Path(sys.argv[1])
INFO = json.loads((PROJECT_ROOT / "report_info.json").read_text(encoding="utf-8"))
NAME = INFO["name"]
_ascii = NAME.translate(str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")).replace(" ", "")
OUT = PROJECT_ROOT / "reports" / f"{INFO['student_no']}_{_ascii}_AraRapor2.docx"
NAVY = RGBColor(0x1E, 0x3A, 0x8A)
PERIOD = "14.12.2026 – 20.12.2026"


def tr(x, d=1):
    """Turkish decimal comma; 75.25 -> 75,3 (half up, not Python's half-to-even)."""
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP)).replace(".", ",")


def pc(x, d=1):
    return "%" + tr(x, d)


def th(n):
    return f"{int(n):,}".replace(",", ".")


# ---------------------------------------------------------------- results
T = lambda name, **k: pd.read_csv(TABLES / f"{name}.csv", **k)  # noqa: E731
det = T("detector_compare_test").set_index("model")
det_chula = T("detector_compare_chula").set_index("model")
edge = T("count_edge_rule_test").set_index(["test_set", "kenar_kurali", "class"])["error_%"]
classic = T("rbc_count_classical_vs_yolo").set_index(["test_set", "method"])["error_%"]["TXL-PBC test"]
yolo_map = pd.read_csv(OUTPUTS / "yolo_hafta3" / "tables" / "det_map.csv").set_index(["model", "test_set"]).mAP50 * 100
w = pd.concat([T("wbc_scores"), T("wbc_ku_optofil")]).set_index(["model", "test_set", "norm"])
TA, TA2, TB, PBC, KU = ("Raabin TestA", "Raabin TestA (paylaşılan foto hariç)", "Raabin Test-B (başka kamera)",
                        "PBC (başka laboratuvar)", "KU-Optofil (Türkiye)")
proto = T("pipeline_wbc").assign(ok=lambda d: d.cls == d.pred)
proto_ku = T("wbc_ku_optofil_prototype").assign(ok=lambda d: d.cls == d.pred)
lad = T("rbc_ladder").set_index("adım")
found = lad["tek_basina_bulunan_%"]
bits = lad["kucuk_parca_goruntu_basina"]
FIXED = next(i for i in lad.index if i.startswith("Sabit eşik"))
NO_OPEN = "Tam yöntem, eksik adım: Açma"
chan = T("rbc_channels").set_index("kanal")["olcum_%"]
meas = T("measurement_check").set_index("axis_ratio")
pairs = T("measurement_check_pairs").set_index("overlap_%_of_diameter")["split_%"]
rbc = T("rbc_system_compare").set_index("yöntem")
rbc_cls = T("rbc_system_per_class", index_col=0)
h4 = T("rbc_h4_compare").set_index("yöntem")
ell = T("rbc_elliptocyte_check").set_index("cells")
journey = T("journey").set_index("name").value
pipe = T("pipeline_summary").set_index("source")
times = T("pipeline_images").groupby("part").t_total.max()
match = T("rbc_system_match").query("fold == 0")
qerr = T("quality_vs_count_error").set_index(["source", "warning"])
cam = T("wbc_gradcam_focus").set_index(["model", "set", "cls"])
bg = T("wbc_background_colour").set_index("cls").a_mean
crop = T("wbc_crop_scale").set_index(["set", "cls"])
ex = json.loads((TABLES / "report2_examples.json").read_text(encoding="utf-8"))

HYB = next(i for i in rbc.index if i.startswith("Hibrit"))
H4_HYB = next(i for i in h4.index if i.startswith("Hibrit"))
f1, acc = "macro_F1_%", "accuracy_%"
BEST = "densenet121_renkart"
even_cells = sum(len([s for s in p.read_text().split("\n") if len(s.split()) >= 3])
                 for p in (RAW / "chula" / "Label").glob("*.txt") if p.stem.isdigit() and int(p.stem) % 2 == 0)
pbc_mono = proto[(proto.source == "PBC") & (proto.cls == "monocyte")].ok
ku_ok = proto_ku.groupby("cls").ok.agg(["sum", "size"])
proto_acc = {s: 100 * g.ok.mean() for s, g in proto.groupby("source")}


# ---------------------------------------------------------------- docx helpers (same look as report 1)
def clear_cell(cell):
    first = cell.paragraphs[0]
    for p in cell.paragraphs[1:]:
        p._p.getparent().remove(p._p)
    for child in list(first._p):
        if child.tag != qn("w:pPr"):
            first._p.remove(child)


def write(cell, paragraphs, size=10):
    """paragraphs: list of str, or of [(text, bold), ...]."""
    clear_cell(cell)
    ppr = cell.paragraphs[0]._p.find(qn("w:pPr"))
    for i, par in enumerate(paragraphs):
        p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
        if i and ppr is not None:
            p._p.insert(0, copy.deepcopy(ppr))
        for text, bold in [(par, False)] if isinstance(par, str) else par:
            r = p.add_run(text)
            r.font.size, r.font.bold = Pt(size), bold


def add_rows(table, n):
    for _ in range(n):
        table._tbl.append(copy.deepcopy(table.rows[-1]._tr))


def set_status(cell, status):
    for r in (r for p in cell.paragraphs for r in p.runs):
        if status in r.text:
            r.text = r.text.replace("☐", "☒")
            r.font.bold = True


def small_table(cell, title, header, rows, widths, note, bold_row=None):
    p = cell.add_paragraph()
    r = p.add_run(title)
    r.font.bold, r.font.size = True, Pt(9.5)
    p.paragraph_format.keep_with_next, p.paragraph_format.space_before = True, Pt(8)
    t = cell.add_table(rows=1 + len(rows), cols=len(header))
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}")
        for k, v in (("val", "single"), ("sz", "4"), ("color", "9CA3AF")):
            e.set(qn(f"w:{k}"), v)
        b.append(e)
    t._tbl.tblPr.append(b)
    t.autofit = False
    for i, values in enumerate([header, *rows]):
        row = t.rows[i]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        if i == 0:
            row._tr.trPr.append(OxmlElement("w:tblHeader"))
        for j, v in enumerate(values):
            c = row.cells[j]
            c.width = Cm(widths[j])
            q = c.paragraphs[0]
            q.paragraph_format.keep_with_next = i < len(rows) and len(rows) < 10
            run = q.add_run(str(v))
            run.font.size = Pt(8.5)
            if i == 0:
                run.font.bold, run.font.color.rgb = True, NAVY
                s = OxmlElement("w:shd")
                for k, v2 in (("val", "clear"), ("color", "auto"), ("fill", "EEF2FF")):
                    s.set(qn(f"w:{k}"), v2)
                c._tc.get_or_add_tcPr().append(s)
            elif i - 1 == bold_row:
                run.font.bold = True
    for j, x in enumerate(widths):
        t.columns[j].width = Cm(x)
    text(cell, note, 9, p=cell.paragraphs[-1])


def text(cell, content, size=10, before=4, p=None):
    """content: str with **bold** parts."""
    p = p or cell.add_paragraph()
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(before), Pt(4)
    for i, part in enumerate(content.split("**")):
        r = p.add_run(part)
        r.font.size, r.font.bold = Pt(size), i % 2 == 1
    return p


def heading(cell, content):
    p = cell.add_paragraph()
    p.paragraph_format.keep_with_next, p.paragraph_format.space_before, p.paragraph_format.space_after = True, Pt(12), Pt(3)
    r = p.add_run(content)
    r.font.bold, r.font.size, r.font.color.rgb = True, Pt(11.5), NAVY


n_fig = 0


def figure(cell, name, problem, done, why, result, width=16.2):
    """Picture, the problem as title, then three short lines: what was done / why / result."""
    global n_fig
    n_fig += 1
    p = cell.add_paragraph()
    p.add_run().add_picture(str(FIGURES / name), width=Cm(width))
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before, p.paragraph_format.keep_with_next = Pt(8), True
    p = cell.add_paragraph()
    r = p.add_run(f"Şekil {n_fig}. {problem}")
    r.font.bold, r.font.size = True, Pt(9.5)
    p.paragraph_format.keep_with_next = True
    for label, body in (("Ne yapıldı: ", done), ("Neden: ", why), ("Sonuç: ", result)):
        p = cell.add_paragraph()
        r = p.add_run(label)
        r.font.bold, r.font.size, r.font.color.rgb = True, Pt(9), NAVY
        p.add_run(body).font.size = Pt(9)
        p.paragraph_format.keep_with_next = label != "Sonuç: "


def hyperlink(paragraph, url, size=9):
    rid = paragraph.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), rid)
    r, rpr, t = OxmlElement("w:r"), OxmlElement("w:rPr"), OxmlElement("w:t")
    for tag, val in (("w:color", "1D4ED8"), ("w:sz", str(size * 2)), ("w:u", "single")):
        e = OxmlElement(tag)
        e.set(qn("w:val"), val)
        rpr.append(e)
    t.text = url
    r.append(rpr); r.append(t); h.append(r)
    paragraph._p.append(h)


# ---------------------------------------------------------------- template
d = docx.Document(TEMPLATE)
d.tables[0]._tbl.getparent().remove(d.tables[0]._tbl)          # filling instructions, the template says to delete them
for p in list(d.paragraphs):
    if p.runs and all(r.font.italic and r.font.color is not None and r.font.color.type is not None
                      and str(r.font.color.rgb) == "6B7280" for r in p.runs):
        p._p.getparent().remove(p._p)
B = d.tables

for row, value in zip(B[0].rows, [
        "YZM209 – Sayısal Görüntü İşleme",
        "Periferik Kan Yayması Görüntülerinden Hibrit Görüntü İşleme ile Otomatik Hücre Sayımı ve Morfoloji Analizi",
        "2–6. hafta kapsamı (H1'in kalanı, H2, H3, H4, H5)", PERIOD, f"{INFO['student_no']} – {NAME} (bireysel proje)"]):
    write(row.cells[1], [value])

# ---------------------------------------------------------------- 1. work done
work = [
    ("YOLO11n tespit modelinin BCCD ve TXL-PBC ile ince ayarı; BCCD kökenli görüntüler eğitim ve test arasında karışmayacak biçimde bölme (önceki planın 1. ve 2. işi)", "H2"),
    ("Ön işlemeli (Reinhard + CLAHE) ve ön işlemesiz tespit eğitiminin karşılaştırılması (önceki planın 3. işi)", "H1 / H2"),
    ("Görüntü başına sayım hatasının ölçülmesi; kenarda kesilen hücreler için sayım kuralı (önceki planın 4. işi)", "H2"),
    ("Yerli veri setinin bulunup indirilmesi: doğru adı KU-Optofil PBC (önceki planın 5. işi)", "H3"),
    ("Trombosit ağırlıklı iki yeni tespit modeli ve prototip için model seçimi", "H2"),
    ("Lökosit alt tipi: EfficientNet-B0 ve DenseNet-121, renk artırımı, üç yabancı test setinde renk normalizasyonu deneyi", "H3"),
    ("Eritrosit bölütleme ve ölçümü; her klasik adımın katkısının ölçülmesi, ölçümlerin yapay hücrelerle doğrulanması", "H4"),
    ("Eritrosit biçimi: ölçümler + Random Forest, CNN ve hibrit yaklaşımın karşılaştırılması", "H4"),
    ("Modüllerin tek sistemde birleştirilmesi, web arayüzü, dijital yayma raporu ve süre ölçümü", "H5"),
]
add_rows(B[1], len(work) - 4)
for i, (job, goal) in enumerate(work, 1):
    c = B[1].rows[i].cells
    write(c[0], [str(i)]); write(c[1], [job]); write(c[2], [goal]); write(c[3], [NAME])
    set_status(c[4], "Tamamlandı")

best_ku, best_ku0 = w.loc[(BEST, KU, "reinhard")], w.loc[(BEST, KU, "none")]
write(B[2].rows[0].cells[0], [
    "Bu dönemde bir yayma görüntüsünden dijital yayma raporu üreten prototip tamamlandı. Sistem hücreleri YOLO ile buluyor ve sayıyor, "
    "lökositlerin alt tipini bir CNN ile belirliyor, eritrositleri ise klasik görüntü işlemeyle bölütleyip ölçüyor. "
    "Her klasik adımın sonuca etkisi ayrı ayrı ölçüldü.",
    f"Öneri formundaki sayısal hedefler test görüntülerinde tuttu. Tespitte mAP@0,5 {pc(det.loc['plt_n', 'mAP50_%'])}; sayım hatası eritrositte "
    f"{pc(det.loc['plt_n', 'RBC_error_%'])}, trombositte {pc(det.loc['plt_n', 'Platelets_error_%'])}, lökositte {pc(det.loc['plt_n', 'WBC_error_%'])}. "
    f"Lökosit alt tipinde eğitim setinin kendi testinde doğruluk {pc(w.loc[(BEST, TA, 'none'), acc])}. Yerli KU-Optofil setinde Reinhard renk normalizasyonu "
    f"makro F1'i {pc(best_ku0[f1])}'ten {pc(best_ku[f1])}'e çıkardı. Eritrosit biçiminde makro F1 {pc(rbc.loc[HYB, 'test_macro_F1'])}; bu hedef (≥ %80) sınırda tuttu. "
    f"Test görüntülerinde en uzun analiz süresi {tr(times['test'], 2)} sn (CPU).",
    "Sistem her laboratuvarda aynı başarıyı göstermiyor; zayıf kaldığı yerler Bölüm 2 ve 3'te ve Şekil 12'de yazılıdır.",
])

# ---------------------------------------------------------------- evidence
ev = B[3].rows[0].cells[0]
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True, capture_output=True).stdout.strip()
write(ev, [[("Kod deposu: ", True)]], 9)
hyperlink(ev.paragraphs[0], INFO["repo_url"])
r = ev.paragraphs[0].add_run(f" (commit {commit})"); r.font.size = Pt(9)
text(ev, "**Araçlar:** Python, OpenCV, scikit-image, PyTorch, Ultralytics, Gradio. Derin öğrenme modelleri Google Colab'ın ücretsiz GPU'sunda ve "
         "dizüstü bilgisayarda eğitildi; uygulamanın kendisi dizüstü bilgisayarda CPU ile çalışır.", 9)

heading(ev, "A. Yöntem: sistem nasıl çalışıyor?")
figure(ev, "r2_method.png", "Tek bir görüntüden sayım, lökosit türü ve eritrosit ölçümü nasıl elde ediliyor?",
       "Çalışan sistemin adımları sırasıyla gösterildi. Mavi kutular klasik görüntü işleme, turuncu kutular derin öğrenme adımlarıdır.",
       "Hiçbir yöntem tek başına yetmiyor: YOLO hücrenin yerini bulur ama biçimini ölçmez; klasik bölütleme ölçer ama her görüntüde hücreyi bulamaz.",
       "Bulma ve sınıflandırma çoğunlukla derin öğrenmeyle, ölçme ve gerekçelendirme klasik yöntemle yapılıyor.", 13.6)
text(ev, "**Nesne tespiti var mı?** Evet. Hücreleri bulup kutu içine almak ve saymak için YOLO kullanılıyor. YOLO üç sınıf bilir: eritrosit, lökosit, trombosit. "
         "Derste görülen Haar Cascade gibi klasik tespit yöntemleri, birbirine değen ve üç farklı türdeki hücrelerde zorlanacağı için onun modern karşılığı seçildi. "
         "Haar Cascade bu projede ayrıca denenmedi; klasik yöntemle karşılaştırma Otsu + watershed sayımıyla yapıldı (Şekil 4).")
# ---- B
heading(ev, "B. Bir görüntünün sistemdeki yolculuğu")
j = journey
figure(ev, "r2_journey.png", "Sistem bir görüntüde hangi adımda ne görüyor?",
       "Chula-RBC-12 test bölümünden bir görüntü bütün sistemden geçirildi; her panel gerçek bir ara çıktıdır.",
       "Her adım bir sonrakinin girdisini hazırlar: YOLO kutuları watershed'in başlangıç noktaları olur, watershed'in çizdiği sınır da ölçümleri mümkün kılar.",
       f"{j['RBC']} eritrosit, {j['WBC']} lökosit ve {j['Platelets']} trombosit sayıldı. {j['labelled_cells']} etiketli eritrositin {j['labelled_correct']}'inin biçimi doğru bulundu. "
       f"Lökosit {pc(100 * float(j['wbc_prob']), 0)} olasılıkla nötrofil sayıldı, ancak bu hücrenin tür etiketi olmadığı için doğrulanamaz. "
       f"Bu iyi bir örnektir; bütün test bölümünde biçim doğruluğu {pc(rbc.loc[HYB, 'test_accuracy'])}, makro F1 {pc(rbc.loc[HYB, 'test_macro_F1'])}.", 13.9)

# ---- C
heading(ev, "C. Neden bu yöntemler ve dersle ilişkisi ne?")
text(ev, "**Lökosit türünü neden ikinci bir model belirliyor?** Kutularla etiketlenmiş setlerde lökositin türü yazmıyor; tür etiketi yalnızca tek hücre fotoğrafı "
         "içeren setlerde var. YOLO'nun bulduğu lökosit kesilip ayrı bir sınıflandırma ağına (CNN, DenseNet-121) veriliyor. Önce bulup sonra bulunan bölgeyi incelemek, "
         "derste görülen MediaPipe'ın iki aşamalı mantığına benzer.")
text(ev, "**Eritrositte neden klasik yöntem?** YOLO'nun kutusu bir dikdörtgendir; hücrenin alanını, çevresini ve merkezî solukluğunu vermez. Bu ölçümler için hücrenin sınırı gerekir.")
text(ev, "**Hibrit ne demek?** Eritrositin biçimine iki kaynak birlikte karar veriyor: klasik ölçümlerle eğitilen Random Forest ve hücre görüntüsüne bakan CNN (ResNet-18). "
         "Uzman, ölçülen sayılara bakarak kararın gerekçesini görebiliyor.")
text(ev, "Modeller sıfırdan eğitilmedi. Genel görüntülerle önceden eğitilmiş ağlar (YOLO için COCO, CNN'ler için ImageNet) projenin verileriyle ince ayarlandı.")

hm = lambda t, n: w.loc[(BEST, t, n), f1]  # noqa: E731
small_table(ev, "Tablo 1. Ders konularının projedeki yeri: hangi sorunu çözdü, sonucu ne kadar değiştirdi?",
            ["Ders konusu", "Yöntem", "Çözdüğü sorun", "Ölçülen etki", "Sistemde"], [
    ["Renk uzayları", "Lab uzayında Reinhard", "Laboratuvarların boyası farklı", f"KU-Optofil makro F1: {pc(hm(KU, 'none'))} → {pc(hm(KU, 'reinhard'))}", "Evet, lökosit kesitinde"],
    ["Renk kanalları", "Yeşil kanal", "Eritrositi arka plandan ayırmak", f"Yeşil {pc(chan['Yeşil (G)'])}, Lab a {pc(chan['Lab a'])}, kırmızı {pc(chan['Kırmızı (R)'])}", "Evet"],
    ["Yoğunluk dönüşümü", "Doğrusal kontrast germe", "Aşırı parlak görüntüde hücre bulunamıyor", f"Şekil 3'teki görüntüde {ex['bright']['raw']} → {ex['bright']['stretched']} eritrosit", "Evet, yalnız aşırı parlakta"],
    ["Histogram", "CLAHE (Reinhard ile)", "Düşük kontrast", f"Tespit mAP@0,5: {pc(yolo_map['txl_ham', 'TXL-PBC test'])} → {pc(yolo_map['txl_onisl', 'TXL-PBC test'])}; katkı yok", "Hayır"],
    ["Histogram", "Histogram eşleme", "Boya farkı", f"Makro F1, PBC: {pc(hm(PBC, 'none'))} → {pc(hm(PBC, 'histmatch'))}; KU-Optofil: {pc(hm(KU, 'none'))} → {pc(hm(KU, 'histmatch'))}", "Hayır, Reinhard seçildi"],
    ["Uzamsal filtreleme", "Medyan filtre", "Gürültü noktaları hücre sanılıyor", f"Görüntü başına sahte parça: {tr(bits['Otsu eşikleme'])} → {tr(bits['+ Medyan filtre'])}", "Evet"],
    ["Kenar bulma", "Laplacian varyansı", "Bulanık görüntünün sonucuna güvenilmez", f"Sayım hatası (Raabin): uyarılı {int(qerr.loc[('Raabin-WBC', 'bulanık'), 'images'])} görüntüde {pc(qerr.loc[('Raabin-WBC', 'bulanık'), 'mean_error_pct'])}, uyarısız {int(qerr.loc[('Raabin-WBC', 'yok'), 'images'])} görüntüde {pc(qerr.loc[('Raabin-WBC', 'yok'), 'mean_error_pct'])}", "Evet"],
    ["Eşikleme", "Otsu", "Sabit eşik her görüntüye uymuyor", f"Bulunan ve ayrılan hücre: {pc(found[FIXED])} → {pc(found['Otsu eşikleme'])}", "Evet"],
    ["Morfoloji", "Delik doldurma", "Soluk merkez maskede delik kalıyor", f"{pc(found['+ Açma'])} → {pc(found['+ Delik doldurma'])}", "Evet"],
    ["Morfoloji", "Açma", "Küçük parçalar", f"Sahte parça {tr(bits['+ Medyan filtre'])} → {tr(bits['+ Açma'])}; hücre bulmaya zararı var (Şekil 8)", "Evet, gözden geçirilecek"],
    ["Dersin ötesi, ek yöntem", "Mesafe dönüşümü + watershed", "Birbirine değen hücreler tek hücre sanılıyor", f"{pc(found['+ Lökositi çıkarma (Lab)'])} → {pc(found['+ Mesafe dönüşümü + watershed'])}", "Watershed evet (Şekil 6)"],
    ["Dersin ötesi, ek yöntem", "YOLO ve CNN'ler", "Hücreyi bulmak, türünü tanımak", "Tablo 2, 4 ve 5", "Evet"],
], [2.6, 2.8, 3.4, 4.9, 2.5],
            "Hücre bulma oranları Chula-RBC-12'nin 308 çift numaralı görüntüsünde "
            f"({th(even_cells)} etiketli hücre) ölçüldü; seçimler tek numaralı görüntülerde yapıldı. Önceki ve sonraki değer, adım eklenmeden ve eklendikten sonraki orandır. "
            f"Dokuz renk kanalı karşılaştırıldı; yeşil, Lab a ve Lab L arasındaki fark 1 puandan az, HSV S ise {pc(chan['HSV S'])}'de kaldı.")

# ---- D
heading(ev, "D. Görüntü hazırlığı (H1, H5)")
figure(ev, "r2_bright.png", "Aşırı parlak görüntüde YOLO hücreleri göremiyor: ne yapılabilir?",
       "Kalite kontrolü görüntüyü aşırı parlak bulursa her renk kanalı doğrusal olarak gerilir ve YOLO bu kopyada çalışır. Ölçümler özgün görüntüde yapılır.",
       "Eritrositler arka plana çok yakın renkte; görüntü de eğitimdekilerden çok daha parlak.",
       f"Bu görüntüde bulunan eritrosit {ex['bright']['raw']}'dan {ex['bright']['stretched']}'ye çıktı. Doğrulama bölümündeki aşırı parlak görüntülerde, kontrast germeyle etiketli hücrelerin "
       f"{pc(det_chula.loc['plt_n', 'found_bright_images_%'])}'si bulunuyor.", 13.8)
text(ev, f"**Genel ön işleme tespiti iyileştirmedi.** Aynı YOLO modeli ham görüntülerle ve Reinhard + CLAHE uygulanmış görüntülerle ayrı ayrı eğitildi. TXL-PBC testinde mAP@0,5 hamda "
         f"{pc(yolo_map['txl_ham', 'TXL-PBC test'])}, ön işlemelide {pc(yolo_map['txl_onisl', 'TXL-PBC test'])} çıktı. Bu yüzden çalışan sistemde CLAHE yok; Reinhard yalnızca "
         "lökosit kesitine, medyan filtre yalnızca eritrosit ölçümüne uygulanıyor.")

# ---- D
heading(ev, "E. Hücre tespiti ve sayımı (H2)")
figure(ev, "r2_otsu_yolo.png", "Eritrositler neden yalnızca eşiklemeyle sayılmıyor?",
       "Aynı görüntüde eritrositler önce Otsu + watershed ile, sonra YOLO ile sayıldı.",
       "Otsu histogramı tek eşikle ikiye böler. Görüntüde çok koyu bir lökosit varsa eşik onu ayırır, soluk eritrositler arka planda kalır.",
       f"Bu görüntüde klasik yöntem {ex['otsu']['true']} eritrositten {ex['otsu']['classical']}'ini, YOLO {ex['otsu']['yolo']}'ünü saydı. 128 test görüntüsünde ortalama hata Otsu ile "
       f"{pc(classic['klasik: Otsu + watershed'])}, üç sınıflı Otsu ile {pc(classic['klasik: çok düzeyli Otsu + watershed'])}, ilk YOLO modeliyle {pc(classic['YOLO tespiti'])}. "
       "Çalışan sistemde bu nedenle lökosit kutusu Otsu hesabının dışında tutuluyor.", 15.0)
figure(ev, "r2_edge.png", "Görüntünün kenarında kesilen hücreler sayıyı şişiriyor: hangisi sayılmalı?",
       "Kenara değen eritrosit, görünen kısa kenarı o görüntüdeki tipik hücre boyunun 0,45 katından küçükse sayılmıyor. Oran doğrulama görüntülerinde seçildi.",
       "Fazladan sayılanların çoğu YOLO'nun hatası değildi; kenarda ince bir dilimi görünen gerçek hücrelerdi ve etiketlerde yer almıyordu.",
       f"Bu görüntüde sayı {ex['edge']['all']}'den {ex['edge']['counted']}'e indi (etikette {ex['edge']['true']}). Test bölümünün tamamında eritrosit sayım hatası "
       f"{pc(edge['TXL-PBC test', 'yok', 'RBC'])}'dan {pc(edge['TXL-PBC test', 'var', 'RBC'])}'e indi (ilk modelle).", 15.0)


def det_row(label, m):
    a = det.loc[m]
    return [label, pc(a["mAP50_%"]), pc(a["RBC_error_%"]), pc(a["Platelets_error_%"]), pc(a["WBC_error_%"]),
            f"{int(a.platelet_false_alarm_images)} / {int(a.platelet_free_images)}", pc(det_chula.loc[m, "found_%"])]


small_table(ev, "Tablo 2. Tespit modelleri (TXL-PBC test bölümü, 128 görüntü)",
            ["Model", "mAP@0,5", "Eritrosit sayım hatası", "Trombosit sayım hatası", "Lökosit sayım hatası", "Yanlış trombosit alarmı", "Chula'da bulunan hücre"], [
    ["İlk YOLO11n, sayım kuralları yokken", pc(yolo_map["txl_ham", "TXL-PBC test"]), *[pc(edge["TXL-PBC test", "yok", c]) for c in ("RBC", "Platelets", "WBC")], "–", "–"],
    det_row("İlk YOLO11n, kurallarla", "txl_ham"), det_row("Yeni YOLO11n (seçilen)", "plt_n"), det_row("Yeni YOLO11s (büyük)", "plt_s")],
            [4.0, 1.8, 2.1, 2.2, 2.0, 2.1, 2.0],
            "Sayım hatası: |bulunan − gerçek| / gerçek, görüntü başına ortalama. İlk modelin kurallarla hatası Şekil 5'te " + pc(edge["TXL-PBC test", "var", "RBC"]) + ", burada "
            + pc(det.loc["txl_ham", "RBC_error_%"]) + "; ilki prototipin önceki, ikincisi güncel sürümünde ölçüldü. Yeni modellerin eğitiminde trombositli görüntüler üç kez gösterildi. "
            f"Yanlış alarm: trombosit bulunmayan görüntülerden kaçında trombosit sayıldığı. Büyük model trombosit sayımında daha iyiydi; ancak hiç görmediği Chula görüntülerinde hücrelerin {pc(100 - det_chula.loc['plt_s', 'found_%'], 0)}'ini kaçırdığı için seçilmedi.", bold_row=2)
text(ev, f"**Çekinceler.** Test bölümünde yalnızca 44 trombosit var; {pc(det.loc['plt_n', 'Platelets_error_%'])} değeri küçük bir örnekten geliyor ve seçilen model trombositsiz "
         f"{int(det.loc['plt_n', 'platelet_free_images'])} görüntünün {int(det.loc['plt_n', 'platelet_false_alarm_images'])}'ünde yanlış alarm veriyor. BCCD'nin özgün etiketleriyle eritrosit sayım hatası "
         f"{pc(edge['BCCD test (özgün etiket)', 'var', 'RBC'])} (ilk model, kenar kuralıyla). Bu etiketlerde işaretlenmemiş eritrositler var; hedef, düzeltilmiş TXL-PBC etiketleriyle değerlendirildi.")

# ---- E
heading(ev, "F. Eritrosit ölçümü ve biçimi (H4)")
figure(ev, "r2_touching.png", "Birbirine değen eritrositler tek hücre sayılıyor: nasıl ayrılır?",
       "Yeşil kanaldan maske çıkarıldı, delikler dolduruldu, her pikselin arka plana uzaklığı hesaplandı ve bölgeler uzaklığın tepe noktalarından büyütüldü (watershed).",
       "Maskede değen iki hücre tek parçadır, ama her hücrenin merkezi arka plana en uzak noktadır. Bu tepeler hücreleri ayırmaya yarar.",
       f"Bu kesitte {ex['touching']['blobs']} parça {ex['touching']['cells']} hücreye ayrıldı. Çalışan sistemde başlangıç noktaları mesafe dönüşümünün tepelerinden değil, YOLO kutularından alınıyor; "
       "böylece soluk merkezli hücreler birkaç parçaya bölünmüyor.", 15.6)
figure(ev, "r2_ladder.png", "Hangi klasik adım gerçekten işe yarıyor?",
       "Chula-RBC-12'nin 308 görüntüsünde önce tek bir sabit eşik kullanıldı, sonra adımlar birer birer eklendi (mavi). Turuncu çubukta tam yöntemden yalnızca açma çıkarıldı.",
       "Bir adımın yönteme girmesi için sonucu iyileştirdiği ölçülmelidir.",
       f"En büyük katkılar Otsu ({pc(found[FIXED])} → {pc(found['Otsu eşikleme'])}), delik doldurma (→ {pc(found['+ Delik doldurma'])}) ve watershed'den "
       f"(→ {pc(found['+ Mesafe dönüşümü + watershed'])}) geldi. Medyan filtre oranı yükseltmedi ama sahte parçaları azalttı.", 14.6)
figure(ev, "r2_opening.png", "Açma adımı neden zarar veriyor?",
       "Merkezi çok soluk hücrelerde maskenin her adımı, açma varken ve yokken karşılaştırıldı.",
       "Açma, küçük parçaları silmek için konmuştu. Ancak bu hücrelerin maskesi ince bir halkadır; açma halkayı koparınca ortadaki delik kapalı olmaktan çıkar ve doldurulamaz.",
       f"Açma çıkarılınca oran {pc(found['+ Mesafe dönüşümü + watershed'])}'den {pc(found[NO_OPEN])}'e çıkıyor. Biçim sınıflandırıcıları bu adımla üretilen hücrelerle eğitildiği için adım "
       "şimdilik yerinde duruyor; çıkarılması modellerin yeniden eğitilmesini gerektirir.")

m = meas
small_table(ev, "Tablo 3. Ölçümler doğru mu? Gerçek değeri bilinen yapay hücrelerle sınama (her satırda 140 hücre)",
            ["Hücre biçimi (kısa / uzun eksen)", "Alan hatası", "Dairesellik: gerçek → ölçülen", "Eksantriklik: gerçek → ölçülen", "Yanlışlıkla ikiye bölünen"],
            [[f"{tr(a)} ({label})", pc(m.loc[a, "area_abs_err_%"]), f"{tr(m.loc[a, 'circularity_true'], 2)} → {tr(m.loc[a, 'circularity_measured'], 2)}",
              f"{tr(m.loc[a, 'eccentricity_true'], 2)} → {tr(m.loc[a, 'eccentricity_measured'], 2)}", pc(m.loc[a, "cut_in_two_%"])]
             for a, label in ((1.0, "daire"), (0.8, "hafif oval"), (0.6, "oval"), (0.4, "çok yassı"))], [4.0, 2.2, 3.6, 3.6, 2.8],
            "Eksen oranı 0,6 ve üstündeyken alan hatası %1'in altında. Dairesellik yaklaşık 0,05 düşük ölçülüyor, çünkü piksellerden oluşan sınır gerçek çevreden uzundur; hata bütün hücrelerde benzer olduğu için "
            f"karşılaştırmayı bozmuyor. Yöntem iki tür hata yapabilir. "
            f"Birincisi, çok yassı bir hücreyi iki hücre sanıp ortadan bölmektir; bu, en yassı hücrelerin {pc(m.loc[0.4, 'cut_in_two_%'], 0)}'sinde görüldü. "
            f"İkincisi, üst üste binen iki hücreyi tek hücre sanmaktır. "
            f"Bindirme çapın yarısını geçmediğinde bütün çiftler doğru ayrıldı; çapın %60'ına çıktığında çiftlerin yalnızca {pc(pairs[60])}'si ayrılabildi. "
            f"Bu değerler mesafe dönüşümünü kullanan sürüme aittir; çalışan sistem başlangıç noktalarını YOLO kutularından alır.")

small_table(ev, "Tablo 4. Eritrosit biçimi: klasik ölçüm, derin öğrenme, ikisi birlikte (Chula-RBC-12 test bölümü)",
            ["Yaklaşım", "Makro F1, birleşik sistem", "Doğruluk, birleşik sistem", "Makro F1, ayrı modül testi"], [
    ["Klasik ölçümler + Random Forest", pc(rbc.loc["RF", "test_macro_F1"]), pc(rbc.loc["RF", "test_accuracy"]), pc(h4.loc["Klasik ölçümler + RF", "test_macro_F1"])],
    ["CNN (ResNet-18)", pc(rbc.loc["CNN", "test_macro_F1"]), pc(rbc.loc["CNN", "test_accuracy"]), pc(h4.loc["CNN (ResNet-18)", "test_macro_F1"])],
    ["Hibrit", pc(rbc.loc[HYB, "test_macro_F1"]), pc(rbc.loc[HYB, "test_accuracy"]), pc(h4.loc[H4_HYB, "test_macro_F1"])]],
            [5.4, 3.6, 3.6, 3.6],
            f"Birleşik sistemde hücreleri YOLO buluyor ({pc(100 * match.found.sum() / match.points.sum())}'ü bulundu); sonuç, bulunan ve etiketi olan {th(rbc_cls.n.sum())} hücre üzerindendir. "
            "Makro F1 13 etiketin ortalamasıdır: 12 biçim ve “sınıflanamayan”.", bold_row=2)
rc = rbc_cls[HYB]
text(ev, f"**Sonuç nasıl okunmalı?** Geçerli sonuç, çalışan sistemin {pc(rbc.loc[HYB, 'test_macro_F1'])} değeridir. "
         f"Ayrı modül testindeki {pc(h4.loc[H4_HYB, 'test_macro_F1'])} kısmen yanıltıcıdır: bütün eliptositler aşırı parlak görüntülerdeydi ve ilk CNN biçim yerine arka plana bakabiliyordu. "
         f"Yeni CNN yalnızca hücreyi görüyor. "
         f"Eliptositler koyulaştırıldığında da tanındı ({pc(ell.loc['Elliptocyte', 'called_elliptocyte_%'])} → {pc(ell.loc['Elliptocyte', 'after_stain_swap_%'])}), soluklaştırılan diğer hücrelerin yalnızca {pc(ell.loc['other classes', 'after_stain_swap_%'])}'sı eliptosit sanıldı; yani karar solukluğa dayanmıyor. "
         f"Hibrit, CNN'den yalnızca {tr(rbc.loc[HYB, 'test_macro_F1'] - rbc.loc['CNN', 'test_macro_F1'])} puan iyi; tek eğitimde bu fark şans eseri olabilir. "
         f"Klasik ölçümlerin asıl yararı, kararın gerekçesini göstermeleridir.")
text(ev, f"**Çekinceler.** Hedef sınırda tuttu; tek eğitim ve tek test bölümü var. Test bölümü iki kez ölçüldü: bırakılan tespit modeliyle %79,5, seçilenle {pc(rbc.loc[HYB, 'test_macro_F1'])}. "
         f"En zayıf sınıflar mikrosit (F1 {pc(rc['Microcyte'])}) ve şistosit ({pc(rc['Schistocyte'])}). Biçim sınıfları yalnızca Chula görüntülerinde geçerlidir: çoğu sağlıklı olan PBC ve Raabin hücrelerinin "
         f"{pc(pipe.loc['PBC', 'cells_called_abnormal_pct'], 0)}'u ve {pc(pipe.loc['Raabin-WBC', 'cells_called_abnormal_pct'], 0)}'i anormal sınıflandı. Rapor, 20'den az ölçülebilir hücre varsa biçim sınıfı göstermiyor.")

# ---- F
heading(ev, "G. Lökosit alt tipi ve başka laboratuvarda sınama (H3)")
text(ev, "Modeller yalnızca Raabin setiyle eğitildi, sonra hiç eğitilmedikleri üç yabancı sette sınandı.")
names = {"efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet-121", "efficientnet_b0_renkart": "EfficientNet-B0, renk artırımı",
         "densenet121_renkart": "DenseNet-121, renk artırımı (seçilen)", "efficientnet_b0_renkolcek": "EfficientNet-B0, renk + ölçek artırımı"}
cell_of = lambda mod, t, n: f"{tr(w.loc[(mod, t, n), acc])} / {tr(w.loc[(mod, t, n), f1])}"  # noqa: E731
small_table(ev, "Tablo 5. Lökosit alt tipi: doğruluk / makro F1 (%)",
            ["Model", "Raabin (kendi testi)", "Raabin, başka kamera, ham", "… Reinhard", "PBC (İspanya), ham", "… Reinhard", "KU-Optofil (Türkiye), ham", "… Reinhard"],
            [[label, cell_of(mod, TA, "none"), *[cell_of(mod, t, n) for t in (TB, PBC, KU) for n in ("none", "reinhard")]] for mod, label in names.items()],
            [3.2, 1.8, 2.0, 1.8, 1.9, 1.8, 1.9, 1.8],
            f"Test görüntüleri: Raabin {th(w.loc[(BEST, TA, 'none'), 'images'])}, başka kamera {th(w.loc[(BEST, TB, 'none'), 'images'])} (yalnızca nötrofil ve lenfosit), "
            f"PBC {th(w.loc[(BEST, PBC, 'none'), 'images'])}, KU-Optofil {th(w.loc[(BEST, KU, 'none'), 'images'])} (hasta bazlı test bölümü). "
            "Renk artırımı: eğitimde her kesite rastgele bir boya rengi verilmesi. Histogram eşleme sonuçları depodadır (wbc_scores.csv, wbc_ku_optofil.csv).", bold_row=3)
figure(ev, "r2_colour.png", "Model başka bir hastanenin hücresini neden tanıyamıyor, nasıl düzeltiliyor?",
       "Aynı monosit modele iki kez verildi: önce özgün renkleriyle (2), sonra renkleri eğitim setine benzetilerek (3). Bu işlemin adı Reinhard renk normalizasyonudur. Hücrenin biçimi değişmedi, yalnızca renkleri değişti. Alttaki grafik, seçilen modelde aynı işlemin bütün test görüntülerindeki etkisini gösteriyor.",
       "Her laboratuvarın boyası ve kamerası farklı. Model pembe-mor çekirdekler ve pembe zemin gördü; bu hastanede çekirdek lacivert, zemin sarımsı.",
       f"Model hücreyi önce {ex['colour_monocyte']['raw']} sandı, renkler düzeltilince doğru tanıdı. Makro F1 üç yabancı sette de arttı; yerli KU-Optofil'de {pc(best_ku0[f1])}'ten {pc(best_ku[f1])}'e çıktı. Ancak her hata düzelmiyor: eozinofillerin çoğu hâlâ nötrofil sanılıyor (Şekil 12).", 14.6)
up = {t: sum(w.loc[(mod, t, "reinhard"), f1] > w.loc[(mod, t, "none"), f1] for mod in names) for t in (TB, PBC, KU)}
assert up[TB] == 5 and up[KU] == 5
text(ev, f"**Ne öğrenildi?** (1) Kendi setinde iki mimari birbirine çok yakın: EfficientNet-B0 {pc(w.loc[('efficientnet_b0', TA, 'none'), acc])}, DenseNet-121 {pc(w.loc[('densenet121', TA, 'none'), acc])}. "
         f"Eğitimle aynı fotoğraftan gelen kesitler çıkarıldığında da ({th(w.loc[(BEST, TA2, 'none'), 'images'])} görüntü) ikisi %97'nin üzerinde. "
         f"(2) Fark başka laboratuvarda çıkıyor: KU-Optofil'de ham makro F1, EfficientNet-B0'da {pc(w.loc[('efficientnet_b0', KU, 'none'), f1])}, DenseNet-121'de {pc(w.loc[('densenet121', KU, 'none'), f1])}. "
         f"(3) Reinhard makro F1'i başka kamerada ve KU-Optofil'de beş modelin beşinde, PBC'de beş modelin {up[PBC]}'ünde artırdı; yani her modelde kazandırmıyor. "
         f"(4) KU-Optofil'de hücrelerin çoğu nötrofil olduğu için doğruluk tek başına yanıltıcıdır; seçilen modelde doğruluk {pc(best_ku[acc])} iken makro F1 {pc(best_ku[f1])}.")
g = lambda mod, s: cam.loc[(mod, s, "basophil")]  # noqa: E731
figure(ev, "r2_gradcam.png", "Model hücreye mi bakıyor, arka plana mı?",
       "Grad-CAM ile kararı en çok etkileyen bölge kırmızıyla gösterildi.",
       f"Raabin'de bazofil fotoğraflarının arka planı diğer türlerden daha az pembe (Lab a ortalaması {tr(bg['basophil'])}; diğerlerinde {tr(bg.drop('basophil').min())}–{tr(bg.drop('basophil').max())}). Model bu kolay ipucunu öğrenebilir.",
       f"İlk EfficientNet-B0, incelenen 60 bazofilin {pc(g('efficientnet_b0', 'Raabin')['off_cell_%'])}'ünde hücrenin dışına baktı ve PBC'deki bazofillerin {pc(g('efficientnet_b0', 'PBC')['correct_%'], 0)}'ını tanıdı. "
       f"Seçilen modelde bu oranlar {pc(g(BEST, 'Raabin')['off_cell_%'], 0)} ve {pc(g(BEST, 'PBC')['correct_%'], 0)}.", 10.8)
small_table(ev, "Tablo 6. Lökosit alt tipi, prototipin tamamı (lökositi bulma dahil)",
            ["Test seti", "Görüntü", "Doğruluk", "En zayıf türler"], [
    ["Raabin (eğitim setinin testi)", len(proto[proto.source == "Raabin TestA"]), pc(proto_acc["Raabin TestA"]), "–"],
    ["PBC", len(proto[proto.source == "PBC"]), pc(proto_acc["PBC"]), f"Monosit {int(pbc_mono.sum())}/{len(pbc_mono)} doğru"],
    ["KU-Optofil (tür başına en çok 60)", len(proto_ku), pc(100 * proto_ku.ok.mean()),
     f"Lenfosit {ku_ok.loc['lymphocyte', 'sum']}/{ku_ok.loc['lymphocyte', 'size']}, eozinofil {ku_ok.loc['eosinophil', 'sum']}/{ku_ok.loc['eosinophil', 'size']} doğru"]],
            [5.2, 1.8, 2.0, 7.2],
            "**Seçim nasıl yapıldı?** Eğitilen beş modelden hangisinin kullanılacağına, PBC ve Raabin başka kamera setlerindeki sonuçlara bakılarak karar verildi. "
            "Model bu setlerde iyi olduğu için seçildiğinden, oradaki başarısı gerçekte olduğundan yüksek görünebilir. "
            "KU-Optofil ise ne eğitimde ne de model seçiminde kullanıldı; model bu görüntülerle ilk kez testte karşılaştı. "
            "Bu yüzden sistemin daha önce görmediği bir hastanede ne kadar başarılı olacağını en doğru gösteren sonuç KU-Optofil sonucudur.")

# ---- G
heading(ev, "H. Prototip ve dijital yayma raporu (H5)")
figure(ev, "r2_report.png", "Uzman sonuçları nerede görüyor?",
       "Web arayüzüne (app.py) görüntü yükleniyor; sistem sayımları, işaretli görüntüyü, lökosit türlerini ve eritrosit ölçümlerini tek sayfada veriyor. Şekilde raporun üst bölümü var.",
       "Her uyarı, onu doğuran sayı ve sınırla birlikte yazılır; uzman gerekçeyi kendisi kontrol edebilir.",
       f"“Çoğu hücre anormal biçimli” uyarısı Chula test bölümünde anormal görüntülerin ({ex['alert']['abnormal_images']}) {pc(ex['alert']['sensitivity'], 0)}'inde çıktı, diğerlerinin "
       f"({ex['alert']['other_images']}) {pc(ex['alert']['specificity'], 0)}'inde çıkmadı. En uzun süre test görüntülerinde {tr(times['test'], 2)} sn, doğrulama görüntüleri de katılınca {tr(times.max(), 2)} sn (CPU, hedef < 5 sn).", 10.0)
figure(ev, "r2_failures.png", "Sistem nerede yanılıyor?",
       "Prototipin yanlış yaptığı beş örnek seçildi.",
       "Raporu kullanacak kişinin sistemin sınırını bilmesi gerekir.",
       f"BCCD'deki parçalı çekirdekli hücre nötrofile benziyor, sistem lenfosit (%{ex['failure_bccd']['prob']}) diyor. Chula test bölümünde, görüntü kenarına değmeyen 6 lokosit tespitinin 4'ü gözle bakıldığında "
       "eritrosit; ikisi burada. Monosit ve eozinofil, başka laboratuvar boyalarında en çok karışan türler arasında.".replace("lokosit", "lökosit"))

# ---------------------------------------------------------------- 2. progress so far
goals = [
    ("H1", "Veri hazırlama ve ön işleme hattı", "100",
     f"Ölçüt karşılandı. Ön işlemenin etkisi iki yerde ölçüldü: tespitte katkısı yok ({pc(yolo_map['txl_ham', 'TXL-PBC test'])} → {pc(yolo_map['txl_onisl', 'TXL-PBC test'])}), yabancı lökosit görüntülerinde var."),
    ("H2", "Hücre tespiti ve sayımı", "100",
     f"mAP@0,5 {pc(det.loc['plt_n', 'mAP50_%'])} (hedef ≥ %85). Sayım hatası {pc(det.loc['plt_n', 'RBC_error_%'])}, {pc(det.loc['plt_n', 'Platelets_error_%'])} ve {pc(det.loc['plt_n', 'WBC_error_%'])} (hedef ≤ %10)."),
    ("H3", "Lökosit alt tipi ve veri setleri arası test", "90",
     f"Kendi setinde {pc(w.loc[(BEST, TA, 'none'), acc])} (hedef ≥ %95). Düşüş ölçüldü; KU-Optofil'de normalizasyonla azaldı. Monosit ve eozinofil zayıf."),
    ("H4", "Eritrosit morfoloji analizi", "90",
     f"Değen hücreler ayrıldı. Makro F1 {pc(rbc.loc[HYB, 'test_macro_F1'])} (hedef ≥ %80), sınırda. Yalnızca Chula'da geçerli."),
    ("H5", "Birleştirme, kalite kontrolü, rapor", "90",
     f"Prototip çalışıyor; en uzun {tr(times['test'], 2)} sn (hedef < 5 sn)."),
]
add_rows(B[4], 1)
for i, (h, desc, pct, expl) in enumerate(goals, 1):
    c = B[4].rows[i].cells
    write(c[0], [h]); write(c[1], [desc]); write(c[2], [f"%{pct}"]); write(c[3], [expl])
write(B[5].rows[0].cells[1], ["%90 (tahmini)"])
write(B[6].rows[0].cells[0], [
    [("Durum: ", True), ("planın önünde. Formda 2–7. haftalara dağıtılan modüllerin tamamı çalışır durumda.", False)],
    [("Öneri formundan sapmalar:", True)],
    "(1) Yerli veri setinin doğru adı KU-Optofil PBC'dir (Koç Üniversitesi Hastanesi, CC BY 4.0, doi.org/10.5281/zenodo.17333317). Önceki raporda yanlışlıkla “İTÜ” diye anılmıştı; formdaki [5] numaralı kaynakla aynı settir.",
    "(2) Formda yazan çekirdek/sitoplazma oranı ölçülmedi; lökosit türüne yalnızca CNN karar veriyor.",
    "(3) CLAHE, HSV, Canny ve kapama çalışan sistemde yok. CLAHE tespite katkı vermedi, HSV kanalları yeşil kanalın gerisinde kaldı, hücre sınırı Canny yerine bölütleme maskesinden alınıyor, "
    "soluk merkezler için kapama yerine delik doldurma kullanılıyor.",
    "(4) Sayım hedefi düzeltilmiş TXL-PBC etiketleriyle değerlendirildi; BCCD'nin özgün etiketleriyle eritrosit sayımında tutmuyor "
    f"({pc(edge['BCCD test (özgün etiket)', 'var', 'RBC'])}).",
    "(5) Eritrosit biçim sınıflandırması yalnızca Chula görüntülerinde geçerli; farklı mikroskopla çekilen görüntülere genellenemedi.",
])

# ---------------------------------------------------------------- 3. the template's "next week" section is left out on purpose
old = next(p for p in d.paragraphs if p.text.startswith("3. Gelecek"))
old._p.getparent().remove(old._p)
B[7]._tbl.getparent().remove(B[7]._tbl)
for p in d.paragraphs:
    for r in p.runs:
        r.text = r.text.replace("4. Karşılaşılan", "3. Karşılaşılan").replace(" · Gelecek Hafta Planı", "")

# ---------------------------------------------------------------- 4. problems
write(B[8].rows[0].cells[0], [
    [("Önceki rapordaki sorunlar: ", True), ("Yerli veri setinin adresi bulundu ve set test edildi. TXL-PBC'de BCCD'den gelen görüntüler, BCCD bölmesindeki yerlerine taşınarak eğitim ve test arasındaki sızıntı önlendi. "
                                             "Kalite kontrolünün TXL-PBC'deki %12'lik yanlış alarmının nedeni ise hâlâ incelenmedi.", False)],
    [("Başka laboratuvara genelleme: ", True), ("En büyük açık sorun budur. Renk artırımı ve Reinhard kaybın bir kısmını geri kazandırdı; PBC'de monosit, KU-Optofil'de eozinofil hâlâ karışıyor.", False)],
    [("Küçük örnekler: ", True), (f"44 trombosit, {len(proto[proto.source == 'PBC'])} PBC görüntüsü ve tek eğitimle elde edilen değerler birkaç puan oynayabilir.", False)],
    [("Sistemin sınırı: ", True), ("Sistem tanı koymaz, laboratuvar uzmanına ön değerlendirme sunar. Görüntülerde ölçek çubuğu kullanılmadığı için hücre boyutu yalnızca aynı görüntüdeki diğer hücrelere göre değerlendirilir.", False)],
    [("Destek ihtiyacı: ", True), ("Yok.", False)],
])

# layout: section 2 starts on a new page, no row of the goal table is cut by a page break
next(p for p in d.paragraphs if p.text.startswith("2. ")).paragraph_format.page_break_before = True
shift = int(B[4].cell(0, 1).width * 0.38)      # wider "Açıklama" column
for j, x in ((1, B[4].cell(0, 1).width - shift), (3, B[4].cell(0, 3).width + shift)):
    B[4].columns[j].width = x
    for row in B[4].rows:
        row.cells[j].width = x
for row in B[4].rows:
    row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))

OUT.parent.mkdir(exist_ok=True)
d.save(OUT)
print("saved", OUT)
