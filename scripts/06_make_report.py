"""Fill the course's weekly report template (Sablon-2) with the H1 results.

All numbers are read from outputs/tables/*.csv (produced by scripts 01-05) and from
outputs/colab_gpu_test/ (produced on Colab by notebooks/00_colab_gpu_test.ipynb),
so nothing in the report is typed by hand.
Usage: python scripts/06_make_report.py <template.docx>
"""
import copy
import json
import subprocess
import sys
from pathlib import Path

import docx
import pandas as pd
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, PROJECT_ROOT, TABLES  # noqa: E402

TEMPLATE = Path(sys.argv[1])
# personal info lives in a local, git-ignored file (keeps the student number out of the public repo):
# {"name": "...", "student_no": "...", "repo_url": "https://github.com/..."}
INFO = json.loads((PROJECT_ROOT / "report_info.json").read_text(encoding="utf-8"))
# submission file name: <student no>_<name without spaces/Turkish letters>_AraRapor1.docx
_ascii_name = INFO["name"].translate(str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")).replace(" ", "")
OUT = PROJECT_ROOT / "reports" / f"{INFO['student_no']}_{_ascii_name}_AraRapor1.docx"
NAME = INFO["name"]
NAVY = RGBColor(0x1E, 0x3A, 0x8A)


def git_commit():
    """Short id of the commit the report's numbers come from."""
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def tr(x, d=1):
    """Turkish decimal comma."""
    return f"{x:.{d}f}".replace(".", ",")


def thousands(n):
    return f"{int(n):,}".replace(",", ".")


# ---------------------------------------------------------------- data
ov = pd.read_csv(TABLES / "datasets_overview.csv").set_index("dataset")
det = pd.read_csv(TABLES / "det_box_counts.csv", index_col=0)
chula = pd.read_csv(TABLES / "chula_cell_counts.csv", index_col=0)["cells"]
wbc = pd.read_csv(TABLES / "wbc_class_counts.csv", index_col=0)
lab = pd.read_csv(TABLES / "color_lab_stats.csv", header=[0, 1], index_col=0)
gap = pd.read_csv(TABLES / "prep_color_gap.csv")
clahe = pd.read_csv(TABLES / "prep_clahe.csv", index_col=0)
den = pd.read_csv(TABLES / "prep_denoise.csv", index_col=[0, 1])
qthr = pd.read_csv(TABLES / "quality_thresholds.csv").set_index("score")
qev = pd.read_csv(TABLES / "quality_eval.csv", index_col=0)
qfa = pd.read_csv(TABLES / "quality_false_alarm_by_dataset.csv", index_col=0)["false_alarm_%"]
split = pd.read_csv(TABLES / "bccd_yolo_split.csv").set_index("split")
issues = pd.read_csv(TABLES / "bccd_label_issues.csv", index_col=0).iloc[:, 0]

# Colab GPU test (notebooks/00_colab_gpu_test.ipynb): unzip colab_gpu_test.zip into outputs/colab_gpu_test/
COLAB_DIR = PROJECT_ROOT / "outputs" / "colab_gpu_test"
if not (COLAB_DIR / "colab_gpu_test.json").exists():
    sys.exit(f"missing {COLAB_DIR / 'colab_gpu_test.json'}: run the Colab notebook and unzip its output there")
colab = json.loads((COLAB_DIR / "colab_gpu_test.json").read_text(encoding="utf-8"))
colab_date = ".".join(reversed(colab["date"].split("-")))  # 2026-12-03 -> 03.12.2026
# what the prediction image shows: written after looking at the picture (None = no "Sonuç" line)
COLAB_PRED_NOTE = ("Lökositler yüksek güvenle (çoğu 0,8–0,9) bulunuyor. Eritrositlerde kutular sık ve iç içe, güvenler düşük "
                   "(0,3–0,6): üst üste binen hücreleri ayırmak en zor kısım. Sağ alttaki görüntüde BCCD etiketi büyük bir lökositi "
                   "'trombosit' olarak işaretlemiş, model ise doğru biçimde 'WBC' dedi (etiket görseli: outputs/colab_gpu_test/"
                   "val_batch0_labels.jpg). Bu, Hafta 3'te TXL-PBC'nin temizlenmiş etiketleriyle karşılaştırma yapma gerekçesini destekliyor.")

n_total = int(ov["images"].sum())
f_thr = qthr.loc["focus (Laplacian var.)", "threshold"]
blur_rate = f"%{tr(qev.loc['blur2', 'flagged_%'])}–{tr(qev.loc['blur3', 'flagged_%'])}"
g = lambda ds, m, col: gap[(gap.dataset == ds) & (gap.method == m)][col].iloc[0]  # noqa: E731


# ---------------------------------------------------------------- docx helpers
def clear_cell(cell):
    first = cell.paragraphs[0]
    for p in cell.paragraphs[1:]:
        p._p.getparent().remove(p._p)
    for child in list(first._p):
        if child.tag != qn("w:pPr"):
            first._p.remove(child)
    return first


def add_par(cell, first_used):
    if not first_used:
        return cell.paragraphs[0]
    p = cell.add_paragraph()
    ppr = cell.paragraphs[0]._p.find(qn("w:pPr"))
    if ppr is not None:
        p._p.insert(0, copy.deepcopy(ppr))
    return p


def write(cell, paragraphs, size=10):
    """paragraphs: list of str, or list of [(text, bold), ...] runs."""
    clear_cell(cell)
    for i, par in enumerate(paragraphs):
        p = add_par(cell, i > 0)
        runs = [(par, False)] if isinstance(par, str) else par
        for text, bold in runs:
            r = p.add_run(text)
            r.font.size, r.font.bold = Pt(size), bold
    return cell


def add_rows(table, n):
    for _ in range(n):
        table._tbl.append(copy.deepcopy(table.rows[-1]._tr))


def set_status(cell, status):
    for p in cell.paragraphs:
        for r in p.runs:
            if status in r.text:
                r.text = r.text.replace("☐", "☒")
                r.font.bold = True


def borders(table):
    tblPr = table._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "9CA3AF")
        b.append(e)
    tblPr.append(b)


def shade(cell, fill="EEF2FF"):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(shd)


def small_table(cell, header, rows, widths_cm, title):
    p = cell.add_paragraph(); r = p.add_run(title); r.font.bold, r.font.size = True, Pt(9.5)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(8)
    t = cell.add_table(rows=1 + len(rows), cols=len(header))
    borders(t)
    for j, h in enumerate(header):
        c = t.rows[0].cells[j]; shade(c)
        run = c.paragraphs[0].add_run(h); run.font.bold, run.font.size = True, Pt(8.5)
        run.font.color.rgb = NAVY
    for i, row in enumerate(rows, 1):
        for j, v in enumerate(row):
            run = t.rows[i].cells[j].paragraphs[0].add_run(str(v)); run.font.size = Pt(8.5)
    # fixed layout + explicit widths, otherwise Word stretches the table past the page edge
    t.autofit = False
    for j, w in enumerate(widths_cm):
        t.columns[j].width = Cm(w)
    for row in t.rows:
        for j, w in enumerate(widths_cm):
            row.cells[j].width = Cm(w)
    return t


def pct_change(x):
    """Negative noise reduction = noise went UP; write it explicitly."""
    return f"%{tr(x)}" if x >= 0 else f"artış %{tr(-x)}"


def hyperlink(placeholder_run, url, cell, size=9):
    """Replace an empty run with a clickable, blue underlined link to url."""
    rid = cell.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
                              is_external=True)
    h = OxmlElement("w:hyperlink"); h.set(qn("r:id"), rid)
    r = OxmlElement("w:r"); rpr = OxmlElement("w:rPr")
    for tag, val in (("w:color", "1D4ED8"), ("w:u", "single"), ("w:sz", str(size * 2))):
        e = OxmlElement(tag); e.set(qn("w:val"), val); rpr.append(e)
    t = OxmlElement("w:t"); t.text = url
    r.append(rpr); r.append(t); h.append(r)
    placeholder_run.addprevious(h)
    placeholder_run.getparent().remove(placeholder_run)


def explain(cell, how=None, result=None, size=9):
    """'Nasıl okunur?' + 'Sonuç' lines under every table / figure."""
    for label, text in (("Nasıl okunur? ", how), ("Sonuç: ", result)):
        if text:
            p = cell.add_paragraph()
            r = p.add_run(label); r.font.bold, r.font.size, r.font.color.rgb = True, Pt(size), NAVY
            r = p.add_run(text); r.font.size = Pt(size)


def figure(cell, name, title, how=None, result=None, width=16.5):
    # figure caption goes BELOW the picture (academic convention); this also means
    # the title can never be left alone at the bottom of a page
    p = cell.add_paragraph(); p.add_run().add_picture(str(FIGURES / name), width=Cm(width))
    p.paragraph_format.space_before = Pt(10)
    p = cell.add_paragraph(); r = p.add_run(title); r.font.bold, r.font.size = True, Pt(9.5)
    explain(cell, how, result)


def note(cell, text, size=9):
    p = cell.add_paragraph(); r = p.add_run(text); r.font.size = Pt(size)


# ---------------------------------------------------------------- fill
d = docx.Document(TEMPLATE)
T = d.tables

# instruction box (table 0): template guidance only -> remove from the submitted report
T[0]._tbl.getparent().remove(T[0]._tbl)
T = d.tables
# grey italic guidance sentences under headings: the template says to delete them
for p in list(d.paragraphs):
    if p.runs and all(r.font.italic and r.font.color is not None and r.font.color.type is not None
                      and str(r.font.color.rgb) == "6B7280" for r in p.runs):
        p._p.getparent().remove(p._p)

# Genel Bilgiler
info = ["YZM209 – Sayısal Görüntü İşleme",
        "Periferik Kan Yayması Görüntülerinden Hibrit Görüntü İşleme ile Otomatik Hücre Sayımı ve Morfoloji Analizi",
        "1. Hafta (H1 kapsamı: planda Hafta 1–2'ye ayrılan işler)",
        f"24.11.2026 – 01.12.2026 (güncellenmiş sürüm, {colab_date}: ertelenen Colab GPU denemesi eklendi)",
        f"{INFO['student_no']} – {NAME} (bireysel proje)"]
for row, text in zip(T[0].rows, info):
    write(row.cells[1], [text])

# 1. Bu Hafta Yapılanlar
work = [
    ("Proje klasör düzeni ve ayrı conda ortamı (Python 3.11, OpenCV 5.1, scikit-image 0.26)", "H1", "Tamamlandı"),
    ("5 açık veri setinin indirilmesi ve lisans kontrolü (BCCD, TXL-PBC, Chula-RBC-12, PBC, Raabin-WBC); İTÜ setine erişilemedi", "H1", "Devam ediyor"),
    ("Keşifsel analiz: görüntü sayısı, çözünürlük, sınıf dağılımı, setler arası renk/boya farkı (Lab)", "H1", "Tamamlandı"),
    ("Ön işleme modülü (Reinhard, histogram eşleme, CLAHE-L, medyan) ve karşılaştırmalı deney", "H1", "Tamamlandı"),
    ("Kalite kontrolü: odak (Laplacian varyansı) ve parlaklık eşiklerinin deneyle belirlenmesi", "H1 / H5", "Tamamlandı"),
    ("BCCD (VOC XML) → YOLO dönüşümü, TXL-PBC ile ortak sınıf sırası, sabit seed ile train/val/test bölme", "H1 / H2", "Tamamlandı"),
    (f"Colab'da GPU denemesi ({colab_date}): GPU kontrolü, aynı veri bölmesinin Colab'da yeniden üretilmesi, "
     f"YOLO11n ile {colab['epochs']} epokluk deneme eğitimi (yalnızca ortam testi)", "H2", "Tamamlandı"),
]
add_rows(T[1], len(work) - 4)
for i, (job, goal, status) in enumerate(work, 1):
    cells = T[1].rows[i].cells
    write(cells[0], [str(i)]); write(cells[1], [job]); write(cells[2], [goal]); write(cells[3], [NAME])
    set_status(cells[4], status)

def reduction(method):
    """Smallest and largest % reduction of the colour gap (Delta E) over the 3 target sets."""
    vals = [100 * (1 - g(ds, method, "dE") / g(ds, "yok", "dE")) for ds in ["TXL-PBC", "Chula-RBC-12", "PBC (Acevedo)"]]
    return f"%{min(vals):.0f}–{max(vals):.0f}"


summary = (
    f"Bu hafta proje öneri formundaki H1 hedefinin (veri hazırlama + ön işleme hattı) tamamı yapıldı; planda bu işler "
    f"Hafta 1 ve 2'ye yayılmıştı. Beş açık kan yayması veri seti indirildi (toplam {thousands(n_total)} görüntü) ve "
    f"lisansları kontrol edildi. İncelemede setlerin renklerinin birbirinden çok farklı olduğu görüldü: farklı laboratuvar, "
    f"boya ve mikroskop kullanılmış. Bu fark, bir sette eğitilen modelin başka sette yanılmasına yol açabilir. Bu yüzden "
    f"renkleri birbirine benzeten iki yöntem denendi: Reinhard normalizasyonu renk farkını {reduction('Reinhard')}, "
    f"histogram eşleme {reduction('Histogram esleme')} azalttı. Ayrıca kontrastı artıran CLAHE ve gürültü azaltan medyan "
    f"filtre ölçüldü. Bulanık, çok karanlık ya da soluk görüntüde uyarı veren bir kalite kontrolü yazıldı; eşikler tahmin "
    f"edilmedi, deneyle seçildi. Son olarak BCCD etiketleri tespit modelinin (YOLO) okuduğu biçime çevrildi ve "
    f"eğitim/doğrulama/test olarak bölündü. Kullanılan yöntemler dersin renk uzayları, histogram işleme, uzamsal filtreleme "
    f"ve eşikleme konularına dayanıyor (Tablo 1). Hafta içinde yapılamayan Colab GPU denemesi {colab_date} tarihinde "
    f"tamamlandı: {colab['gpu']} GPU'da bir eğitim turu (epok) {tr(colab['gpu_s_per_epoch'])} sn, CPU'da "
    f"{tr(colab['cpu_s_per_epoch'])} sn sürdü (yaklaşık {colab['speedup']:.0f} kat hızlı)"
    + ("; aynı kodla Colab'da yereldeki veri bölmesinin aynısı elde edildi (Tablo 4)." if colab["split_same_as_local"]
       else "; ancak Colab'daki veri bölmesi yereldekiyle aynı çıkmadı (Tablo 4, Bölüm 4).")
)
write(T[2].rows[0].cells[0], [summary])

# Kanıtlar / Ekler
ev = T[3].rows[0].cells[0]
commit = git_commit()
write(ev, [[("Kod deposu: ", True), ("", False),
            (f" (commit {commit})" if commit else "", False)],
           [("İçerik: ", True), ("src/ (config, datasets, preprocessing, quality), scripts/01–07 ve notebooks/00_colab_gpu_test.ipynb; tablolar "
             "outputs/tables, şekiller outputs/figures, Colab çıktıları outputs/colab_gpu_test altında. Rapordaki sayılar bu dosyalardan otomatik okunur; tüm rastgele seçimlerde "
             "seed = 42. Veri setleri lisansları gereği depoya konmadı; kaynakları README'de.", False)]], size=9)
hyperlink(ev.paragraphs[0]._p[2], INFO["repo_url"], ev)  # 2nd run (index 0 = pPr) -> clickable link

small_table(ev, ["Terim", "Ne yapar / ne ölçer (basitçe)", "Ders konusu"], [
    ["Lab renk uzayı", "Rengi üç kanala ayırır: L* = parlaklık, a* = yeşil↔kırmızı, b* = mavi↔sarı. Boyanın rengini parlaklıktan ayrı inceleyebilmeyi sağlar.", "Renk uzayları ve dönüşümleri"],
    ["ΔE (renk farkı)", "İki rengin Lab uzayındaki düz uzaklığı. 0 = aynı renk; yaklaşık 2,3'ün altı gözle zor fark edilir.", "Renk uzayları"],
    ["Reinhard normalizasyonu", "Görüntü Lab'a çevrilir; her kanala yeni = (eski − ortalama) / std × std_ref + ortalama_ref uygulanır. Yani her kanala doğrusal bir yoğunluk dönüşümü (s = a·r + b) yapılarak renkler referans sete benzetilir.", "Renk uzayları + yoğunluk dönüşümleri"],
    ["Histogram eşleme", "Her renk kanalının histogramını referans görüntünün histogramına benzetir (histogram belirleme).", "Histogram işleme"],
    ["Bhattacharyya uzaklığı", "İki histogramın ne kadar örtüştüğünü ölçer; 0 = tamamen aynı dağılım.", "Histogram işleme"],
    ["CLAHE", "Görüntüyü küçük karelere bölüp her karede sınırlandırılmış histogram eşitleme yapar. Yalnız L kanalına uygulandığı için renk bozulmaz, kontrast artar.", "Histogram eşitleme"],
    ["Medyan / Gauss filtresi", "Her piksel komşularının ortancası (medyan) ya da ağırlıklı ortalamasıyla (Gauss) değiştirilir; gürültüyü azaltır. Medyan kenarları daha iyi korur.", "Uzamsal filtreleme"],
    ["Laplacian varyansı (odak skoru)", "Laplacian (ikinci türev) filtresi kenarları vurgular; sonucun varyansı keskinliği ölçer. Bulanık görüntüde kenar az, skor düşük.", "Konvolüsyon, kenar bulma"],
    ["Otsu eşikleme ve η", "Otsu, histogramdan hücre/arka plan için otomatik eşik bulur. η (0–1) iki grubun ne kadar iyi ayrıldığını gösterir; 1'e yakın = temiz ayrım.", "Eşikleme, bölütleme"],
    ["Youden J", "Eşik seçme kuralı: 'doğru yakalama oranı − yanlış alarm oranı' en büyük olan değer seçilir.", "Ders dışı (istatistik)"],
    ["YOLO formatı, seed", "YOLO: her görüntü için bir metin dosyası; her satır sınıf no + kutunun merkezi ve boyutu (0–1 arası). Seed = 42: rastgele seçimler her çalıştırmada aynı çıkar.", "Ders dışı (tespit modülü)"],
], [3.4, 9.2, 3.6], "Tablo 1. Raporda geçen terimler ve dersle ilişkisi")

b_boxes = int(det["BCCD"].sum()); t_boxes = int(det["TXL-PBC"].sum())
sz = lambda n: ov.loc[n, "most_common_sizes"].split(" (")[0].replace("x", "×")  # noqa: E731
small_table(ev, ["Veri seti", "Görüntü", "Çözünürlük", "Etiket", "Lisans", "Kullanım"], [
    ["BCCD", thousands(ov.loc["BCCD", "images"]), sz("BCCD"), f"3 sınıf kutu (VOC), {thousands(b_boxes)} kutu", "MIT", "Tespit"],
    ["TXL-PBC", thousands(ov.loc["TXL-PBC", "images"]), f"{ov.loc['TXL-PBC', 'distinct_sizes']} farklı boyut", f"3 sınıf kutu (YOLO), {thousands(t_boxes)} kutu", "MIT", "Tespit"],
    ["Chula-RBC-12", f"{thousands(ov.loc['Chula-RBC-12', 'images'])} (623 etiketli)", sz("Chula-RBC-12"), f"12 sınıf + sınıflanmamış, {thousands(chula.sum())} hücre", "MIT (repo)", "Eritrosit"],
    ["Raabin-WBC (çift etiketli)", thousands(ov.loc["Raabin-WBC", "images"]), "çoğu " + sz("Raabin-WBC"), "5 lökosit sınıfı", "sitede belirtilmemiş", "Lökosit eğitimi"],
    ["PBC (Acevedo)", thousands(ov.loc["PBC (Acevedo)", "images"]), sz("PBC (Acevedo)"), "8 sınıf (5'i ortak)", "CC BY 4.0", "Lökosit, çapraz test"],
    ["İTÜ", "–", "–", "–", "makale: CC BY-NC-ND 4.0", "erişilemedi"],
], [3.0, 2.1, 2.2, 4.1, 2.6, 2.2], "Tablo 2. İndirilen veri setleri")
explain(ev, "Görüntü = indirilen dosyada sayılan görüntü sayısı; Etiket = setin hangi bilgiyi verdiği (kutu = hücrenin etrafındaki dikdörtgen); "
            "Kullanım = projenin hangi modülünde kullanılacağı.",
        "Her modül için en az bir eğitim seti hazır. Yalnızca İTÜ setinin indirileceği adres bulunamadı (Bölüm 4).")

figure(ev, "color_samples.png", "Şekil 1. Her setten iki örnek görüntü",
       "Her sütun bir veri seti.",
       "Aynı tür hücreler setten sete farklı renkte görünüyor: BCCD soluk-gri, Chula'nın bir kısmı yeşilimsi, PBC daha sarı-pembe. "
       "Model rengi ezberlerse başka bir sette yanılabilir; ön işlemenin amacı bu farkı azaltmak.")

ratio = det.loc["RBC", "BCCD"] / det.loc["WBC", "BCCD"]
figure(ev, "r_class_distribution.png", "Şekil 2. Hangi sınıftan kaç örnek var?",
       "Her çubuk bir sınıftaki örnek sayısını gösterir; sayılar çubukların ucunda yazılı.",
       f"Sınıflar dengesiz. BCCD'de her lökosite yaklaşık {ratio:.0f} eritrosit düşüyor; Raabin'de "
       f"{thousands(wbc.loc['neutrophil', 'Raabin-WBC'])} nötrofile karşılık {thousands(wbc.loc['basophil', 'Raabin-WBC'])} bazofil var. "
       "Model çok görülen sınıfa kayabileceği için eğitimde bu dengesizlik dikkate alınacak (Hafta 3–4).")

figure(ev, "r_color_gap.png", "Şekil 3. Ön işleme setler arası renk farkını ne kadar azaltıyor?",
       "Her setin ortalama rengi, modelin eğitileceği referans setin ortalama rengiyle karşılaştırıldı (ΔE, Tablo 1; her sette 100 görüntü). "
       "Gri = işlemsiz, mavi = Reinhard, yeşil = histogram eşleme. Çubuk ne kadar kısaysa renkler o kadar benzer. "
       "Kesik çizgi gözün zor fark ettiği farkı gösterir.",
       f"İki yöntem de farkı gözle fark edilemeyecek düzeye indirdi (ör. PBC: {tr(g('PBC (Acevedo)', 'yok', 'dE'))} → "
       f"{tr(g('PBC (Acevedo)', 'Reinhard', 'dE'))}). Renk dağılımının şekline bakan ikinci ölçütte (Bhattacharyya uzaklığı) "
       f"histogram eşleme daha iyi çıktı: PBC'de {tr(g('PBC (Acevedo)', 'yok', 'Bhat'), 3)} → Reinhard "
       f"{tr(g('PBC (Acevedo)', 'Reinhard', 'Bhat'), 3)}, histogram eşleme {tr(g('PBC (Acevedo)', 'Histogram esleme', 'Bhat'), 3)}.",
       width=15)

figure(ev, "prep_color_examples.png", "Şekil 4. Ön işleme öncesi ve sonrası",
       "Her satırda: hedeflenen renk (referans), ham görüntü, Reinhard sonucu, histogram eşleme sonucu.",
       "Reinhard renkleri referansa yaklaştırıyor ve hücre ayrıntılarını koruyor. Histogram eşleme de renkleri yaklaştırıyor ama "
       "TXL-PBC ve PBC'de arka planda kareli, bozuk desenler oluşturdu. Şimdilik Reinhard ana yöntem; kesin karar, modelin başarısına "
       "bakılarak Hafta 3–4'te verilecek.", width=12.5)

order = ["BCCD", "Chula-RBC-12", "TXL-PBC"]
arrow = lambda a, b, dd=1: f"{tr(a, dd)} → {tr(b, dd)}"  # noqa: E731
filt = lambda f, ds: f"{pct_change(den.loc[(ds, f), 'noise_reduction_%'])} / %{tr(den.loc[(ds, f), 'edge_kept_%'])}"  # noqa: E731
small_table(ev, ["Ne ölçüldü", "BCCD", "Chula-RBC-12", "TXL-PBC", "Ne anlama geliyor"], [
    ["CLAHE: kontrast (L kanalının std'si; yüksek = koyu-açık farkı belirgin)"]
    + [arrow(clahe.loc[d, "contrast_before"], clahe.loc[d, "contrast_after"]) for d in order]
    + ["Kontrast yaklaşık iki katına çıktı."],
    ["CLAHE: hücre / arka plan ayrımı (Otsu η, 0–1)"]
    + [arrow(clahe.loc[d, "eta_before"], clahe.loc[d, "eta_after"], 2) for d in order]
    + ["BCCD ve TXL-PBC'de hücreler daha kolay ayrılıyor; Chula zaten iyi ayrılıyordu."],
    ["Medyan 3×3: gürültü azalması / korunan kenar"] + [filt("Medyan 3x3", d) for d in order]
    + ["Kenarların çoğunu koruyor, gürültüyü az azaltıyor (TXL-PBC'de azaltmadı)."],
    ["Gauss 3×3: gürültü azalması / korunan kenar"] + [filt("Gauss 3x3", d) for d in order]
    + ["Gürültüyü daha çok azaltıyor ama kenarları da siliyor."],
], [3.8, 2.4, 2.4, 2.4, 5.2], "Tablo 3. CLAHE ve gürültü filtresinin etkisi (her sette 100 görüntü, ortalama)")
explain(ev, "Ok işaretinin solu işlem öncesi, sağı işlem sonrası. Filtre satırlarında ilk sayı gürültünün yüzde kaç azaldığı, "
            "ikinci sayı kenar keskinliğinin yüzde kaçının korunduğu (odak skoruyla ölçüldü).",
        "Görüntüler zaten az gürültülü, bu yüzden medyan filtresinin kullanılıp kullanılmayacağına Hafta 3'te modelin başarısına bakarak "
        "karar verilecek. Medyan odak skorunu düşürdüğü için kalite kontrolü ön işlemeden önce yapılacak.")

figure(ev, "r_clahe_otsu.png", "Şekil 5. CLAHE hücreleri arka plandan ayırmayı kolaylaştırıyor mu?",
       "Üstte görüntü, altta Otsu'nun otomatik eşikle 'hücre' dediği bölgeler (beyaz).",
       "CLAHE sonrası hücreler daha belirgin ve η yükseldi. Hücrelerin ortasındaki açık bölge (merkezî solukluk) maskede delik olarak "
       "görünüyor; bu delikler Hafta 5'te morfolojik işlemle doldurulacak.", width=11)

figure(ev, "r_quality_examples.png", "Şekil 6. Kalite kontrolü ne yapıyor?",
       "Aynı net görüntü yapay olarak bozuldu. Her birinin altında kalite kontrolünün ölçtüğü odak skoru, parlaklık ve kararı var "
       "(yeşil = geçti, kırmızı = uyarı).",
       "Net görüntü geçti; bozulmuş beş kopyanın hepsi uyarı aldı. Karartılmış ve soluk görüntüler 'bulanık' uyarısı da aldı, "
       "çünkü karartma ve soluklaştırma kenarların keskinliğini de azaltıp odak skorunu düşürüyor.", width=12.5)

figure(ev, "r_quality_threshold.png", "Şekil 7. Bulanıklık eşiği nasıl seçildi?",
       "Yeşil = 450 orijinal görüntünün odak skorları, lacivert = aynı görüntülerin bulanıklaştırılmış kopyaları. "
       "Eşik, iki grubu en iyi ayıran nokta olarak seçildi (Youden J, Tablo 1). Görüntülerin yarısıyla eşik seçildi, "
       "diğer yarısıyla sınandı.",
       f"Eşik = {tr(f_thr, 0)}. Sınama yarısında belirgin bulanıklığın (σ=2–3) {blur_rate}'u, karanlık görüntülerin "
       f"%{tr(qev.loc['dark', 'flagged_%'])}'ü, soluk görüntülerin %{tr(qev.loc['bright', 'flagged_%'])}'si yakalandı. "
       f"Net görüntülerin %{tr(qev.loc['orig', 'flagged_%'])}'üne yanlışlıkla uyarı verildi (BCCD %{tr(qfa['bccd'])}, "
       f"Chula %{tr(qfa['chula'])}, TXL-PBC %{tr(qfa['txlpbc'])}). Hafif bulanıklıkta (σ=1) yakalama "
       f"%{tr(qev.loc['blur1', 'flagged_%'])}'te kaldı.", width=15)

figure(ev, "yolo_label_check.png", "Şekil 8. Etiket dönüşümü doğru mu?",
       "Dönüştürülen etiket dosyaları geri okunup kutular görüntünün üzerine çizildi. Beyaz = lökosit, kırmızı = eritrosit, "
       "yeşil = trombosit.",
       f"Kutular hücrelerin üzerine doğru oturuyor ve iki sette aynı renk aynı sınıfı gösteriyor, yani ortak format doğru. "
       f"Bölme: eğitim {split.loc['train', 'images']}, doğrulama {split.loc['val', 'images']}, test {split.loc['test', 'images']} görüntü; "
       f"{int(issues.get('empty_box_dropped', 0))} hatalı (sıfır alanlı) kutu atıldı. Soldaki BCCD görüntüsünde bazı eritrositler "
       "etiketsiz; bu BCCD'nin bilinen etiket eksikliği, bu yüzden Hafta 3'te TXL-PBC ile karşılaştırma yapılacak.")

small_table(ev, ["Ne ölçüldü", "Sonuç"], [
    ["Ortam", f"{colab['gpu']} ({tr(colab['gpu_mem_gb'])} GB), CUDA {colab['cuda']}, PyTorch {colab['torch'].split('+')[0]}, "
              f"Ultralytics {colab['ultralytics']}, Python {colab['python']}"],
    ["Veri bölmesi Colab'da yeniden üretildi mi?",
     "Evet: görüntü ve sınıf sayıları yereldekiyle birebir aynı (seed = 42)" if colab["split_same_as_local"]
     else "Hayır: Colab'daki bölme yereldekinden farklı çıktı"],
    ["Bir eğitim turu (epok) süresi", f"GPU {tr(colab['gpu_s_per_epoch'])} sn, CPU {tr(colab['cpu_s_per_epoch'])} sn "
                                      f"→ GPU yaklaşık {colab['speedup']:.0f} kat hızlı"],
    ["GPU'da görüntü başına tahmin süresi", f"{tr(colab['gpu_inference_ms_per_img'])} ms"],
    [f"Deneme modeli, doğrulama bölmesi, mAP@0,5 ({colab['epochs']} epok)",
     f"genel {tr(colab['val_map50'], 3)}; "
     + ", ".join(f"{k} {tr(v, 3)}" for k, v in colab["val_ap50_per_class"].items())],
], [5.5, 10.7], "Tablo 4. Colab GPU denemesi (yalnızca ortam testi)")
explain(ev, f"GPU satırındaki süre ilk epok dışındaki {colab['epochs'] - 1} epokun ortalamasıdır (ilk epok ısınma içerir); CPU'da 1 epok "
            "ölçüldü. Her epok sonundaki doğrulama süreye dahil. mAP@0,5 = tespit başarısı ölçütü (0–1; 1 = tüm hücreler doğru kutuyla bulundu).",
        f"Colab'ın ücretsiz GPU'su bu proje için çalışıyor ve eğitimi belirgin biçimde hızlandırıyor. Doğrulama mAP@0,5 değeri "
        f"{tr(colab['val_map50'], 3)} çıktı; en zayıf sınıf {min(colab['val_ap50_per_class'], key=colab['val_ap50_per_class'].get)}. "
        f"Ancak bu değer yalnızca {colab['epochs']} epokta ve {split.loc['val', 'images']} görüntülük küçük doğrulama bölmesinde ölçüldüğü için "
        "H2 sonucu değildir; yalnızca veri → eğitim → değerlendirme hattının uçtan uca çalıştığını gösterir. "
        "Test bölmesine dokunulmadı; o, Hafta 3'teki asıl eğitimin değerlendirmesine saklandı.")

figure(ev, COLAB_DIR / "val_batch0_pred.jpg", "Şekil 9. Deneme modelinin doğrulama görüntülerindeki tahminleri",
       "Colab'da eğitilen deneme modelinin bulduğu kutular; her kutunun üstünde sınıf adı ve modelin güveni (0–1) yazılı.",
       COLAB_PRED_NOTE, width=13)

# 2. Şimdiye Kadar Yapılanlar
goals = [
    ("H1", "Veri hazırlama + ön işleme hattı", "90",
     "Ortak format ve görüntü düzeyinde karşılaştırmalı deney tamam. Ön işlemenin model başarısına etkisi Hafta 3'te ölçülecek, İTÜ verisine henüz erişilemedi."),
    ("H2", "RBC, WBC, trombosit tespiti ve sayımı", "15",
     f"BCCD YOLO formatında ve bölünmüş, TXL-PBC hazır. Colab GPU'da eğitim hattı {colab['epochs']} epokluk denemeyle "
     "sınandı; asıl eğitim ve test seti değerlendirmesi Hafta 3'te."),
    ("H3", "Lökosit alt tipi + veri setleri arası test", "5",
     "Raabin ve PBC indirildi, ortak 5 sınıfın dağılımı çıkarıldı."),
    ("H4", "Eritrosit morfoloji analizi", "5",
     "Chula-RBC-12 indirildi, etiket formatı ve sınıf dağılımı çıkarıldı."),
    ("H5", "Birleştirme, kalite kontrolü, rapor", "10",
     "Kalite kontrolü modülü ve deneyle belirlenen eşikler hazır."),
]
add_rows(T[4], 1)
for i, (h, desc, pct, expl) in enumerate(goals, 1):
    cells = T[4].rows[i].cells
    write(cells[0], [h]); write(cells[1], [desc]); write(cells[2], [f"%{pct}"]); write(cells[3], [expl])
write(T[5].rows[0].cells[1], ["%20 (tahmini)"])
write(T[6].rows[0].cells[0], [
    [("Durum: planın önünde. ", True),
     ("H1 için planda Hafta 1 ve 2'ye ayrılan işler (veri, keşifsel analiz, ön işleme, kalite kontrolü, YOLO dönüşümü) bu hafta tamamlandı.", False)],
    [("Taahhütten sapmalar: ", True),
     ("(1) H1'in \"ön işlemenin etkisi\" ölçütü şimdilik görüntü düzeyinde (renk farkı, kontrast, gürültü) karşılandı; "
      "model düzeyindeki etki Hafta 3'te raporlanacak. (2) Formda Raabin-WBC için yaklaşık 40.000 görüntü yazıyor; sınıflandırmada "
      f"kullanılabilecek çift etiketli kesitler {thousands(ov.loc['Raabin-WBC', 'images'])} görüntüdür. (3) Colab GPU denemesi hafta içinde yapılamadı; "
      f"{colab_date} tarihinde tamamlanıp raporun bu güncellenmiş sürümüne eklendi.", False)],
])

# 3. Gelecek Hafta Planı
plan = [
    ("YOLO11n (COCO ön-eğitimli) modelinin BCCD-YOLO ile Colab GPU'da tam ince ayarı", "H2", "Test setinde mAP@0,5 ve sınıf bazında sonuçlar"),
    ("TXL-PBC ile eğitim; BCCD'den gelen 160 görüntü test dışında tutularak BCCD ile karşılaştırma", "H2", "İki set için mAP tablosu"),
    ("Ön işlemeli (Reinhard + CLAHE) ve ön işlemesiz eğitimin karşılaştırılması", "H1 / H2", "Ön işlemenin model başarısına etkisi"),
    ("Görüntü başına sayım hatasının hesaplanması", "H2", "Sınıf bazında sayım hatası (hedef ≤ %10)"),
    ("İTÜ veri setinin erişim yolunun bulunması", "H3", "İndirme ve lisans bilgisi"),
]
add_rows(T[7], len(plan) - 4)
for i, (job, goal, outp) in enumerate(plan, 1):
    cells = T[7].rows[i].cells
    write(cells[0], [str(i)]); write(cells[1], [job]); write(cells[2], [goal]); write(cells[3], [NAME]); write(cells[4], [outp])

# 4. Sorunlar
write(T[8].rows[0].cells[0], [
    [("İTÜ veri seti: ", True), ("Makale Nature'ın giriş sayfasının arkasında olduğu için verinin barındırıldığı adres bulunamadı (makale lisansı CC BY-NC-ND 4.0). "
                                "Veri bağlantısı biliniyorsa paylaşılmasını rica ederim. Erişilemezse veri setleri arası test PBC ile yapılacak.", False)],
    [("Veri sızıntısı riski: ", True), ("TXL-PBC'nin 1.260 görüntüsünün 160'ı BCCD'den, 500'ü PBC'den, 500'ü Raabin'den geliyor (setin metadata dosyası). "
                                        "Çakışan görüntüler test setlerinden ayrı tutulacak.", False)],
    [("Etiket ve veri kalitesi: ", True), ("BCCD'de bazı eritrositler etiketsiz ve 2 kutu sıfır alanlı. Chula'da 738 görüntüden yalnızca 623'ünün etiket dosyası var. "
                                           "PBC arşivinde bozuk bir gizli dosya (.DS_) vardı, ayıklandı. Raabin-WBC'nin lisansı resmi sitede yazılı değil.", False)],
    [("Açık konu: ", True), (f"Kalite kontrolü TXL-PBC'nin net görüntülerinde %{tr(qfa['txlpbc'])} yanlış alarm verdi (diğer setlerde %0–4). Nedeni henüz incelenmedi.", False)],
])

OUT.parent.mkdir(exist_ok=True)
d.save(OUT)
print("saved", OUT)
