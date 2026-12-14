# Periferik Kan Yayması Görüntülerinden Otomatik Hücre Sayımı ve Morfoloji Analizi

YZM209 – Sayısal Görüntü İşleme dersi final projesi (2026–2027 Güz).

Bir kan yayması mikroskop görüntüsünden hücreleri (eritrosit, lökosit, trombosit) sayan, lökositleri alt tiplerine ayıran ve
eritrosit morfolojisini ölçen modüler bir sistem. Sistem tanı koymaz; uzmana ön değerlendirme sunar.

## Durum
- **H1 – Veri hazırlama + ön işleme hattı:** tamamlandı (keşifsel analiz, ön işleme karşılaştırma deneyi, kalite kontrolü, BCCD → YOLO).
- H2–H5: devam ediyor.

## Kurulum
```
conda create -n kanyayma python=3.11 -y
conda activate kanyayma
pip install -r requirements.txt
```
Veri setleri lisansları gereği depoda yok; aşağıdaki kaynaklardan indirilip `~/KanYaymasi_veri/raw/` altına konur
(başka bir yer için `KAN_DATA_ROOT` ortam değişkeni). `processed/` klasörü betiklerle oluşturulur.

## Klasörler
- `src/` — `config.py` (yollar, seed = 42), `datasets.py` (her set için ortak okuma), `preprocessing.py` (Reinhard, histogram eşleme, CLAHE-L, medyan), `quality.py` (odak + parlaklık kontrolü)
- `scripts/` — sırayla çalıştırılır:
  1. `01_eda.py` — keşifsel analiz (sayılar, çözünürlükler, sınıf dağılımı, renk farkları)
  2. `02_preprocessing_experiment.py` — ön işleme karşılaştırma deneyi
  3. `03_quality_threshold.py` — kalite eşiklerinin deneyle belirlenmesi
  4. `04_bccd_to_yolo.py` — BCCD (VOC XML) → YOLO, train/val/test bölme
  5. `05_check_yolo_labels.py` — etiket kontrol görseli
  6. `06_make_report.py <sablon.docx>` — haftalık rapor şablonunu doldurur
  7. `07_report_figures.py` — rapordaki açıklamalı şekiller
  8. `08_txlpbc_split.py` — TXL-PBC'nin sızıntısız bölmesi (BCCD kökenli görüntüler BCCD bölmesini izler)
  9. `09_make_preprocessed.py <set> <referans>` — Reinhard + CLAHE uygulanmış YOLO veri kopyası (renk hedefi referansın eğitim görüntülerinden)
  15. `15_wbc_prepare.py` — H3: lökosit kesitleri (Raabin, PBC; 5 ortak sınıf) 224 px'e küçültülür, fotoğraf bazlı train/val bölmesi, TestA sızıntı işareti, renk hedefleri, bölmenin parmak izi (Colab aynı bölmeyi üretiyor mu kontrolü)
  16. `16_wbc_evaluate.py` — H3: Colab'da eğitilen lökosit modellerini tüm test setlerinde (PBC dahil) yerelde CPU'da değerlendirir
- `src/wbc.py` — H3: lökosit veri yükleyici, EfficientNet-B0 / DenseNet-121 ince ayarı, test görüntülerine renk normalizasyonu (Reinhard, histogram eşleme), ölçütler
- `src/detection.py` — YOLO ile sayım ve görüntü başına sayım hatası (güven eşiği doğrulama setinde seçilir)
- `notebooks/00_colab_gpu_test.ipynb` — Colab GPU denemesi (GPU kontrolü, bölmenin Colab'da yeniden üretilmesi, kısa YOLO eğitimi); çıktısı `outputs/colab_gpu_test/` altına açılır
- `notebooks/01_yolo_tespit.ipynb` — Hafta 3: dört YOLO11n eğitimi (BCCD / TXL-PBC × ham / ön işlemeli), test setlerinde mAP@0,5 ve sayım hatası; çıktısı `outputs/yolo_hafta3/` altına açılır
- `notebooks/02_lokosit_siniflandirma.ipynb` — H3: Raabin'i kaynağından indirir, iki model eğitir (EfficientNet-B0, DenseNet-121), Raabin TestA / Test-B'de test eder (ham, Reinhard, histogram eşleme); PBC testi yerelde `16_wbc_evaluate.py` ile; çıktısı `outputs/lokosit_h3/` altına açılır
- `outputs/tables`, `outputs/figures` — tüm deney sonuçları

## Veri setleri ve lisanslar
| Set | Kaynak | Lisans |
|---|---|---|
| BCCD | github.com/Shenggan/BCCD_Dataset | MIT |
| TXL-PBC | github.com/lugan113/TXL-PBC_Dataset | MIT |
| Chula-RBC-12 | github.com/Chula-PIC-Lab/Chula-RBC-12-Dataset | MIT (repo LICENSE) |
| PBC (Acevedo) | data.mendeley.com/datasets/snkd93bnjr/1 | CC BY 4.0 |
| Raabin-WBC (çift etiketli kesitler) | raabindata.com | sitede belirtilmemiş |
| İTÜ | doi.org/10.1038/s41597-026-06761-y | makale CC BY-NC-ND 4.0; veri adresi bulunamadı |
