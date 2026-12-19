# Periferik Kan Yayması Görüntülerinden Otomatik Hücre Sayımı ve Morfoloji Analizi

YZM209 – Sayısal Görüntü İşleme dersi final projesi (2026–2027 Güz).

Bir kan yayması mikroskop görüntüsünden hücreleri (eritrosit, lökosit, trombosit) sayan, lökositleri alt tiplerine ayıran ve
eritrosit morfolojisini ölçen modüler bir sistem. Sistem tanı koymaz; uzmana ön değerlendirme sunar.

## Durum
- **H1 – Veri hazırlama + ön işleme hattı:** tamamlandı (keşifsel analiz, ön işleme karşılaştırma deneyi, kalite kontrolü, BCCD → YOLO).
- **H2 – Tespit ve sayım:** mAP@0,5 hedefi (≥ %85) tuttu (TXL-PBC test: %98,5); sayım hatası hedefi (≤ %10) üç hücre türünde de tuttu: eritrosit %19,6 → %6,5, trombosit %15,2 → %6,1 (testte yalnızca 44 trombosit), lökosit %0,5.
- **H3 – Lökosit alt tipi:** kendi setinde doğruluk %97–98; başka laboratuvarda düşüş var. Türkiye'den KU-Optofil setinde (4.898 görüntü) renk artırımlı DenseNet-121: normalizasyonsuz doğruluk %94,1 / makro F1 %69,4, Reinhard ile %95,2 / %75,3.
- **H4 – Eritrosit morfolojisi:** Chula-RBC-12'de modül testinde makro F1 %83,3; birleşik sistemde %80,4 (önceki sürüm %71,4; hedef ≥ %80, tek eğitim ve tek test bölmesi).
- **H5 – Birleşik prototip:** çalışıyor; CPU'da görüntü başına en fazla 1,8 sn (hedef < 5 sn).

## Prototip
```
python app.py        # http://127.0.0.1:7860
```
Görüntü yüklenir; kalite kontrolü, sayım, lökosit alt tipi, eritrosit ölçümleri ve biçimleri tek bir raporda gösterilir (HTML olarak indirilebilir).

![Örnek çıktı](outputs/figures/pipeline_example.png)

Eğitilmiş ağırlıklar depoda yoktur. `KanYaymasi_veri/models/` altında beklenenler: `yolo_hafta3/plt_n.pt`, `lokosit_h3/densenet121_renkart.pt`
(not defterleri 03 ve 02), `rbc_system_resnet18.pt`, `rbc_system_rf.joblib` (betik 18). Ayrıca `processed/wbc_224/colour_targets.npz` (betik 15) gerekir.

### Birleşik sistemin sonuçları
| Ölçüm | Sonuç |
|---|---|
| Süre, görüntü başına (dizüstü, CPU) | ortanca 0,2–0,9 sn, en uzun 1,8 sn |
| Sayım hatası, TXL-PBC test (128 görüntü) | eritrosit %6,5, trombosit %6,1, lökosit %0,5 |
| Lökosit alt tipi, Raabin TestA (300 görüntü, tespit dahil) | %97,7 (önceki sürüm %96,3) |
| Lökosit alt tipi, PBC (50 görüntü, başka laboratuvar) | %64,0 (önceki sürüm %46,0) |
| Lökosit alt tipi, KU-Optofil (286 görüntü, sınıf başına en çok 60, tespit dahil) | %79,7 (önceki sürüm %31,1) |
| Eritrosit biçimi, Chula test (makro F1 / doğruluk) | %80,4 / %85,7 (önceki sürüm %71,4 / %82,0) |
| Etiketli Chula hücrelerinden bulunan | %93,3 (önceki sürüm %88,5) |
| "Çoğu hücre anormal" uyarısı, Chula test | duyarlılık %88 (89 görüntü), özgüllük %75 (16 görüntü) |

Güncel prototip: YOLO11n (`plt_n`) + renk artırımlı DenseNet-121 + hibrit eritrosit sınıflandırıcısı. Lökosit modeli seçilirken dış test setlerinin (PBC, Raabin Test-B)
sonuçlarına bakıldı; KU-Optofil hiçbir ayarda kullanılmadı. Eritrosit test katı bu sürümde iki kez ölçüldü (bırakılan tespit modeliyle %79,5, seçilenle %80,4).

**Tespit modelinin seçimi:** Trombositli görüntüler eğitimde üç kez gösterilerek iki yeni YOLO eğitildi. Sayım hatası en düşük olan büyük model (`plt_s`),
eğitimde hiç görmediği Chula görüntülerinde etiketli hücrelerin yalnızca %79'unu buldu (eski model %93, `plt_n` %94). Bu yüzden `plt_n` seçildi (`32_detector_compare.py`).

**Aşırı parlak görüntüler:** Kalite kontrolü görüntüyü aşırı parlak bulursa tespit, kontrastı gerilmiş kopya üzerinde yapılır. Chula doğrulama katında bu görüntülerdeki hücrelerin %92'si bulunuyor.

**Kenar kuralı:** Fazla sayılan eritrositlerin %96'sı, görüntü kenarında yalnızca ince bir dilimi görünen gerçek hücrelerdi. Kenardaki hücre artık
görünen kısa kenarı tipik hücre çapının en az 0,45 katıysa sayılır. Oran doğrulama setinde seçildi (`21_count_edge_rule.py`).

**Eritrosit ölçekli kırpma:** Lökosit kesiti önceden lökositin kendi kutusuna göre alınıyordu; küçük lenfosit büyütülüp eozinofile benziyordu. Pencere artık
aynı görüntüdeki eritrositlerin ortanca boyunun 3,73 katı. Katsayı yalnızca Raabin eğitim görüntülerinden hesaplandı (`29_wbc_crop_scale.py`).

### Bilinen sınırlılıklar
- Trombosit: yeni model, trombositsiz 95 test görüntüsünün 3'ünde yanlış alarm veriyor (önceki model 0). Yüzde hata yalnızca trombositli 33 görüntüden hesaplanır; bütün görüntülerde ortalama sapma 0,031'den 0,062'ye çıktı.
- PBC'de monosit hâlâ zayıf (12 görüntünün 2'si doğru, 9'u bazofil sanılıyor). Renk artırımlı DenseNet, Raabin Test-B'de (başka kamera) ilk EfficientNet'in biraz gerisinde.
- KU-Optofil'de en zayıf sınıf eozinofil: fotoğrafın tamamı verildiğinde %80'i nötrofil sanılıyor (Reinhard), prototipte 60 eozinofilin 39'u doğru. Nötrofil çoğunlukta olduğu için doğruluk tek başına yanıltıcı, makro F1 ile birlikte okunmalı.
- Özgün BCCD etiketleriyle eritrosit sayım hatası %46,6 (ilk tespit modeliyle): bu sette çok sayıda eritrosit etiketsiz. Temizlenmiş TXL-PBC etiketleriyle BCCD kökenli görüntülerde hata %9,6.
- **Eritrosit biçimleri yalnızca Chula görüntülerinde geçerli.** Çoğu sağlıklı olan PBC ve Raabin hücrelerinin %59–61'ini anormal sınıflıyor. Bu yüzden 20'den az ölçülebilir hücre varsa biçim sınıfı gösterilmez.
- **Modül testindeki %83,3 kısmen kısayoldu:** ilk CNN hücrenin çevresini öğrenmişti (bütün eliptositler 32 aşırı parlak görüntüde). Birleşik sistemin CNN'i yalnızca hücreyi ve ışık geçirgenliğini görür. Boya koyuluğu değiştirildiğinde de eliptositleri tanıyor (%91 → %94; `33_elliptocyte_shortcut.py`).
- Ölçek çubuğu olmadığı için boyut yalnızca aynı görüntüdeki hücrelere göre değerlendirilir.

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
  15. `15_wbc_prepare.py` — H3: lökosit kesitleri (Raabin, PBC; 5 ortak sınıf) 224 px'e küçültülür, fotoğraf bazlı train/val bölmesi, TestA sızıntı işareti, renk hedefleri; `--zip` ile Drive'a yüklenecek `wbc_train.zip` (yalnızca train + val)
  16. `16_wbc_evaluate.py` — H3: Colab'da eğitilen lökosit modellerini tüm test setlerinde (PBC dahil) yerelde CPU'da değerlendirir
  17. `17_rbc_system_data.py`, 18. `18_rbc_system_train.py` — H5: eritrosit sınıflandırıcısını birleşik sistemin kendi kesitleriyle eğitir
  19. `19_match_wbc_labels.py` — H5: TXL-PBC test görüntülerinin lökosit alt tipini özgün setlerden bulur
  20. `20_pipeline_evaluate.py` — H5: uyarı sınırları, uçtan uca doğruluk ve süre
  21. `21_count_edge_rule.py` — H2: kenardaki eritrositler için sayım kuralı ve sayım hatası
  22. `22_wbc_colour_aug_examples.py` — H3: renk artırımı örnekleri
  23. `23_wbc_scale_ruler.py` — H3: eritrosit çapıyla setler arası ölçek farkı
  24. `24_classical_rbc_count.py` — H2: Otsu + watershed sayımı ile YOLO karşılaştırması
  25. `25_platelet_threshold.py` — H2: trombosit için ayrı güven eşiği denemesi
  26. `26_quality_vs_error.py` — kalite uyarısı ile sayım hatasının ilişkisi
  27. `27_wbc_gradcam.py`, 28. `28_wbc_gradcam_focus.py` — H3: Grad-CAM ve arka plan kısayolunun ölçümü
  29. `29_wbc_crop_scale.py` — H3/H5: lökosit kesitinin eritrosit boyuna göre alınması
  30. `30_platelet_edge_rule.py` — H2: kenardaki trombositler için sayım kuralı
  31. `31_wbc_ku_optofil.py` — H3/H5: Türkiye'den KU-Optofil setinde (hasta bazlı test bölümü) veri setleri arası test; `--prototype` yalnızca prototipi ölçer
  32. `32_detector_compare.py` — H2: üç tespit modelinin sayım hatası ve başka laboratuvara genellemesi
  33. `33_elliptocyte_shortcut.py` — H4: CNN eliptositi biçiminden mi, görüntünün solukluğundan mı tanıyor?
- `app.py` — H5: arayüz; `src/pipeline.py` — bütün modülleri bağlayan hat; `src/report.py` — dijital yayma raporu; `tests/` — birleştirme testleri (`pytest`)
- `src/wbc.py` — H3: lökosit veri yükleyici, EfficientNet-B0 / DenseNet-121 ince ayarı, test görüntülerine renk normalizasyonu (Reinhard, histogram eşleme), ölçütler
- `src/detection.py` — YOLO ile sayım ve görüntü başına sayım hatası (güven eşiği doğrulama setinde seçilir)
- `notebooks/00_colab_gpu_test.ipynb` — Colab GPU denemesi (GPU kontrolü, bölmenin Colab'da yeniden üretilmesi, kısa YOLO eğitimi); çıktısı `outputs/colab_gpu_test/` altına açılır
- `notebooks/01_yolo_tespit.ipynb` — Hafta 3: dört YOLO11n eğitimi (BCCD / TXL-PBC × ham / ön işlemeli), test setlerinde mAP@0,5 ve sayım hatası; çıktısı `outputs/yolo_hafta3/` altına açılır
- `notebooks/02_lokosit_siniflandirma.ipynb` — H3: Drive'a yüklenen `wbc_train.zip` ile EfficientNet-B0 ve DenseNet-121 eğitimi; testlerin tamamı yerelde `16_wbc_evaluate.py` ile; çıktısı `outputs/lokosit_h3/` altına açılır
- `notebooks/03_yolo_trombosit.ipynb` — H2: trombositli görüntüleri çoğaltarak YOLO11n / YOLO11s eğitimi; çıktısı `outputs/yolo_trombosit/` altına açılır
- `outputs/tables`, `outputs/figures` — tüm deney sonuçları

## Veri setleri ve lisanslar
| Set | Kaynak | Lisans |
|---|---|---|
| BCCD | github.com/Shenggan/BCCD_Dataset | MIT |
| TXL-PBC | github.com/lugan113/TXL-PBC_Dataset | MIT |
| Chula-RBC-12 | github.com/Chula-PIC-Lab/Chula-RBC-12-Dataset | MIT (repo LICENSE) |
| PBC (Acevedo) | data.mendeley.com/datasets/snkd93bnjr/1 | CC BY 4.0 |
| Raabin-WBC (çift etiketli kesitler) | raabindata.com | sitede belirtilmemiş |
| KU-Optofil PBC (öneri formundaki "İTÜ" seti) | doi.org/10.5281/zenodo.17333317 (makale: doi.org/10.1038/s41597-026-06761-y) | veri CC BY 4.0; makale CC BY-NC-ND 4.0 |
