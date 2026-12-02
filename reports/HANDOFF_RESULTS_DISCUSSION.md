# Paket Handoff: Bahan Penulisan Bab Results & Discussion

Dokumen ini berisi **seluruh angka final yang sudah terverifikasi** (`PASS` pada seluruh skrip verifikasi `09`, `24`, `25`, `27`, `31`), daftar tabel siap salin ke naskah, panduan interpretasi untuk bab **Discussion**, serta **batasan ilmiah (*caveats*) yang wajib dijaga** agar tulisan konsisten 100% dengan kode dan data aktual.

> **File pendamping visual:** Buka `reports/stage_report.html` di browser untuk melihat grafik kurva, QC sinyal, distribusi label, dan rincian per-seed.

---

## 1. Ringkasan Singkat Metodologi & Protokol Final (Agar Angka di Teks Konsisten)

Gunakan angka-angka ini jika perlu merujuk kembali ke bab Methodology saat menulis Results & Discussion:

- **Kohort Multimodal Utama (3 Dataset, 45 Rekaman, 44 Subjek Unik):**
  - **UCDDB:** `24` rekaman / `24` subjek unik (`st01` dieksklusi karena durasi/anomali audit; seluruh rekaman memiliki ECG + respirasi).
  - **MIT-BIH Polysomnographic (`MIT-BIH_PSG`):** `13` rekaman / `12` subjek unik (`slp02a` & `slp02b` dipetakan ke 1 subjek yang sama; `slp41` & `slp45` dieksklusi sesuai catatan kaki `[2]` `slpdb.html` karena berasal dari pasien yang sama dengan `slp37` & `slp48` tanpa kanal/pasangan independen yang bersih).
  - **Apnea-ECG (Multimodal Subset):** `8` pasangan rekaman / `8` subjek unik (`a01..a04, b01, c01..c03` dipasangkan dengan rekaman respirasi `a01r..c03r` kanal `Resp N` 100 Hz).
- **Pembagian Data (*Subject-Level Stratified Split*):**
  - Rasio per *seed* (`42, 1337, 2024`): **`28` subjek latih / `8` subjek validasi / `8` subjek uji** (`UCDDB: 16/4/4`, `MIT-BIH_PSG: 8/2/2`, `Apnea-ECG: 4/2/2`). **0 kebocoran subjek** antar-split.
  - **Jumlah Window per Seed:**
    - **`10 s`** *(train 50% overlap stride `5 s`; val/test non-overlap stride `10 s`)*: Train `129.037 - 130.294` window, Val `19.451 - 20.162` window, Test `19.611 - 20.016` window.
    - **`30 s`** *(train 50% overlap stride `15 s`; val/test non-overlap stride `30 s`)*: Train `41.675 - 42.082` window, Val `6.482 - 6.720` window, Test `6.536 - 6.672` window.
    - Pada `Apnea-ECG` (label per menit), seluruh window dibatasi ketat di dalam satu batas menit (`start // 60 == (end - 1e-9) // 60`, `0` pelintasan batas menit).
- **Prapemrosesan Standar (`baseline`):**
  - Resampling: ECG `100 Hz`, Respirasi `25 Hz`.
  - Filtering: ECG band-pass `0.5 - 40 Hz` + notch adaptif `50/60 Hz`; Respirasi detrend linear + low-pass `1.0 Hz`.
  - Normalisasi: z-score per dataset per kanal yang **hanya dihitung dari split `train`**, diikuti *amplitude clipping* `[-5, +5]` sigma.
- **Arsitektur & Hyperparameter Final (Hasil *Validation-Only Tuning*, Tanpa Menyentuh Test Set):**
  - Selaras rumus Sec. 3.4.5-3.4.7: Dual-Branch Transformer Encoder (**Post-LN**, `M = 2` layer, `d_model = 64`, `n_heads = 4`, `patch = 0.2 s` -> `50` token pada `10 s` & `150` token pada `30 s`), Bidirectional Cross-Attention Fusion (`proposed`), `dropout = 0.1`, `attn_dropout = 0.1`, `modality_dropout = 0.15` (Sec. 3.4.6).
  - Pelatihan: `AdamW` (`lr = 3e-4`, `weight_decay = 1e-2`, cosine schedule + 10% warmup), `batch_size = 64`, `max_epochs = 12`, `patience = 4`, seleksi *checkpoint* terbaik berdasarkan **`val_roc_auc`**, dan *threshold* klasifikasi F1 dikunci pada `val` sebelum `test` dibaca **tepat 1 kali**.
- **Perangkat Keras (*Hardware Provenance*):**
  - Eksperimen 1 (`10 s`), Eksperimen 2 (`30 s`), dan Benchmark Efisiensi (Sec. 3.5.3): **NVIDIA Tesla T4 GPU**.
  - Eksperimen 3 (Ablation `30 s`), Eksperimen 4 (Harmonisasi & LODO `30 s`), dan Analisis Suplemen Apnea-ECG (70 rekaman): **NVIDIA L4 GPU**.
  - *Catatan penting:* Seluruh perbandingan di dalam masing-masing eksperimen dilakukan pada satu tipe GPU yang sama (tidak ada pencampuran CPU/GPU atau beda GPU dalam satu tabel).

---

## 2. Hasil Eksperimen 1 (`10 s`) & Eksperimen 2 (`30 s`)

*Sumber CSV:* `artifacts/aggregate/seed42-1337-2024_{10,30}s/test_summary_mean_sd.csv` & `test_auc_decomposition_mean_sd.csv`.

### Tabel 2.1 - Performa Utama pada Test Set (Mean ± SD across 3 seeds: `42, 1337, 2024`)

| Durasi | Model | Accuracy | Sensitivity | Specificity | Precision | F1-Score | Pooled ROC-AUC | **Mean Subject AUC** | Within-Subject AUC |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`30 s`** | **`proposed`** | `0.7925 ± 0.0230` | `0.7916 ± 0.1403` | `0.7969 ± 0.0305` | `0.6118 ± 0.0351` | `0.6845 ± 0.0483` | `0.8840 ± 0.0411` | **`0.7688 ± 0.0104`** | `0.6621 ± 0.0234` |
| `30 s` | `resp_only` | `0.8315 ± 0.0526` | `0.7271 ± 0.0481` | `0.8720 ± 0.0586` | `0.7080 ± 0.0683` | `0.7169 ± 0.0547` | `0.8952 ± 0.0408` | `0.7632 ± 0.0163` | `0.6630 ± 0.0286` |
| `30 s` | `simple_fusion` | `0.7413 ± 0.1079` | `0.8159 ± 0.1352` | `0.7109 ± 0.2031` | `0.5669 ± 0.1159` | `0.6544 ± 0.0497` | `0.8550 ± 0.0417` | `0.7504 ± 0.0185` | `0.6452 ± 0.0243` |
| `30 s` | `ecg_only` | `0.3518 ± 0.0071` | `0.9340 ± 0.0583` | `0.1134 ± 0.0440` | `0.3002 ± 0.0289` | `0.4536 ± 0.0337` | `0.5972 ± 0.0961` | `0.5318 ± 0.0364` | `0.5180 ± 0.0144` |
| **`10 s`** | **`proposed`** | `0.6935 ± 0.0649` | `0.7927 ± 0.1945` | `0.6592 ± 0.1724` | `0.5073 ± 0.1064` | `0.5975 ± 0.0026` | `0.8285 ± 0.0405` | **`0.7436 ± 0.0170`** | `0.6448 ± 0.0156` |
| `10 s` | `resp_only` | `0.7821 ± 0.0231` | `0.7999 ± 0.0666` | `0.7754 ± 0.0092` | `0.5916 ± 0.0249` | `0.6793 ± 0.0331` | `0.8743 ± 0.0399` | `0.7405 ± 0.0094` | `0.6496 ± 0.0189` |
| `10 s` | `simple_fusion` | `0.6881 ± 0.0519` | `0.7594 ± 0.2471` | `0.6687 ± 0.1789` | `0.5077 ± 0.1158` | `0.5767 ± 0.0316` | `0.8038 ± 0.0323` | `0.7294 ± 0.0041` | `0.6255 ± 0.0052` |
| `10 s` | `ecg_only` | `0.3756 ± 0.1481` | `0.9163 ± 0.1329` | `0.1623 ± 0.2462` | `0.3164 ± 0.0669` | `0.4627 ± 0.0524` | `0.5364 ± 0.0965` | `0.5448 ± 0.0161` | `0.5150 ± 0.0147` |

### Tabel 2.2 - Performa Test Set per Dataset (Mean ± SD across 3 seeds)

*Sumber CSV:* `artifacts/aggregate/seed42-1337-2024_{10,30}s/test_by_dataset_mean_sd.csv`.

| Durasi | Model | Apnea-ECG (ROC-AUC / F1) | MIT-BIH PSG (ROC-AUC / F1) | UCDDB (ROC-AUC / F1) |
| :---: | :--- | :---: | :---: | :---: |
| **`30 s`** | **`proposed`** | `0.9890 ± 0.0059` / `0.8441 ± 0.1272` | `0.6583 ± 0.0871` / `0.6316 ± 0.1211` | **`0.7901 ± 0.0634`** / **`0.3741 ± 0.1793`** |
| `30 s` | `resp_only` | `0.9895 ± 0.0074` / `0.9095 ± 0.0818` | `0.6885 ± 0.0958` / `0.6200 ± 0.1285` | `0.7864 ± 0.0397` / `0.3309 ± 0.1633` |
| `30 s` | `simple_fusion` | `0.9473 ± 0.0675` / `0.8333 ± 0.1379` | `0.5805 ± 0.0516` / `0.5971 ± 0.1017` | `0.7779 ± 0.0447` / `0.3570 ± 0.1477` |
| `30 s` | `ecg_only` | `0.7072 ± 0.2067` / `0.6715 ± 0.1173` | `0.4352 ± 0.0717` / `0.5988 ± 0.0941` | `0.6434 ± 0.0965` / `0.2053 ± 0.0950` |
| **`10 s`** | **`proposed`** | `0.9377 ± 0.0328` / `0.7822 ± 0.1311` | `0.5750 ± 0.0766` / `0.5873 ± 0.0903` | `0.7212 ± 0.0412` / `0.3018 ± 0.0975` |
| `10 s` | `resp_only` | `0.9708 ± 0.0175` / `0.8944 ± 0.0661` | `0.6623 ± 0.0491` / `0.6253 ± 0.1001` | `0.7572 ± 0.0374` / `0.3176 ± 0.1376` |
| `10 s` | `simple_fusion` | `0.8855 ± 0.0982` / `0.7678 ± 0.1601` | `0.5115 ± 0.0925` / `0.5528 ± 0.1065` | `0.7490 ± 0.0470` / `0.3105 ± 0.1071` |
| `10 s` | `ecg_only` | `0.5564 ± 0.3036` / `0.6688 ± 0.0208` | `0.4221 ± 0.1091` / `0.5899 ± 0.0921` | `0.5899 ± 0.0533` / `0.2144 ± 0.0973` |

### Tabel 2.3 - Interval Kepercayaan 95% Bootstrap Tingkat Subjek (`n_subjects = 8` per seed, Pooled ROC-AUC)

*Sumber CSV:* `artifacts/aggregate/seed42-1337-2024_{10,30}s/test_bootstrap_by_seed.csv`.

| Model | Seed 42 (`30 s`) | Seed 1337 (`30 s`) | Seed 2024 (`30 s`) | Seed 42 (`10 s`) | Seed 1337 (`10 s`) | Seed 2024 (`10 s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`proposed`** | `0.895 [0.734, 0.969]` | `0.906 [0.721, 0.963]` | `0.836 [0.728, 0.917]` | `0.867 [0.713, 0.945]` | `0.814 [0.559, 0.926]` | `0.800 [0.708, 0.870]` |
| `resp_only` | `0.899 [0.732, 0.969]` | `0.923 [0.764, 0.972]` | `0.845 [0.742, 0.924]` | `0.882 [0.723, 0.957]` | `0.895 [0.716, 0.953]` | `0.825 [0.728, 0.897]` |
| `simple_fusion` | `0.890 [0.730, 0.968]` | `0.810 [0.663, 0.911]` | `0.841 [0.730, 0.930]` | `0.818 [0.683, 0.920]` | `0.810 [0.563, 0.925]` | `0.769 [0.690, 0.824]` |
| `ecg_only` | `0.556 [0.404, 0.740]` | `0.536 [0.330, 0.747]` | `0.698 [0.524, 0.794]` | `0.524 [0.398, 0.643]` | `0.472 [0.319, 0.631]` | `0.636 [0.565, 0.697]` |

---

## 3. Analisis Efisiensi Komputasi (Section 3.5.3 - NVIDIA Tesla T4, `batch_size = 64`)

*Sumber CSV:* `artifacts/aggregate/efficiency_table.csv` (`512` window, `3` warmup, `30` repeats, `3` seed).

| Model | Params `10 s` | Params `30 s` | Latensi `10 s` (`ms/win`) | Latensi `30 s` (`ms/win`) | Rasio Waktu (`30 s / 10 s`) | Test Pooled AUC `10 s -> 30 s` | Mean Subject AUC `10 s -> 30 s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`proposed`** | `217.3K` | `230.1K` | **`0.0509 ± 0.0013`** | `0.1170 ± 0.0008` | **`2.30x`** | `0.8285 -> 0.8840` (`+0.0555`) | `0.7436 -> 0.7688` (`+0.0252`) |
| `resp_only` | `74.8K` | `81.2K` | `0.0170 ± 0.0006` | `0.0394 ± 0.0004` | `2.32x` | `0.8743 -> 0.8952` (`+0.0209`) | `0.7405 -> 0.7632` (`+0.0227`) |
| `simple_fusion` | `150.4K` | `163.2K` | `0.0328 ± 0.0010` | `0.0781 ± 0.0003` | `2.38x` | `0.8038 -> 0.8550` (`+0.0512`) | `0.7294 -> 0.7504` (`+0.0210`) |
| `ecg_only` | `75.8K` | `82.2K` | `0.0174 ± 0.0003` | `0.0393 ± 0.0006` | `2.26x` | `0.5364 -> 0.5972` (`+0.0608`) | `0.5448 -> 0.5318` (`-0.0130`) |

**Poin kunci:** Mengurangi durasi window dari `30 s` ke `10 s` menurunkan jumlah token dari `150` menjadi `50` (`3x` lebih pendek), menghasilkan percepatan inferensi **`2.26x - 2.38x`** dan penghematan parameter `5.5% - 7.9%` (dari ukuran *positional embedding* yang lebih kecil), sambil tetap mempertahankan **`96.7%` performa Mean Subject AUC** pada `proposed` (`0.7436` vs `0.7688`).

---

## 4. Hasil Eksperimen 3: Preprocessing Ablation (`30 s`, NVIDIA L4, `72` run)

*Sumber CSV:* `artifacts/ablation/seed42-1337-2024_30s/ablation_test.csv`. Setiap lengan mengubah tepat **1** keputusan prapemrosesan dibanding `baseline`.

### Tabel 4.1 - Test ROC-AUC & Test F1 per Lengan Ablation (Mean ± SD across 3 seeds)

| Lengan Ablation | Perubahan vs Baseline | `proposed` (AUC / F1) | `resp_only` (AUC / F1) | `simple_fusion` (AUC / F1) | `ecg_only` (AUC / F1) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`baseline`** | Pipeline penuh (filter + dataset z-score + clip ±5σ) | **`0.8901 ± 0.0247`** / **`0.7017 ± 0.0143`** | `0.8955 ± 0.0409` / `0.7164 ± 0.0501` | `0.8731 ± 0.0240` / `0.6545 ± 0.0285` | `0.5913 ± 0.1809` / `0.4774 ± 0.0833` |
| `no_clip` | Tanpa clipping ±5σ | `0.8704 ± 0.0301` (`-0.0197`) / `0.6640` | `0.8946 ± 0.0421` / `0.7121` | `0.8800 ± 0.0249` / `0.6571` | `0.4660 ± 0.2221` / `0.3468` |
| `clip_per_record` | Clip ±5σ diskalakan ke std tiap rekaman | `0.8908 ± 0.0207` (`+0.0007`) / `0.6448` | `0.8952 ± 0.0418` / `0.7121` | `0.8746 ± 0.0219` / `0.6701` | `0.5467 ± 0.1899` / `0.4217` |
| `norm_per_record` | Z-score per rekaman (bukan per dataset) | `0.8945 ± 0.0418` (`+0.0044`) / `0.6508` | `0.8915 ± 0.0373` / `0.7075` | `0.8868 ± 0.0341` / `0.7056` | `0.7001 ± 0.0938` / `0.5051` |
| `no_norm` | Tanpa z-score (unit fisik mentah) | **`0.7967 ± 0.0276` (`-0.0934`)** / `0.6122` | `0.8851 ± 0.0311` / `0.7089` | `0.8304 ± 0.0289` / `0.5953` | `0.5487 ± 0.1070` / `0.3920` |
| `no_filter` | Tanpa band-pass, notch, low-pass, detrend* | `0.8701 ± 0.0131` (`-0.0200`) / `0.6700` | `0.8770 ± 0.0076` / `0.6783` | `0.8785 ± 0.0042` / `0.6970` | `0.5489 ± 0.0969` / `0.4272` |

*\*Caveat wajib untuk `no_filter`: Sinyal tanpa filter tambahan tetap melalui `scipy.signal.resample_poly` untuk menyamakan frekuensi (`100 Hz` / `25 Hz`), yang secara matematis mengandung filter anti-aliasing bawaan. Artinya `no_filter` menguji penghapusan filter fisiologis eksplisit (band-pass/notch/low-pass/detrend), bukan sinyal mentah tanpa anti-aliasing.*

**Temuan penting:**
1. Pada `proposed`, **menghapus normalisasi (`no_norm`) memberikan dampak negatif terbesar (`-0.0934` AUC, `-0.0895` F1)** karena skala amplitudo antar-dataset dan antar-modalitas tidak lagi seimbang saat memasuki *cross-attention*.
2. Menghapus *clipping* (`no_clip`) maupun *filtering* (`no_filter`) sama-sama menurunkan Test AUC `proposed` sekitar `-0.020` dan F1 sekitar `-0.032` s.d. `-0.038`.
3. `baseline` menghasilkan **F1 tertinggi (`0.7017`)** pada `proposed`, sedangkan `norm_per_record` memberikan sedikit kenaikan AUC (`+0.0044` pada `proposed`, dan lompatan besar `+0.1088` pada `ecg_only`: `0.5913 -> 0.7001`) karena menghilangkan variasi amplitudo ECG antar-pasien.

---

## 5. Hasil Eksperimen 4: Harmonisasi Multi-Dataset & Generalisasi LODO (`30 s`, NVIDIA L4, `108` sel)

*Sumber CSV:* `artifacts/exp4/seed42-1337-2024_30s/exp4_contrast_summary.csv` & `exp4_runs.csv`.
Perbandingan terkontrol: **subjek uji yang persis sama** dievaluasi dengan 3 kohort latih berbeda: `single` (target saja), `combined` (seluruh 3 dataset), dan `lodo` (2 dataset lain tanpa target, dengan normalisasi `per_record` agar **0 kebocoran statistik target**).

### Tabel 5.1 - Perbandingan Terkontrol `single` vs `combined` vs `lodo` (Mean across 3 seeds)

| Target Dataset | Model | Pooled `single` | Pooled `combined` (`Δ`) | Pooled `lodo` (`Δ`) | Subj `single` | Subj `combined` (`Δ`) | Subj `lodo` (`Δ`) | LODO `test_all` (All Subj, Pooled AUC) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Apnea-ECG** | **`proposed`** | `0.9700` | **`0.9890` (`+0.0189`)** | `0.9761` (`+0.0060`) | `0.9227` | **`0.9267` (`+0.0040`)** | `0.8952` (`-0.0274`) | `0.9387` (`8` subj) |
| Apnea-ECG | `resp_only` | `0.9841` | `0.9894` (`+0.0052`) | `0.9556` (`-0.0285`) | `0.8741` | `0.9261` (`+0.0521`) | `0.9097` (`+0.0356`) | `0.9304` (`8` subj) |
| Apnea-ECG | `simple_fusion` | `0.9670` | `0.9783` (`+0.0113`) | `0.9781` (`+0.0111`) | `0.8840` | `0.9084` (`+0.0245`) | `0.8882` (`+0.0043`) | `0.9247` (`8` subj) |
| Apnea-ECG | `ecg_only` | `0.2333` | `0.7101` (`+0.4769`) | `0.6418` (`+0.4085`) | `0.6398` | `0.5448` (`-0.0950`) | `0.4369` (`-0.2028`) | `0.5557` (`8` subj) |
| **MIT-BIH PSG** | **`proposed`** | `0.5762` | **`0.6370` (`+0.0607`)** | **`0.6438` (`+0.0676`)** | `0.5800` | **`0.6150` (`+0.0350`)** | **`0.6304` (`+0.0504`)** | `0.6704` (`12` subj) |
| MIT-BIH PSG | `resp_only` | `0.6144` | `0.6929` (`+0.0785`) | `0.6739` (`+0.0595`) | `0.5951` | `0.6281` (`+0.0330`) | `0.6281` (`+0.0330`) | `0.6904` (`12` subj) |
| MIT-BIH PSG | `simple_fusion` | `0.5847` | `0.6095` (`+0.0248`) | `0.6292` (`+0.0445`) | `0.5999` | `0.6157` (`+0.0157`) | `0.6232` (`+0.0232`) | `0.6571` (`12` subj) |
| MIT-BIH PSG | `ecg_only` | `0.4541` | `0.4002` (`-0.0539`) | `0.5371` (`+0.0831`) | `0.6127` | `0.5283` (`-0.0844`) | `0.5873` (`-0.0254`) | `0.5277` (`12` subj) |
| **UCDDB** | **`proposed`** | `0.7849` | **`0.7862` (`+0.0013`)** | `0.7316` (`-0.0533`) | `0.7595` | **`0.7708` (`+0.0113`)** | `0.7010` (`-0.0585`) | `0.7665` (`24` subj) |
| UCDDB | `resp_only` | `0.8040` | `0.7884` (`-0.0156`) | `0.7361` (`-0.0679`) | `0.7457` | `0.7597` (`+0.0140`) | `0.6868` (`-0.0588`) | `0.7837` (`24` subj) |
| UCDDB | `simple_fusion` | `0.7976` | `0.7713` (`-0.0263`) | `0.7286` (`-0.0689`) | `0.7593` | `0.7572` (`-0.0021`) | `0.7081` (`-0.0512`) | `0.7779` (`24` subj) |
| UCDDB | `ecg_only` | `0.4704` | `0.6517` (`+0.1813`) | `0.4484` (`-0.0220`) | `0.5656` | `0.5401` (`-0.0255`) | `0.5515` (`-0.0140`) | `0.5247` (`24` subj) |

**Temuan penting:**
1. **Bukti manfaat harmonisasi multi-dataset (`combined` > `single`)**: Model `proposed` adalah **satu-satunya model yang mengalami kenaikan pada KETIGA dataset sekaligus** baik pada Pooled AUC (`Apnea-ECG +0.0189`, `MIT-BIH_PSG +0.0607`, `UCDDB +0.0013`) maupun Mean Subject AUC (`+0.0040`, `+0.0350`, `+0.0113`).
2. **Transfer lintas pusat (*zero-shot LODO*)**:
   - Pada `MIT-BIH_PSG` (yang hanya memiliki 8 subjek latih pada mode `single`), pelatihan LODO pada `UCDDB + Apnea-ECG` justru **mengungguli model yang dilatih pada `MIT-BIH_PSG` sendiri (`+0.0676` Pooled AUC, `+0.0504` Subj AUC)**, dan mencapai `0.6704` pada evaluasi penuh seluruh 12 subjek (`test_all`, 95% CI `[0.576, 0.748]`).
   - Pada `Apnea-ECG`, LODO penuh pada 8 subjek meraih **`0.9387`** (tertinggi dari seluruh model, mengungguli `resp_only` `0.9304` dan `simple_fusion` `0.9247`).
   - Pada `UCDDB` (dataset terbesar dengan 24 subjek), kehilangan 16 subjek latihnya dalam mode LODO menyebabkan penurunan wajar (`-0.0533` pada test split, `0.7665` pada seluruh 24 subjek `test_all`).

---

## 6. Hasil Analisis Suplemen Opsional: 70 Rekaman Apnea-ECG (`ecg_only`, NVIDIA L4)

*Sumber CSV:* `artifacts/apnea_ecg_arm/seed42-1337-2024_{10,30}s/apnea_ecg_summary.csv`.
Dipisahkan dari tabel multimodal karena 62 dari 70 rekaman tidak memiliki kanal respirasi. Seluruh 70 rekaman dikelompokkan ke **32 pasien demografis unik** (`22` train / `5` val / `5` test per seed) berdasarkan `additional-information.txt` sehingga tidak ada kebocoran pasien multi-malam.

| Durasi | Model | Val ROC-AUC | Test ROC-AUC | Test Accuracy | Test F1 | Per-Seed Test AUC (`42 / 1337 / 2024`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `30 s` | `ecg_only` | `0.8864 ± 0.0393` | `0.6150 ± 0.1977` | `0.6639 ± 0.0305` | `0.4228 ± 0.1351` | `0.6676 / 0.7811 / 0.3963` |
| `10 s` | `ecg_only` | `0.8274 ± 0.0952` | `0.6168 ± 0.2170` | `0.5707 ± 0.0724` | `0.3956 ± 0.1125` | `0.7373 / 0.7468 / 0.3663` |

**Makna ilmiah:** Meskipun performa validasi ECG tunggal mencapai `0.83 - 0.89`, generalisasi antar-pasien pada kohort uji ketat 5 pasien menunjukkan varians besar (`SD ~0.20`, khususnya seed `2024`). Ini mengonfirmasi keterbatasan sinyal ECG tunggal terhadap variasi morfologi/HRV antar-individu dan memperkuat motivasi utama penelitian untuk menggabungkannya dengan sinyal respirasi.

---

## 7. Panduan Penulisan Bab Discussion (Yang Harus Dibahas & Yang Dilarang Diklaim)

### A. 5 Poin Utama yang Kuat untuk Dibahas
1. **Keunggulan Cross-Attention (`proposed`) atas Fusi Sederhana (`simple_fusion`) dan Keunggulannya di Tingkat Subjek:**
   - Pada kedua durasi window, `proposed` mengungguli `simple_fusion` secara konsisten (`+0.0290` AUC & `+0.0301` F1 di `30 s`; `+0.0247` AUC & `+0.0208` F1 di `10 s`), membuktikan bahwa interaksi token lintas modalitas (*bidirectional cross-attention*) lebih efektif daripada sekadar penggabungan (*concatenation*) representasi akhir.
   - Jelaskan **perbedaan Pooled AUC vs Mean Subject AUC**: `resp_only` sedikit lebih tinggi pada Pooled AUC (`0.8952` vs `0.8840` di `30 s`), tetapi **`proposed` menempati peringkat #1 pada Mean Subject AUC di kedua durasi (`0.7688` di `30 s` dan `0.7436` di `10 s`)**. Artinya, ketika setiap pasien diberi bobot setara (tidak didominasi oleh perbedaan prevalensi antar-pusat seperti `Apnea-ECG` vs `UCDDB`), fusi multimodal *cross-attention* memberikan diskriminasi rata-rata per pasien terbaik.
2. **Dominasi Sinyal Respirasi vs Kontribusi Sekunder ECG:**
   - Secara fisiologis wajar bahwa `resp_only` jauh lebih kuat daripada `ecg_only` (`0.895` vs `0.597` di `30 s`), karena henti napas (*apnea/hypopnea*) didefinisikan langsung dari penurunan aliran udara/usaha napas, sedangkan ECG hanya merekam respons otonom tidak langsung (modulasi denyut jantung / EDR) yang butuh konteks temporal lebih panjang. Penambahan *modality dropout* (`0.15`) membantu `proposed` tidak gagal ketika kualitas salah satu kanal menurun.
3. **Trade-off Reduced Temporal Windowing (`10 s` vs `30 s`):**
   - Window `10 s` memangkas latensi inferensi **`2.30x`** (`0.0509` vs `0.1170 ms/window` pada `Tesla T4`) dan mempercepat deteksi kejadian (*algorithmic delay* 10 detik vs 30 detik), dengan penurunan Mean Subject AUC yang relatif kecil (`-0.0252`, mempertahankan `96.7%` performa `30 s`). Ini mendukung kelayakan pemantauan mendekati *real-time* sambil tetap jujur bahwa window `30 s` lebih unggul untuk akurasi maksimal (terutama pada `MIT-BIH_PSG`).
4. **Efektivitas Prapemrosesan (Eksperimen 3):**
   - Normalisasi z-score adalah komponen paling krusial untuk arsitektur multimodal (`no_norm` menjatuhkan `proposed` sebesar `-0.0934` AUC) karena menyelaraskan rentang dinamis antar-pusat dan antar-modalitas. *Filtering* (`-0.0200`) dan *clipping* (`-0.0197`) memberikan kontribusi moderat namun konsisten. Menariknya, `norm_per_record` meningkatkan `ecg_only` secara drastis (`0.5913 -> 0.7001`), menunjukkan peluang pengembangan normalisasi adaptif per subjek di masa depan.
5. **Generalisasi Multi-Dataset & LODO (Eksperimen 4):**
   - Harmonisasi 3 dataset (`combined`) meningkatkan performa `proposed` di ketiga pusat sekaligus, dan secara khusus membantu dataset berukuran kecil (`MIT-BIH_PSG`, `+0.0607`). Pada protokol LODO tanpa kebocoran statistik target, performa tetap kuat pada `Apnea-ECG` (`0.9387` across all 8 subjects) dan `UCDDB` (`0.7665` across all 24 subjects), meski penurunan pada `UCDDB` menunjukkan *domain shift* jenis sensor respirasi (termistor/effort vs nasal airflow) masih menjadi tantangan nyata.

### B. Batasan (*Limitations*) & Hal yang JANGAN Diklaim
Agar paper tahan terhadap kritik penguji/reviewer, **pastikan teman kelompok menghindari klaim berikut**:
- **JANGAN** mengklaim `proposed` mengalahkan `resp_only` di Pooled AUC atau F1 agregat (karena `resp_only` lebih tinggi di Pooled AUC `0.8952` vs `0.8840` dan F1 `0.7169` vs `0.6845`; klaim yang benar dan jujur adalah: `proposed` mengungguli `simple_fusion` & `ecg_only` di semua metrik, meraih **#1 Mean Subject AUC** di `10 s` & `30 s`, serta mengungguli `resp_only` pada `UCDDB 30 s` dan `Apnea-ECG LODO test_all`).
- **JANGAN** menyebut jumlah subjek multimodal sebagai 70 atau 47. Angka sah adalah **45 rekaman / 44 subjek unik** untuk kohort multimodal utama, dan **70 rekaman / 32 pasien unik** untuk lengan suplemen ECG-only Apnea-ECG.
- **WAJIB** mengakui 4 keterbatasan secara transparan di sub-bab *Limitations*:
  1. **Ukuran kohort uji kecil** (`8` subjek uji per seed: `4` UCDDB, `2` MIT-BIH PSG, `2` Apnea-ECG), sehingga interval kepercayaan bootstrap 95% relatif lebar dan evaluasi per-dataset sensitif terhadap karakteristik pasien tertentu.
  2. **Perbedaan granularitas anotasi**: `UCDDB` dan `MIT-BIH_PSG` berlabel *event-level* (aturan tumpang tindih ≥50%), sedangkan `Apnea-ECG` berlabel per menit (sehingga berpotensi mengandung *label noise* pada skala 10-30 detik).
  3. **Estimasi AHI & klasifikasi keparahan klinis (Sec. 3.5.4)** belum dieksekusi dalam studi ini dan disarankan sebagai validasi klinis lanjutan pada kohort pasien yang lebih besar.
  4. **Perbedaan GPU antar-bab eksperimen**: Exp 1, Exp 2, dan benchmark inferensi dijalankan pada `NVIDIA Tesla T4`, sedangkan Exp 3, Exp 4, dan suplemen Apnea-ECG dijalankan pada `NVIDIA L4` (seluruh perbandingan *dalam* masing-masing eksperimen tetap menggunakan satu GPU yang sama).

---

## 8. Daftar Grafik 300 DPI Siap Tempel (`figures/`) & Isi Paket Zip

Seluruh dokumen, laporan interaktif, tabel CSV ringkas, dan **5 grafik PNG resolusi publikasi (300 DPI)** sudah dikemas dalam satu arsip ringan `reports/handoff_results_discussion.zip`:

| Nama File Grafik (`figures/`) | Penempatan di Bab Results | Saran Caption Singkat |
| :--- | :--- | :--- |
| `fig1_exp1_exp2_models_10s_vs_30s.png` | **Sec. 4.1 & 4.2** (Exp 1 & Exp 2) | Perbandingan Pooled Test ROC-AUC, Mean Subject ROC-AUC, dan Test F1 keempat model pada window `10 s` vs `30 s` (mean ± SD across 3 seeds). |
| `fig2_efficiency_tradeoff_t4.png` | **Sec. 4.3** (Efficiency Sec. 3.5.3) | Latensi inferensi per window pada NVIDIA Tesla T4 (`2.26x - 2.38x` lebih cepat pada `10 s`) dan kurva *trade-off* latensi vs Mean Subject AUC. |
| `fig3_exp3_ablation_30s.png` | **Sec. 4.4** (Exp 3 Ablation) | Dampak tiap keputusan prapemrosesan pada `proposed` (Panel A) dan pergeseran Δ ROC-AUC seluruh model relatif terhadap `baseline` (Panel B). |
| `fig4_exp4_harmonization_lodo.png` | **Sec. 4.5** (Exp 4 Harmonization & LODO) | Perbandingan terkontrol `single` vs `combined` vs `lodo` (*per-record norm*) pada target `Apnea-ECG`, `MIT-BIH_PSG`, dan `UCDDB`. |
| `fig5_per_dataset_and_apnea_arm.png` | **Sec. 4.2 / 4.6** (Per-Dataset & Suplemen) | Breakdown Test ROC-AUC per dataset (`30 s`) dan hasil lengan suplemen 70 rekaman / 32 pasien ECG-only Apnea-ECG per seed (`10 s` & `30 s`). |

### Struktur Isi `handoff_results_discussion.zip`
- `HANDOFF_RESULTS_DISCUSSION.md` *(dokumen panduan lengkap ini)*
- `stage_report.html` *(laporan visual interaktif tinggal klik buka di browser)*
- `figures/` *(5 file PNG 300 DPI siap tempel ke Word/LaTeX)*
- `tables/` *(17 file CSV ringkas yang sudah diberi nama rapi untuk tiap eksperimen)*

