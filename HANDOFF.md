# HANDOFF: Sleep Apnea Multimodal (Pipeline v2)

Dokumen ini menjadi panduan utama eksekusi penelitian setelah perbaikan menyeluruh pipeline metodologi, preprocessing, windowing, arsitektur, dan skrip eksperimen pada 30 November 2026.

---

## 1. Dokumen Acuan Utama

| # | Berkas | Fungsi |
|---|---|---|
| 1 | `paper RM (1).pdf` | Sumber metodologi primer: Sec. 3.1 (4 eksperimen), 3.3 (3 dataset), 3.4 (preprocessing, windowing, arsitektur Post-LN + cross-attention), 3.5 (protokol evaluasi & efisiensi). |
| 2 | `config/policy.json` | Kebijakan kelayakan multimodal (45 rekaman dari 3 dataset), eksklusi rekaman, filter, pelabelan, dan rasio split subjek. |
| 3 | `config/model.json` | Konfigurasi arsitektur Post-LN dan hyperparameter hasil tuning validasi (`artifacts/tuning/tuning_summary.json`) tanpa menyentuh test set. |
| 4 | `reports/stage_report.html` | Laporan HTML mandiri yang merangkum artefak di `artifacts/` (dibangun ulang melalui `python scripts\10_report.py`). |

Seluruh artefak eksperimen lama (v1) yang terkontaminasi bug metodologi telah dipindahkan ke `artifacts/_legacy_v1/` (diabaikan oleh git) dan **tidak boleh dikutip** dalam laporan akhir maupun naskah paper.

---

## 2. Ringkasan Perbaikan Pipeline v2 (Selesai & Terverifikasi Lokal)

| Komponen | Masalah pada v1 | Perbaikan pada v2 |
|---|---|---|
| **Cakupan Dataset Multimodal (Sec. 3.3 & 3.4.2)** | Hanya memakai 2 dataset (`UCDDB`, `MIT-BIH_PSG`); 8 rekaman multimodal `Apnea-ECG` terlewat. | Mengikutsertakan **8 pasangan multimodal `Apnea-ECG`** (`a01..a04, b01, c01..c03` + rekaman pendamping `a01r..c03r` kanal `Resp N` @ 100 Hz). Total: **45 rekaman multimodal lintas 44 subjek unik** (`24` UCDDB + `13` MIT-BIH PSG + `8` Apnea-ECG). |
| **Validitas Label MIT-BIH PSG** | `slp41` (AHI=60) dan `slp45` (AHI=5) dilabeli 100% normal karena berkas `.st` tidak memuat token event napas. | `slp41` dan `slp45` dieksklusi sesuai catatan kaki resmi `[2]` `slpdb.html` (*apnea annotations unavailable*). |
| **Batas Menit Apnea-ECG** | Window 30 s dengan stride 15 s melintasi batas menit anotasi `A`/`N` (60 s). | Aturan ketat dalam satu menit: `int(start // 60) == int((end - 1e-9) // 60)` (0 pelanggaran batas pada `09_verify_windowing.py`). |
| **Lengan Opsional 70 Rekaman ECG-Only Apnea-ECG** | Memperlakukan 70 rekaman sebagai 70 subjek terpisah, padahal `additional-information.txt` mencatat **32 pasien unik** dengan rekaman berulang lintas malam (`a/b/c` dan `x`). | Dipetakan ke **32 ID pasien demografis** (`apn_p01..apn_p32`) dengan stratifikasi memakai `AHI` resmi (`22` train / `5` val / `5` test per seed, 0 kebocoran pasien). |
| **Eksperimen 3 (Ablation Preprocessing)** | Lengan `no_filter` memakai `norm_stats.json` dari sinyal terfilter (mean ~0 padahal sinyal mentah punya offset DC), lengan `no_norm` absen, hanya 2 model diuji. | `07_normalize.py` menghasilkan `norm_stats.json` (terfilter) dan `norm_stats_unfiltered.json` (tanpa filter). `23_ablation.py` kini mencakup **6 lengan** (`baseline`, `no_clip`, `clip_per_record`, `norm_per_record`, `no_norm`, `no_filter`) pada **4 model**. |
| **Eksperimen 4 (Harmonisasi 3 Dataset & LODO)** | Hanya 2 dataset, normalisasi LODO memakai statistik target (`frozen`), dan `test_all` memakai seluruh manifest termasuk window train yang overlap 50%. | Diperluas ke **3 dataset** (`UCDDB`, `MIT-BIH_PSG`, `Apnea-ECG`), default `--lodo-norm per_record` bebas kebocoran statistik target, dan `test_all` wajib non-overlap (`stride = W`). |
| **Arsitektur & Hyperparameter (Sec. 3.4.5-3.4.7)** | `norm_first=True` + LayerNorm ganda di akhir encoder, Cross-Attention menyimpang dari persamaan paper, tanpa `modality_dropout`, `lr=1e-3` tidak dituning. | `models.py` selaras penuh dengan persamaan Post-LN paper + `modality_dropout`. Tuning murni pada `train`/`val` seed 42 (`14b_tune_hparams.py`) memilih `patch_seconds=0.2`, `lr=3e-4`, `dropout=0.1`, `modality_dropout=0.15`, dan `checkpoint_metric="val_roc_auc"`. |
| **Benchmark Inferensi (Sec. 3.5.3)** | `37_benchmark_inference.py` meneruskan seluruh 512 window sekaligus alih-alih per `batch_size=64`. | Diperbaiki agar loop inferensi berjalan tepat dalam potongan `batch_size=64` baik saat warm-up maupun pengukuran berulang. |

---

## 3. Hasil Tuning Validasi Lokal (Tahap 4b, Tanpa Akses Test Set)

Dijalankan oleh `scripts/14b_tune_hparams.py` pada seed 42, durasi 30 s (`1.536` window train, `1.023` window validasi, `test_split_read = false`):

- **Fase 1 (cabang tunggal Post-LN):** `patch_seconds = 0.2` dengan `lr = 3e-4` menghasilkan rata-rata AUC validasi tertinggi (`0.7006`: `ecg_only = 0.5370`, `resp_only = 0.8641`, `F1 = 0.6618`), mengungguli `lr = 1e-3` (`0.6775`) serta patch lebih lebar `0.4 s` (`0.6539`) dan `1.0 s` (`0.6404`) yang memperhalus kompleks QRS (`80-120 ms`).
- **Fase 2 (model fusi multimodal):** Pada konfigurasi pemenang Fase 1, `proposed` mengungguli `simple_fusion` baik pada `modality_dropout = 0.00` (`0.8536` vs `0.8289`) maupun `modality_dropout = 0.15` (`0.8477` vs `0.8421`), dengan rata-rata AUC dan F1 gabungan tertinggi pada `modality_dropout = 0.15` (`mean AUC = 0.8449`, `mean F1 = 0.5948`).
- Detail lengkap tersimpan di `artifacts/tuning/tuning_trials.csv` dan `artifacts/tuning/tuning_summary.json`.

---

## 4. Status Artefak Saat Ini

### Sudah Selesai dan Tersedia di Lokal

- `artifacts/verify/` : Verifikasi checksum SHA-256 & tata letak kanal ketiga dataset.
- `artifacts/audit/` : Manifest audit 45 rekaman multimodal (`audit_manifest.csv`, `audit_summary.json`).
- `artifacts/signals/` & `artifacts/signals_unfiltered/` : Masing-masing 90 berkas `.npy` (`45` rekaman x `2` modalitas, selaras `0 ms`) beserta `signal_qc.csv` dan `resp_qc.csv`.
- `artifacts/splits/` & `artifacts/windows/` : Split 44 subjek (`16/4/4` UCDDB, `8/2/2` PSG, `4/2/2` Apnea-ECG per seed `42, 1337, 2024`) serta `windows_10s.csv` (`100.852` baris) dan `windows_30s.csv` (`29.652` baris).
- `artifacts/normalization/` : `norm_stats.json` (terfilter) dan `norm_stats_unfiltered.json` (tanpa filter) untuk ketiga dataset.
- `artifacts/apnea_ecg/`, `artifacts/signals_apnea_ecg/`, `artifacts/windows_apnea_ecg/` : Cache & manifest lengan opsional 70 rekaman ECG-only lintas 32 pasien unik (`981.993` baris 10 s, `278.629` baris 30 s).
- `artifacts/tuning/` : Hasil tuning hyperparameter validasi (`tuning_trials.csv`, `tuning_summary.json`).
- `research_cache.zip` & `research_scripts.zip` : Bundel siap unggah ke Google Drive untuk eksekusi GPU T4.

### Menunggu Eksekusi GPU di Google Colab T4

Seluruh pelatihan multi-seed penuh dan evaluasi test set v2 dijalankan di **satu perangkat GPU Tesla T4 yang sama** agar tidak terjadi pencampuran perangkat CPU vs GPU:

1. **Eksperimen 1 (10 s), Eksperimen 2 (30 s), & Efisiensi Inferensi (§3.5.3):** `notebooks/colab_train_30s.ipynb`
2. **Eksperimen 3 (6 lengan ablation x 4 model x 3 seed = 72 run):** `notebooks/colab_ablation_30s.ipynb`
3. **Eksperimen 4 (3 dataset x 3 konfigurasi x 4 model x 3 seed = 108 sel):** `notebooks/colab_exp4_30s.ipynb`
4. **Lengan Pelengkap 70 Rekaman ECG-Only Apnea-ECG (32 pasien, 10 s & 30 s):** `notebooks/colab_apnea_ecg_arm.ipynb`

---

## 5. Urutan Kerja Eksekusi Google Colab T4 & Verifikasi Pasca-Unduh

### Langkah 1: Unggah Bundel ke Google Drive

Unggah `research_cache.zip` (dan opsional `research_scripts.zip` jika kelak ada perubahan skrip saja) ke folder Google Drive:

```text
MyDrive/research/research_cache.zip
```

### Langkah 2: Jalankan Empat Notebook di Google Colab (Runtime: T4 GPU)

Setiap notebook memeriksa GPU T4, mengekstrak cache ke SSD lokal `/content/Research_v2`, memulihkan progres sebelumnya dari `MyDrive/research/results/` bila sesi sempat terputus, menjalankan uji determinisme/isolasi, melatih model, lalu menyalin hasil yang sudah sah kembali ke `MyDrive/research/results/`.

1. Buka dan jalankan `notebooks/colab_train_30s.ipynb` -> menghasilkan `results/train/`, `results/test/`, dan `results/aggregate/` (termasuk `efficiency_table.csv`).
2. Buka dan jalankan `notebooks/colab_ablation_30s.ipynb` -> menghasilkan `results/ablation/seed42-1337-2024_30s/`.
3. Buka dan jalankan `notebooks/colab_exp4_30s.ipynb` -> menghasilkan `results/exp4/seed42-1337-2024_30s/`.
4. Buka dan jalankan `notebooks/colab_apnea_ecg_arm.ipynb` -> menghasilkan `results/apnea_ecg_arm/seed42-1337-2024_{10,30}s/`.

### Langkah 3: Unduh Hasil ke Repo Lokal & Jalankan Gerbang Verifikasi

Salin isi `MyDrive/research/results/*` ke dalam folder lokal `artifacts/` pada path yang bersesuaian, lalu jalankan perintah verifikasi berikut di PowerShell dari root proyek:

```powershell
# Verifikasi agregasi Eksperimen 1, 2, dan tabel efisiensi
python scripts\19_aggregate.py --seeds 42,1337,2024 --duration 10
python scripts\20_aggregate_test.py --seeds 42,1337,2024 --duration 10
python scripts\19_aggregate.py --seeds 42,1337,2024 --duration 30
python scripts\20_aggregate_test.py --seeds 42,1337,2024 --duration 30
python scripts\36_efficiency_table.py

# Verifikasi ketat artefak Eksperimen 3, Eksperimen 4, dan lengan Apnea-ECG
python scripts\25_verify_ablation.py
python scripts\27_verify_exp4.py
python scripts\31_verify_apnea_ecg_arm.py --duration 10
python scripts\31_verify_apnea_ecg_arm.py --duration 30

# Diagnostik kalibrasi pasca-uji & perbarui laporan HTML lengkap
python scripts\17_calibration.py --seed 42 --duration 30
python scripts\18_offset_probe.py
python scripts\10_report.py
```

---

## 6. Aturan Integritas Ilmiah yang Wajib Dijaga

1. **Test set hanya dibaca satu kali per seed** memakai checkpoint dan threshold F1 validasi yang sudah dibekukan di `frozen.json`.
2. **Jangan mengubah hyperparameter atau threshold setelah melihat hasil test.**
3. **Laporkan metrik pooled bersama metrik rata-rata per subjek (`mean_subject_auc`) dan SD antar seed**, karena tiap seed multimodal menguji 8 subjek held-out (`4` UCDDB + `2` MIT-BIH PSG + `2` Apnea-ECG).
4. **Sertakan catatan batasan setiap eksperimen**: resolusi label berbeda antar dataset (event `1 s` UCDDB vs epoch `30 s` PSG vs menit `60 s` Apnea-ECG), filter anti-alias `resample_poly` tetap aktif pada lengan `no_filter`, dan perubahan ukuran kohort pada konfigurasi `combined`/`lodo` di Eksperimen 4.
