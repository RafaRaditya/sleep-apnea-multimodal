# HANDOFF — Sleep Apnea Multimodal

Dokumen ini untuk orang yang melanjutkan pekerjaan ini. Bukan pengganti log; ini pintu masuknya.
Ditulis 24 November 2026; diperbarui 30 November 2026 (Tahap 7g–7h).

---

## 1. Baca ini dulu, dalam urutan ini

| # | Berkas | Untuk apa | Perkiraan waktu baca |
|---|---|---|---|
| 1 | `Konteks_Penelitian_Sleep_Apnea.md` | Aturan acuan: apa yang tertulis di paper vs TBD vs hasil aktual. Ini yang mencegah kamu mengklaim hal yang tidak dikerjakan. | 25 menit |
| 2 | `paper RM (1).pdf` | Sumber primer. Bagian penting: Sec. 3.1 (4 eksperimen), 3.2 (flowchart), 3.4 (metode), 3.5 (evaluasi). | 30 menit |
| 3 | `LOG_KERJA.md` | Apa yang benar-benar dijalankan, angka aktual, alasan tiap keputusan. Bagian 3 (penjelasan tiap tahap) dan 5 (batasan) paling penting. | 45 menit |
| 4 | `reports/stage_report.html` | Tampilan visual semua tahap. Buka di browser. | 10 menit |
| 5 | `config/policy.json`, `config/model.json` | Keputusan eligibility/exclusion dan hyperparameter. | 5 menit |

**Jangan** memakai draft lama, slide, atau chat sebelumnya sebagai sumber metode. `Konteks_Penelitian_Sleep_Apnea.md` §15 mendaftar hal-hal yang sudah digantikan paper UTS.

---

## 2. Status: di mana kita berhenti

### Selesai

| Tahap | Isi | Bukti |
|---|---|---|
| 0 | Verifikasi SHA-256 dataset | `artifacts/verify/` |
| 1 | Audit record & anotasi | `artifacts/audit/` |
| 2 | Split subjek (3 seed) + windowing 10/30 s | `artifacts/splits/`, `artifacts/windows/` |
| 3 | Preprocessing, normalisasi, loader | `artifacts/signals/`, `artifacts/normalization/` |
| 4 | Pilot 4 model | `artifacts/pilot/` |
| 5 | Training penuh + freeze, 4 model × 3 seed × 2 durasi | `artifacts/train/seed{42,1337,2024}_{10,30}s/` |
| 6 | Test beku, 3 seed × 2 durasi | `artifacts/test/seed{42,1337,2024}_{10,30}s/` |
| 6b/6c | Diagnostik kalibrasi & offset per rekaman | `artifacts/calibration/`, `artifacts/offset_probe/` |
| **7a/7b** | **Eksperimen 1: agregasi multi-seed, validasi + test, 10 s** | `artifacts/aggregate/seed42-1337-2024_10s/` |
| **7c** | **Eksperimen 2: window 30 s, 3 seed, agregasi** | `artifacts/aggregate/seed42-1337-2024_30s/` |
| **7d** | **Eksperimen 3: ablation preprocessing, 30 run di T4 (sweep pertama, SALAH)** | `artifacts/ablation/seed42-1337-2024_30s/` — sudah **ditimpa** sweep yang sah |
| **7d-0** | **Perbaikan bug seed + determinisme** | `scripts/24_determinism_check.py`, `artifacts/determinism/` |
| **7d-2** | **Eksperimen 3 ulang: sah, 30 run di T4** | `artifacts/ablation/seed42-1337-2024_30s/`, diverifikasi `scripts/25_verify_ablation.py` |
| **7e** | **Eksperimen 4: single/combined/LODO, 36 checkpoint** | `artifacts/exp4/seed42-1337-2024_30s/`, `scripts/27_verify_exp4.py` PASS |
| **7f** | **Lengan ECG-only Apnea-ECG (terpisah, opsional)** | `artifacts/apnea_ecg_arm/`, verifier `scripts/31_verify_apnea_ecg_arm.py` |
| **7g** | **Efisiensi §3.5.3: params + ms/window, kedua durasi (CPU)** | `artifacts/aggregate/inference_benchmark.csv`, `efficiency_table.csv`, `scripts/37_benchmark_inference.py` |
| **7h** | **Bootstrap level subjek Eksperimen 4** | `artifacts/exp4/seed42-1337-2024_30s/exp4_bootstrap_by_seed.csv`, `scripts/35_exp4_bootstrap.py` |

### Belum dikerjakan (ini pekerjaan berikutnya)

| Pekerjaan | Status | Catatan |
|---|---|---|
| **Timing §3.5.3 di GPU** | **belum** — CPU selesai | Angka CPU ada di Tahap 7g (30 s = 4,4–4,8× per window 10 s). Jalankan `scripts/37_benchmark_inference.py --device cuda --repeats 30` di T4 sebelum mengutip latensi GPU. Jangan campur perangkat dalam satu kolom |
| **Analisis event/AHI §3.5.4** | **belum, opsional** | Butuh total sleep time dan aturan agregasi event; paper menyebutnya analisis sekunder, bukan criterion utama |
| **Memisahkan harmonisasi dari ukuran kohort** | **belum, di luar cakupan UTS** | Perlu desain kohort yang disamakan; dengan data ini `combined − single` dan `lodo − single` tetap efek konfigurasi dataset |
| **Bagian Results untuk paper** | **belum** | Paper UTS belum punya Results. Angka yang boleh masuk ada di `LOG_KERJA.md` Tahap 7a–7h; ikuti batas tafsir masing-masing |

### Persis di titik mana kita berhenti

Eksperimen 1, 2, **3**, dan **4** selesai dan sah, ditambah dua pekerjaan pelengkap: efisiensi
§3.5.3 (CPU) dan bootstrap level subjek untuk Eksperimen 4.

Eksperimen 4 dijalankan 28 November di T4 dan lulus `scripts/27_verify_exp4.py` (72 sel, 36
checkpoint, tidak ada subjek bocor, semua membawa `weights_sha256`). Hasil dan batas tafsirnya di
bagian 3b di atas serta `LOG_KERJA.md` Tahap 7e. **Angka acuannya per subjek:** LODO − single PSG
+0,055, UCDDB −0,079 (pooled memberi +0,124 / −0,044), dan arahnya mengikuti ukuran kohort
(r=+0,631), bukan transfer lintas dataset. Bootstrap 30 November menegaskan ketidakpastian tidak
bisa dipersempit dengan menambah resample: PSG hanya punya 2 subjek test (3 multiset unik).

Eksperimen 3 dijalankan ulang 28 November di T4 setelah bug seed dan non-determinisme CUDA
diperbaiki. `scripts/25_verify_ablation.py` lulus: 30 direktori run, tidak ada smoke, dan
`train_windows` per seed 38.711 / 39.294 / 38.901 — berbeda, jadi tiap seed benar-benar
memakai split sendiri.

**Hasil Eksperimen 3 yang boleh dikutip** (val AUC, selisih berpasangan vs baseline per seed):

| Model | Temuan | Klaim |
|---|---|---|
| `proposed` | `no_clip` −0,029 ± 0,002; `clip_per_record` −0,056 ± 0,018, tanda konsisten 3/3 seed | clipping tidak membantu; jangan klaim "clipping merusak" karena efeknya kecil |
| `proposed` | `no_filter` −0,195 val / −0,108 test, turun di 3/3 seed pada kedua split | filter tambahan berperan besar. Caveat: cache unfiltered tetap memakai `resample_poly`, jadi ini bukan "tanpa filter" |
| `resp_only` | `norm_per_record` +0,065, `clip_per_record` +0,059 | **belum boleh diklaim** — seluruh keunggulan dari seed 42 saja |

**Batas tafsir yang wajib ikut:** 10 dari 30 run memilih epoch 1 sebagai checkpoint terbaik,
dan `best_epoch` berkorelasi positif dengan val AUC. Jadi sebagian selisih antar arm adalah
lama training, bukan efek preprocessing. SD internal baseline 0,072 (`proposed`) dan 0,176
(`resp_only`); selisih lebih kecil dari itu tidak terbedakan dengan n = 3.

**Baseline vs Eksperimen 2:** hanya seed 2024 yang sebanding perangkatnya (sama-sama T4):
`proposed` −0,051, `resp_only` −0,010. Seed 42/1337 beda perangkat. Tidak lagi 0,23 seperti
sweep lama, jadi reproduksinya membaik tetapi tidak bit-per-bit. Itu dilaporkan sebagai batas,
bukan disembunyikan.

Keputusan yang sudah diambil: pembanding Eksperimen 3 adalah `baseline` yang dijalankan di
perangkat yang sama (T4), bukan Eksperimen 2 yang seed 42/1337-nya berjalan di CPU. Perbandingan
lintas perangkat tidak sah walaupun determinisme ditegakkan.

---

## 3. Hasil kunci yang harus kamu tahu (jangan salah mengutip)

**Eksperimen 1 (3 seed, window 10 s, mean ± SD):**

| Model | Validasi AUC | Test AUC |
|---|---|---|
| resp_only | 0,7226 ± 0,1185 | **0,7424 ± 0,0083** |
| simple_fusion | 0,6894 ± 0,0471 | 0,5767 ± 0,1231 |
| proposed | 0,6369 ± 0,0153 | 0,5548 ± 0,0299 |
| ecg_only | 0,5513 ± 0,0419 | 0,4513 ± 0,1365 |

**Eksperimen 2 (3 seed, perbandingan 10 s vs 30 s, test AUC):**

| Model | 10 s | 30 s | Perubahan |
|---|---|---|---|
| resp_only | 0,7424 ± 0,0083 | **0,7465 ± 0,0486** | +0,004 |
| simple_fusion | 0,5767 ± 0,1231 | 0,6995 ± 0,0462 | +0,123 |
| proposed | 0,5548 ± 0,0299 | 0,6777 ± 0,0551 | +0,123 |
| ecg_only | 0,4513 ± 0,1365 | 0,4269 ± 0,0948 | −0,024 |

Empat hal yang **harus** dilaporkan apa adanya:

1. **Window 30 s menolong model fusion, bukan model satu modalitas.** `proposed` naik di
   ketiga seed (+0,109 / +0,106 / +0,154); `resp_only` praktis tidak berubah; `ecg_only` turun.
2. **`proposed` tetap bukan model terbaik.** Gap ke `resp_only` menyempit dari 0,188 ke 0,069,
   tetapi `resp_only` masih tertinggi dan jauh lebih stabil. Jangan menulis "cross-attention menang".
3. **`simple_fusion` sangat tidak stabil di 10 s** (0,450 / 0,696 / 0,585) dan membaik di 30 s
   (SD 0,123 → 0,046). Satu durasi untuk model ini menyesatkan.
4. **Kalibrasi antar subjek belum beres.** `proposed` 30 s: pooled 0,678 vs mean per subjek 0,704;
   dua dari tiga bootstrap seed masih memuat 0,5.

Detail lengkap + tabel per dataset + bootstrap CI: `LOG_KERJA.md` Tahap 7a/7b/7c.

**Eksperimen 3 (ablation) — sweep pertama salah, sudah diganti yang sah.**

Sweep 30 run 25 November dibuang karena bug, bukan karena variasi run seperti dugaan awal.
`23_run_ablation.py` memuat `TRAIN_CFG` miliknya sendiri, sedangkan `train_one` membaca
`TRAIN_CFG` dari modul `15_train`; mengubah seed di salinan lokal tidak berpengaruh. Semua run
karena itu dilatih di split train **seed 42** sementara val/test-nya memakai seed yang diminta:

| seed | subjek val di train | subjek test di train |
|---|---|---|
| 42 | 0/6 | 0/6 |
| 1337 | **6/6** | **4/6** |
| 2024 | 2/6 | **4/6** |

Bukti tanpa menjalankan apa pun: `train_windows` tercatat 38.711 di ketiga seed, padahal seed 1337
punya 39.294 dan seed 2024 punya 38.901. Itu juga sebabnya val AUC `proposed` seed 1337 terlihat
0,9362.

Bug diperbaiki, ditambah guard `check_split_isolation()` dan verifier artefak
`scripts/25_verify_ablation.py`. Sweep ulang 28 November di T4 **sah**: 30 run, `train_windows`
berbeda per seed, tidak ada subjek val/test di train. Angka yang berlaku adalah dari artefak
sekarang, bukan tabel lama. Hasil dan batas tafsirnya: ringkasan di atas, rincian di
`LOG_KERJA.md` Tahap 7d-2.

Provenansinya bisa dicek sendiri: setiap `metrics_*.json` memuat `weights_sha256` dan digest
per epoch, dua field yang hanya ditulis kode hasil perbaikan. Kalau field itu tidak ada, berarti
artefaknya dari kode lama.

---

## 3b. Eksperimen 4 — hasil dan keputusan (DIJALANKAN 28 Nov 2026, T4)

**Status: selesai.** 72 sel, tetapi hanya **36 checkpoint** — `combined_PSG` ≡ `combined_UCDDB`
dan `lodo_x` ≡ `single` cerminnya. Verifier `27_verify_exp4.py` **PASS**. Angka lengkap di
`LOG_KERJA.md` Tahap 7e.

Masalah yang harus diselesaikan sebelum run: tiga konfigurasi paper (Sec. 3.1) mengubah
**komposisi kohort training**, jadi perbandingan naif mencampur "harmonisasi membantu" dengan
"kohortnya berubah". Solusinya: semua konfigurasi dinilai pada **subjek test yang sama**.

| config | dilatih pada | diuji pada |
|---|---|---|
| `single` | dataset target saja | subjek test dataset target |
| `combined` | kedua dataset | subjek test dataset target |
| `lodo` | dataset lain saja | subjek test dataset target |

Untuk tiap target (UCDDB, PSG) dan 4 model: 2 × 3 × 4 = 24 sel per seed, **72 sel** untuk 3 seed
pada 30 s. `combined` **dilatih ulang**, tidak memakai Eksperimen 2, supaya perangkatnya sama.

**Koreksi penting — justifikasi pengecualian normalisasi LODO ternyata keliru.** Artefak 28 Nov
memakai mean/std **per rekaman** di sisi test LODO, dengan alasan: kalau statistik dataset training
diterapkan ke dataset held-out, hanya 11,1% sampel respirasi UCDDB yang lolos clip ±5σ, jadi LODO
akan mengukur clipping. Angka itu benar secara aritmetika tetapi premisnya salah:
`08_dataset.py` mengindeks statistik per **dataset milik baris itu** (`self.norm[row.dataset]`),
bukan per dataset training. Diukur pada window test UCDDB seed 42, statistik yang benar-benar
dipakai memotong **0,00%** sampel (skenario lintas-dataset hipotetis: 85,06%).

Karena itu LODO **dilaporkan pada protokol beku** (`lodo_frozen`), sehingga ketiga konfigurasi
memakai satu protokol normalisasi dan `lodo − single` = efek kohort saja. Tidak perlu training
ulang: score ulang checkpoint yang sama ada di `scripts/32_exp4_norm_decomposition.py` →
`exp4_norm_decomposition.csv`. Efek normalisasi kecil dan tidak signifikan (|Δ| mean 0,0257; uji
tanda p=0,152 dan p=0,064), dan arah temuan tidak berubah. Flag `--lodo-norm` sekarang default
`frozen`; `per_record` disediakan untuk mereproduksi artefak lama.

**Batas yang tetap ada:** menambah dataset mengubah ukuran **dan** komposisi kohort. Angka acuan
adalah **per subjek**: LODO − single PSG **+0,055**, UCDDB **−0,079**; pooled memberi +0,124 dan
−0,044, hampir dua kali lipat di PSG. Arah efek mengikuti ukuran kohort: LODO menambah 14.323
window untuk PSG dan menguranginya untuk UCDDB; r=+0,631 antara Δ AUC dan Δ window training. Jadi
hasilnya bukan isolasi harmonisasi murni.

**Atribusi:** paper **tidak** menyatakan caveat kohort ini di Sec. 3.1 — Sec. 3.1 hanya memuat
konfigurasi (i)–(iii) dan variabel terkontrol. Kalimat "harmonization alone" di Sec. 2 merujuk
penelitian lain [27]. Caveat kohort berasal dari `Konteks_Penelitian_Sleep_Apnea.md` baris 81.

**Cara menjalankan:**

```powershell
# cek cepat
python scripts\26_run_exp4.py --models resp_only --seed 42 --configs single,lodo --max-epochs 1 --train-cap 400

# penuh (Colab T4, 72 run)
python scripts\26_run_exp4.py --device cuda --workers 2 --seeds 42,1337,2024 --duration 30

# setelah artefak diunduh
python scripts\27_verify_exp4.py
```

Notebook: `notebooks/colab_exp4_30s.ipynb`. Verifier `27_verify_exp4.py` memeriksa artefaknya,
bukan kodenya: 72 direktori run, `train_subjects`/`train_datasets` cocok manifest, tidak ada
subjek yang dinilai ikut terlatih, setiap run membawa `weights_sha256`, dan set test sama antar
config di dalam satu seed. Sudah diuji: PASS pada artefak sintetis yang benar, FAIL pada kohort
salah, provenance hilang, dan set test yang berbeda.

`check_isolation()` di dalam skrip menolak run yang kohortnya tidak sesuai, jadi kesalahan tipe
Eksperimen 3 tidak bisa lolos diam-diam.

---

## 3c. Lengan ECG-only Apnea-ECG (selesai 28 Nov 2026, terpisah & opsional)

**Status: terpisah dan opsional, sesuai persetujuan dosen.** Bukan bagian dari empat eksperimen
utama paper. Apnea-ECG tidak punya kanal respirasi, jadi ditolak dari jalur multimodal (audit #1),
dan dosen menyetujui jalur ECG-only terpisah. Jangan menaruh angkanya di tabel yang sama dengan
hasil multimodal.

**Hasil (6 run, T4, `ecg_only`):**

| Durasi | seed 42 | seed 1337 | seed 2024 | mean ± SD |
|---|---|---|---|---|
| 30 s | 0,5828 | 0,7823 | 0,6740 | **0,6797 ± 0,0999** |
| 10 s | 0,5801 | 0,7831 | 0,6161 | **0,6598 ± 0,1083** |

**Angka pooled itu tidak boleh dibaca sebagai performa model.** Analisis per subjek:

| seed (30 s) | pooled AUC | rata-rata per subjek | rentang LODO |
|---|---|---|---|
| 42 | 0,583 | 0,543 (8 subjek terdefinisi) | 0,475–0,795 |
| 1337 | 0,782 | **0,380** (9 subjek) | 0,745–0,837 |
| 2024 | 0,674 | 0,675 (10 subjek) | 0,618–0,777 |

Tiga hal yang harus ikut: (1) beberapa subjek test hanya punya satu kelas sehingga AUC-nya tak
terdefinisi (`c04`, `x04`, `x29`) — konsekuensi grup `c` yang kontrol sehat; (2) satu subjek bisa
menggeser pooled sangat jauh; (3) pada seed 1337 rata-rata per subjek hanya 0,380 sementara
pooled 0,782, artinya pooled mengukur pemisahan antar subjek, bukan pemisahan apnea di dalam
rekaman. Subjek paling banyak apnea (`a04`, 92% positif) justru paling buruk: AUC 0,140.

**Kesimpulan jujur:** ECG saja tidak cukup pada Apnea-ECG di bawah protokol ini. Jangan menulis
"ECG-only mencapai 0,68" tanpa menyertakan rata-rata per subjek 0,38–0,67 dan rentang LODO 0,32.

**Tiga batas yang wajib ikut:** label per menit (weak label, lebih kasar dari epoch PSG), test
hanya 10 subjek sehingga satu record bisa menopang metrik, dan **tidak sebanding** dengan tabel
multimodal.

**Cacat provenance yang ditemukan verifier dan sudah diperbaiki.** `norm_stats.json` awalnya
hanya ditulis ke direktori bersama yang tidak ikut saat hasil diunduh, dan file bersama yang
ter-commit itu sisa smoke test (hanya 2 seed, hanya 30 s). Sekarang runner menulis salinan ke
direktori run, file bersama diregenerasi lengkap (3 seed × 2 durasi), dan verifier merekonstruksi
dari manifest training bila salinan tidak ada — dilaporkan sebagai rekonstruksi.

**Data:** 70 record dasar (16 id turunan dibuang), 573,7 jam, label per menit `A`/`N`, pooled
positif 38,07%, cakupan anotasi 99,69%. Grup klinis: a=20 (62% positif), b=5 (10,8%), c=10
(0,3%, kontrol), x=35 (36,7%).

**Hanya `ecg_only`.** `proposed` dan `simple_fusion` butuh input respirasi; memberi mereka kanal
palsu akan menghasilkan angka yang tampak sebanding dengan tabel multimodal padahal bukan.
Runner menolak model itu eksplisit. Slot respirasi diisi array nol dan norm identitas, dan sudah
diuji tidak mempengaruhi logits (noise 100× pun identik).

```powershell
python scripts\28_apnea_ecg_cache.py      # sekali saja
python scripts\29_apnea_ecg_windows.py
python scripts\30_run_apnea_ecg_arm.py --device cuda --workers 2 --duration 30
python scripts\31_verify_apnea_ecg_arm.py --duration 30   # ulangi dengan --duration 10
```

Notebook: `notebooks/colab_apnea_ecg_arm.ipynb`. Bundel kecil: `--apnea-only` →
`research_cache_apnea.zip` ~736 MB, dipakai notebook bila ada.

---

## 3d. Efisiensi §3.5.3 dan bootstrap Exp 4 (30 Nov 2026)

### Efisiensi — CPU selesai, GPU belum

`16_test.py` sempat mencatat waktu per window, tetapi itu satu pass tanpa warm-up, tanpa
`torch.cuda.synchronize()`, dan sudah termasuk pemuatan sinyal. Karena window 10 s punya tiga kali
lebih banyak window per rekaman, loading membuat 10 s terlihat mahal dan rasio 30 s/10 s hanya
tampak 1,7–2,0×. Pengukuran sekarang memakai `scripts/37_benchmark_inference.py`: 512 window
validasi dimaterialisasi sekali, batch 64, 3 warm-up, 20 pass terukur, sync tiap pass, median per
seed lalu mean ± SD antar 3 checkpoint.

| model | params 10 s / 30 s | ms/window 10 s | ms/window 30 s | rasio |
|---|---|---|---|---|
| resp_only | 74,9 k / 81,3 k | 0,222 ± 0,002 | 1,058 ± 0,025 | 4,77× |
| simple_fusion | 150,7 k / 163,5 k | 0,455 ± 0,012 | 2,121 ± 0,052 | 4,66× |
| proposed | 217,6 k / 230,4 k | 0,724 ± 0,037 | 3,186 ± 0,031 | 4,40× |
| ecg_only | 75,9 k / 82,3 k | 0,225 ± 0,002 | 1,085 ± 0,031 | 4,83× |

Perangkat: CPU laptop (Intel64 Family 6 Model 140), PyTorch 2.14.1+cpu. Angka ini **bukan** klaim
real-time, tidak mencakup loading sinyal, dan harus diukur ulang di T4 sebelum dikutip untuk GPU.
Parameter 10 s sedikit lebih kecil karena positional embedding lebih pendek. Catatan: run ulang
saat laptop sibuk memberi rasio 4,4–6,2× dan SD jauh lebih besar; tabel memakai run kontensi
rendah, dan CPU timing memang sensitif terhadap beban latar.

**Cara mengukur di T4/Colab.** Upload ke `MyDrive/research/`: `research_cache.zip` yang sudah
dipakai notebook lain, `research_scripts.zip` yang baru (berisi skrip 35–37), dan
`research_checkpoints.zip` (±12 MB: `frozen.json` + 24 checkpoint). Extract ketiganya ke
`/content`, lalu:

```python
!python scripts/37_benchmark_inference.py --device cuda --repeats 30
```

Unduh `artifacts/aggregate/inference_benchmark.csv` dan `inference_benchmark_meta.json`, taruh di
laptop, lalu jalankan `python scripts\36_efficiency_table.py` **di laptop** — skrip itu butuh
`test_per_seed.csv` dari agregasi yang tidak ada di cache Colab. `resolve_recorded()` sekarang
menormalkan backslash Windows, jadi `frozen.json` lokal bisa dibuka di Linux.

### Bootstrap Eksperimen 4

2.000 resample level subjek, protokol beku, checkpoint sama (hanya skor ulang). Batasnya adalah unit
test, bukan jumlah resample: PSG 2 subjek → **3 multiset unik**, UCDDB 4 subjek → **35**. Rata-rata
12 sel (4 model × 3 seed), per subjek: PSG single 0,574, combined 0,572, LODO 0,629 (rentang batas
0,314–0,802); UCDDB single 0,702, combined 0,691, LODO 0,623 (0,339–0,878). Arah temuan Tahap 7e
tidak berubah; jangan menyajikan interval PSG sebagai estimasi presisi.

---

## 4. Aturan yang tidak boleh dilanggar

1. **Test dibaca sekali per seed.** Threshold dan checkpoint dibekukan di `frozen.json`
   **sebelum** test disentuh. Jangan tuning setelah melihat test.
2. **Split di level subjek.** Tidak boleh ada window dari subjek yang sama di dua split.
3. **Statistik normalisasi hanya dari training.** Bukan dari val/test.
4. **Jangan mengarang angka.** Kalau belum dijalankan, tulis "belum".
5. **Jangan menambah dataset, modalitas, baseline, atau loss utama** tanpa arahan lingkup.
   SHHS/MESA/OSASUD/SpO₂ bukan bagian eksperimen utama paper UTS.
6. **Bedakan RENCANA vs HASIL.** Paper UTS belum punya Results; semua angka kita adalah
   eksekusi kelompok, dan hanya boleh diklaim sebatas yang terukur.

---

## 5. Cara menjalankan

Semua skrip di `scripts/`, dijalankan dari root proyek, Python 3.12.

**CPU (default, laptop):** tidak ada argumen tambahan, `--device auto` akan memilih CPU.

```powershell
# Training penuh (per seed, per durasi)
python scripts\15_train.py --models proposed,simple_fusion,ecg_only,resp_only --seed 42 --duration 30

# Test prediksi dengan model beku (setelah training selesai)
python scripts\16_test.py --seed 42 --duration 30

# Agregasi antar seed (butuh semua seed selesai)
python scripts\19_aggregate.py --seeds 42,1337,2024 --duration 30
python scripts\20_aggregate_test.py --seeds 42,1337,2024 --duration 30

# Render ulang laporan HTML
python scripts\10_report.py
```

**GPU (Colab):** dua notebook tersedia.

| Notebook | Untuk | Zip yang dibutuhkan |
|---|---|---|
| `notebooks/colab_train_30s.ipynb` | training seed 2024 30 s (sudah selesai) | 400 MB |
| `notebooks/colab_ablation_30s.ipynb` | Eksperimen 3, 5 arm ablation | **786 MB** (butuh `signals_unfiltered/`) |

Zip dibuat oleh `python scripts\21_make_cache_zip.py`, berisi scripts + config + kedua cache
sinyal + manifest window + norm stats. Dataset mentah tidak perlu di Colab.

**Penting: zip di disk bisa lebih tua daripada kode.** `research_cache.zip` yang ada dibuat
25 November, sebelum perbaikan bug seed, jadi `15_train.py` di dalamnya masih versi lama dan
`24_determinism_check.py` belum ada. Ada dua cara memperbarui:

```powershell
# A. bangun ulang semuanya (~786 MB, upload ulang penuh)
python scripts\21_make_cache_zip.py

# B. hanya kode (~0,1 MB), cache sinyal tidak perlu di-upload ulang
python scripts\21_make_cache_zip.py --scripts-only --out research_scripts.zip
```

Untuk B: upload `research_scripts.zip` ke `MyDrive/research/`, lalu jalankan cell
"refresh code only" di notebook setelah cell extract. Cell itu juga mencetak provenance
(`shared TRAIN_CFG: True`, `has split guard: True`) sebagai bukti kode yang benar sudah aktif.

**Urutan cell notebook `colab_ablation_30s.ipynb`:** GPU check → mount & extract → refresh code
(opsional) → cek keselarasan cache → **cek determinisme** → smoke 2 seed → run penuh → salin
hasil. Cek determinisme sengaja ditaruh setelah extract (pernah salah urutan dan pasti gagal)
dan sebelum run penuh, karena kalau CUDA tidak deterministik angka ablation tidak bisa
ditafsirkan.

**Smoke bukan hasil, dan tidak ikut tersalin.** Cell smoke menulis ke
`artifacts/ablation/smoke` (1 epoch, cap 512 window). Cell salin sekarang hanya menyalin
`seed42-1337-2024_30s/`, jadi Drive tidak lagi menerima folder smoke. Sebelumnya cell itu
menyalin seluruh `artifacts/ablation/`, dan itu sebabnya smoke bisa muncul di unduhan.

**Setelah unduh, jalankan verifier sebelum membaca angka:**

```powershell
python scripts\25_verify_ablation.py
```

Skrip ini memeriksa artefaknya, bukan niat kodenya: 30 direktori run tanpa tambahan,
`train_windows` per seed cocok dengan manifest (38.711 / 39.294 / 38.901), tidak ada subjek
val/test di dalam train seed itu, tidak ada run ter-cap, dan tidak ada folder smoke. Keluar
dengan kode 1 dan menyebutkan penyebabnya bila ada yang gagal. Skrip ini juga mencetak tabel
`baseline` vs Eksperimen 2 per seed, sudah dianotasi baris mana yang sebanding perangkatnya.
Sudah diuji: PASS pada sweep sintetis yang benar, FAIL pada sweep lama dan pada sweep yang
diberi folder smoke.

**Eksperimen 3 (ablation) — jalankan ulang, kode sudah diperbaiki:**

```powershell
# buktikan determinisme dulu (di Colab T4, karena lokal tidak punya CUDA)
python scripts\24_determinism_check.py --model proposed --duration 30 --epochs 2 --cap 2048 --device cuda --workers 0

# lokal, cepat (1 seed, subset kecil) untuk cek konfigurasi
python scripts\23_run_ablation.py --seeds 42 --models resp_only --duration 30 --max-epochs 1 --train-cap 512 --val-only

# penuh (Colab, ±80 menit di T4)
python scripts\23_run_ablation.py --seeds 42,1337,2024 --models proposed,resp_only --duration 30 --device cuda --workers 2
```

Lima arm: `baseline`, `no_clip`, `clip_per_record`, `norm_per_record`, `no_filter`
(definisi di `scripts/23_ablation.py`). Cache unfiltered dibuat oleh
`scripts/22_make_unfiltered_cache.py`; sudah diverifikasi 0 mismatch panjang sampel di 39
record, jadi keselarasan window terjaga.

**Batasan yang wajib ikut pada arm `no_filter`:** cache unfiltered tetap memakai
`resample_poly`, dan anti-alias itu sendiri adalah low-pass (ECG ~50 Hz, respirasi ~12.5 Hz).
Jadi arm ini berarti "tanpa filter tambahan", bukan "tanpa filter sama sekali".

**Resume:** kalau sesi Colab terputus, jalankan perintah yang sama lagi. Skrip membaca
`resume_<model>.pt` di direktori output dan melanjutkan dari epoch terakhir yang selesai,
termasuk state optimizer dan posisi learning-rate scheduler.

**Catatan perangkat:** hasil GPU bisa berbeda tipis dari CPU karena urutan operasi
floating-point. Catat di log seed mana yang jalan di perangkat apa.

**Fakta mesin (laptop):** CPU 8 core, RAM bebas ~2 GB. Sinyal di-stream dari cache, bukan
dimuat semua. Satu `ecg_only` pernah 13.939 s/epoch karena mesin di-suspend — itu anomali,
bukan pola. Jalankan `python scripts\keep_awake.py` untuk menahan Modern Standby selama
training panjang di laptop.

---

## 6. Biaya komputasi terukur (bukan tebakan)

Benchmark nyata, `ms/window` training:

| Model | 10 s | 30 s | rasio |
|---|---|---|---|
| proposed | 6,0 | 33,2 | 5,5× |
| simple_fusion | 4,2 | 21,4 | 5,1× |
| resp_only | 2,2 | 10,7 | 4,9× |
| ecg_only | 2,2 | 10,9 | 5,0× |

Jumlah train window 30 s per seed ≈ 38.700 (10 s ≈ 116.500).
Proyeksi epoch 30 s: proposed ±22 menit, simple_fusion ±14, resp_only/ecg_only ±7.

Total 3 seed × 4 model 30 s: **±15 jam (epoch sama seperti 10 s) sampai ±30 jam (worst case)**.
Total 10 s yang sudah selesai: ±11 jam.

---

## 7. Keputusan yang masih terbuka

| # | Pertanyaan | Kenapa penting |
|---|---|---|
| 1 | ~~Berapa seed untuk 30 s~~ | **Terjawab** — 3 seed, 4 model, selesai (Tahap 7c) |
| 2 | ~~Apakah preprocessing diperbaiki dulu~~ | **Terjawab** — ablation dijalankan dua kali; sweep 28 Nov sah dan `baseline` mereproduksi Exp 2 dalam batas noise |
| 3 | ~~Kohort pembanding untuk Eksperimen 4~~ | **Terjawab** — semua config dinilai pada subjek test yang sama; hasil di Tahap 7e. Yang **belum** terjawab: memisahkan efek harmonisasi dari ukuran kohort, dan itu tidak bisa dengan data ini |
| 4 | Apakah ablation pakai arsitektur `proposed` saja atau juga baseline | **Terjawab** — `proposed` + `resp_only` dipakai |
| 5 | Durasi mana yang jadi konfigurasi utama untuk Eksperimen 3 dan 4 | **Terjawab** — 30 s, karena 10 s meremehkan model fusion |
| 6 | ~~Determinisme training~~ | **Terjawab** — `set_determinism()` + SDPA dipaksa ke backend `math` + RNG state di resume. CPU identik sampai hash bobot; CUDA sudah diperbaiki dan dipakai di sweep 28 Nov |
| 7 | Pembanding Eksperimen 3 | **Terjawab** — `baseline` di perangkat yang sama (T4). Eksperimen 2 seed 42/1337 berjalan di CPU, jadi perbandingan lintas perangkat tidak sah |
| 8 | Perangkat untuk timing §3.5.3 | **Sebagian** — CPU selesai (Tahap 7g); T4 belum diukur dan wajib dijalankan sebelum mengutip latensi GPU |
| 9 | Apakah analisis event/AHI dikerjakan | **Belum, opsional** — butuh total sleep time dan aturan agregasi; paper menempatkannya sebagai analisis sekunder |

**Rekomendasi saya (sudah dijalankan semua, 28 Nov–30 Nov):** sweep ulang Exp 3 dan Exp 4 selesai
di T4 dan lulus verifier masing-masing; efisiensi CPU dan bootstrap Exp 4 juga selesai. Yang
tersisa hanyalah pengukuran GPU §3.5.3 dan keputusan penulisan:

1. Angka acuan Eksperimen 4 adalah **per subjek** (PSG +0,055, UCDDB −0,079), bukan pooled
   (+0,124 / −0,044). Pooled menopang efek hampir dua kali lipat; lihat jebakan #3 di bawah.
2. Jangan klaim harmonisasi membantu. Arah efek mengikuti ukuran kohort (r=+0,631), dan uji tanda
   seed-level tidak signifikan (p=0,250).
3. Kalau butuh pemisahan yang benar antara harmonisasi dan ukuran kohort, itu perlu desain baru
   (misalnya menyamakan ukuran kohort antar config). Belum dikerjakan dan di luar cakupan UTS.

Catatan: `cache_size=8` di loader ablation sudah diperbaiki menjadi 64, jadi run ulang akan
jauh lebih cepat (sebelumnya 112 detik/epoch di GPU, seharusnya 14–24 detik).

---

## 8. Jebakan yang sudah pernah menggigit

1. **Klaim clipping 0,1% itu salah.** Setelah dihitung ulang di 39 record: rata-rata 1,16% (ECG)
   dan 0,69% (respirasi) ter-clip, ekor sampai 10,4% di `slp02b`. Sudah dikoreksi di log #6.
2. **`slp41` tidak punya window positif.** Ia hilang dari semua tabel AUC karena AUC tidak
   terdefinisi, padahal skor rata-ratanya paling tinggi di validasi. Subjek satu-kelas harus
   selalu dicek terpisah.
3. **Pooled AUC menipu.** Selalu laporkan pooled **dan** per subjek. Untuk `proposed` selisihnya
   0,12–0,21 poin.
4. **PSG validasi hanya 2 subjek**, salah satunya tanpa kasus positif. Angka PSG tidak stabil.
5. **Label PSG kasar**: epoch 30 s diwariskan ke window 10 s. Ini label noise, bukan bug.
6. **Jangan pakai z-score per rekaman sebagai hasil utama.** Itu dipilih setelah melihat test dan
   merugikan validasi (0,644 → 0,601).
7. **Konfigurasi yang di-import bisa punya salinan sendiri.** `23_run_ablation.py` memuat
   `model.json` jadi `TRAIN_CFG` miliknya sendiri, sementara `train_one` membaca `TRAIN_CFG` dari
   `15_train`. Setiap perubahan seed di salinan lokal tidak berpengaruh, dan sweep pertama
   dilatih di satu split saja. Sekarang modul ablation memakai objek milik `15_train`, dan
   `check_split_isolation()` gagal keras bila jumlah window atau subjek tidak cocok dengan seed.
   Kalau menambah skrip baru, pakai `import_module("15_train").TRAIN_CFG`, jangan memuat ulang JSON.
8. **Beda perangkat membuat angka tidak sebanding.** Seed 42/1337 Eksperimen 2 berjalan di CPU,
   seed 2024 dan seluruh ablation di T4. Urutan operasi floating-point GPU berbeda, jadi
   pembanding harus di perangkat yang sama.
9. **Timing dari pass test bukan benchmark.** Tanpa warm-up/sync dan dengan loading ikut terhitung,
   rasio 30 s/10 s terlihat 1,7–2,0× padahal komputasi murninya 4,4–4,8×. Window 10 s punya tiga
   kali lebih banyak window per rekaman, jadi loading justru membebani angka 10 s. Pakai
   `scripts/37_benchmark_inference.py`, jangan `inference_ms_per_window` dari `16_test.py`.

---

## 9. Peta berkas singkat

```
Konteks_Penelitian_Sleep_Apnea.md   aturan acuan (rencana vs hasil)
LOG_KERJA.md                        log lengkap per tahap + angka aktual
paper RM (1).pdf                    paper UTS
config/                             policy.json (eligibility), model.json (hyperparameter)
scripts/                            01..37, satu skrip per tahap/analisis
artifacts/                          semua keluaran: audit, splits, windows, signals,
                                    normalization, pilot, train, test, calibration,
                                    offset_probe, aggregate, ablation, exp4, apnea_ecg_arm
artifacts/aggregate/inference_benchmark.csv   timing §3.5.3 (protokol + perangkat)
artifacts/aggregate/efficiency_table.csv      params + ms/window, 10 s vs 30 s
artifacts/exp4/.../exp4_bootstrap_by_seed.csv bootstrap Exp 4 per sel
reports/stage_report.html           tampilan visual semua tahap
dataset-rm/, ucddb/, slpdb/, apnea-ecg/   data mentah
```

---

## 10. Kalau kamu hanya punya 15 menit

Baca `LOG_KERJA.md` bagian **1** (ringkasan satu halaman), **5** (batasan), **Tahap 7b** (hasil
multi-seed), lalu **Tahap 7e–7h** (Eksperimen 4, Apnea-ECG, efisiensi, bootstrap). Buka
`reports/stage_report.html` Stage 7–7h. Itu sudah cukup untuk tahu posisi dan hasil utamanya.
Setelah itu baru baca aturan acuan sebelum mengubah apa pun.
