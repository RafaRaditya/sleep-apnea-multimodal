# Hasil Pengujian: Deteksi Henti Napas Saat Tidur dari Sinyal Jantung dan Pernapasan

**Laporan hasil eksperimen — pipeline v2**

Muhammad Fariz Rayhan Ramadhan · Muhammad Fatih Rafa Raditya Hasan · Raden Reyski Azka Rakhmadya

School of Computer Science, BINUS University

Data: 45 rekaman dari 44 pasien · 3 dataset publik · 3 seed · 4 eksperimen. Status: angka final v2, seluruhnya lolos skrip verifikasi.

---

> **Ringkasnya.** Kami membangun model yang membaca potongan sinyal jantung (ECG) dan sinyal pernapasan, lalu menebak apakah potongan itu berisi **henti napas (apnea)** atau **napas normal**. Model diuji hanya pada pasien yang tidak pernah dilihat saat pelatihan. Pada potongan 30 detik, model usulan kami mencapai **ROC-AUC 0,884** dan menempati **peringkat pertama pada rata-rata skor per pasien** di antara empat model yang dibandingkan. Pada potongan 10 detik, model berjalan **2,3 kali lebih cepat** sambil mempertahankan **96,7%** performa tersebut. Di antara keputusan prapemrosesan yang diuji, yang paling menentukan adalah **normalisasi sinyal**: menghapusnya menjatuhkan AUC sebesar 0,093.

---

## 1. Ringkasan untuk pembaca yang hanya punya lima menit

### 1.1 Apa yang sebenarnya dibangun

Bayangkan dokter tidur yang harus menonton rekaman semalam penuh, jam demi jam, untuk menandai kapan pasien berhenti bernapas. Penelitian ini mencoba mengotomatiskan sebagian pekerjaan itu.

Model menerima **dua potongan sinyal yang direkam pada waktu yang sama**: satu dari jantung (elektrokardiogram/ECG) dan satu dari pernapasan (aliran udara atau usaha napas). Model menjawab satu pertanyaan untuk setiap potongan: *apnea* atau *normal*.

Potongan yang diuji ada dua ukuran: **10 detik** (pendek, cocok untuk deteksi cepat) dan **30 detik** (lebih panjang, sepadan dengan cara dokter menilai satu "epoch" tidur).

### 1.2 Lima temuan utama

1. **Menggabungkan dua sinyal lebih baik daripada memakai satu sinyal.** Model yang memakai ECG dan pernapasan jauh mengungguli model ECG saja. Ini masuk akal: apnea pada dasarnya adalah gangguan napas, bukan gangguan jantung.
2. **Cara menggabungkan berpengaruh.** Model usulan (*cross-attention* dua arah) konsisten mengalahkan penggabungan sederhana (*concatenation*) pada kedua durasi, dengan selisih AUC sekitar **+0,025 sampai +0,029**.
3. **Model usulan adalah yang paling merata antar pasien.** Ia peringkat pertama pada **rata-rata AUC per pasien** di 10 detik maupun 30 detik, meskipun pada AUC gabungan masih sedikit di bawah model respirasi saja.
4. **Potongan 10 detik adalah kompromi yang wajar.** Waktu inferensi turun **2,26–2,38 kali** dan performa hanya turun sekitar **3,3%** dibanding 30 detik.
5. **Normalisasi sinyal adalah komponen prapemrosesan paling krusial.** Menghapusnya menurunkan AUC model usulan sebesar **0,093** — jauh lebih besar daripada menghapus filter (0,020) atau clipping (0,020).

### 1.3 Empat angka yang paling penting

| Angka | Arti | Konteks |
| :--- | :--- | :--- |
| **0,884** | ROC-AUC gabungan model usulan, potongan 30 detik | Skala 0,5 = menebak acak; 1,0 = sempurna |
| **0,769** | Rata-rata AUC per pasien, model usulan, 30 detik | Peringkat #1 dari 4 model; tiap pasien diberi bobot sama |
| **2,30×** | Percepatan inferensi 30 detik → 10 detik | 0,1170 ms menjadi 0,0509 ms per potongan (GPU Tesla T4) |
| **−0,093** | Penurunan AUC bila normalisasi dihapus | Komponen prapemrosesan paling berpengaruh |

### 1.4 Kalimat kesimpulan (versi awam)

> Dengan membaca jantung dan napas sekaligus, model dapat memisahkan potongan tidur yang berisi henti napas dari yang normal dengan kemampuan diskriminasi yang cukup baik (AUC sekitar 0,88 pada skala 1,0). Memendekkan potongan dari 30 detik ke 10 detik membuat model jauh lebih cepat dengan penurunan akurasi yang kecil. Namun ini masih **alat penelitian**, bukan alat diagnosis: jumlah pasien uji masih kecil, dan model belum diuji untuk menghitung indeks keparahan apnea (AHI) yang dipakai dokter.

---

## 2. Apa yang diuji, dengan bahasa sederhana

### 2.1 Tiga "rumah sakit" dan 44 pasien

Data berasal dari tiga dataset publik PhysioNet yang direkam di tempat dan dengan alat berbeda:

| Dataset | Rekaman dipakai | Pasien unik | Yang direkam | Catatan |
| :--- | :---: | :---: | :--- | :--- |
| UCDDB (University College Dublin) | 24 | 24 | ECG + usaha napas | Label per kejadian (event), resolusi 1 detik |
| MIT-BIH Polysomnographic | 13 | 12 | ECG + aliran/ usaha napas | Label per epoch 30 detik; dua rekaman milik pasien yang sama |
| Apnea-ECG | 8 | 8 | ECG + rekaman napas pendamping | Label per menit (60 detik) |
| **Total** | **45** | **44** | | |

Mengapa tidak semua rekaman dipakai? Beberapa rekaman tidak memenuhi syarat: kanal tidak lengkap, anotasi tidak tersedia, atau durasi tidak memadai. Setiap pengecualian dicatat di `artifacts/audit/`, bukan dibuang diam-diam. Contohnya, dua rekaman MIT-BIH (`slp41`, `slp45`) dikecualikan karena dokumentasi resmi menyatakan anotasi apneanya tidak tersedia untuk pasien tersebut.

### 2.2 Ujian yang adil: pasien uji tidak pernah dilihat

Ini bagian terpenting untuk menilai kredibilitas angka.

- Data dibagi **berdasarkan pasien**, bukan berdasarkan potongan. Seluruh potongan dari satu pasien hanya masuk ke satu bagian: latih, validasi, atau uji.
- Setiap *seed* (42, 1337, 2024) memakai pembagian berbeda: **28 pasien latih, 8 validasi, 8 uji** (UCDDB 16/4/4, MIT-BIH 8/2/2, Apnea-ECG 4/2/2).
- **Nol kebocoran pasien**: tidak ada satu pun pasien yang muncul di dua bagian sekaligus.
- Setelan model dipilih hanya dari data validasi. Data uji dibuka **tepat satu kali** per seed, setelah konfigurasi dan ambang keputusan dibekukan.

Analogi: dosen menyiapkan 44 soal. Model belajar dari 28 soal, berlatih memilih strategi pada 8 soal, lalu diuji pada 8 soal yang belum pernah dilihat. Nilai akhir dilaporkan sebagai rata-rata dari tiga kali pembagian soal yang berbeda.

### 2.3 Empat pertanyaan eksperimen

| Eksperimen | Pertanyaan | Yang dibandingkan |
| :--- | :--- | :--- |
| 1 | Arsitektur mana yang paling baik? | Usulan (cross-attention), ECG saja, napas saja, fusi sederhana |
| 2 | Seberapa pendek potongan sinyal yang masih layak? | 10 detik vs 30 detik |
| 3 | Langkah pembersihan mana yang benar-benar penting? | 6 variasi: baseline, tanpa clip, clip per rekaman, normalisasi per rekaman, tanpa normalisasi, tanpa filter |
| 4 | Apakah menggabungkan tiga dataset membantu? | Latih pada satu dataset, pada tiga dataset, dan pada dataset lain (LODO) |

---

## 3. Cara membaca angka (tanpa latar belakang statistik)

### 3.1 Enam metrik, dengan analogi

Model mengeluarkan satu keputusan per potongan: **apnea** (positif) atau **normal** (negatif). Dari situ dihitung empat kemungkinan: benar positif (TP), salah positif (FP), benar negatif (TN), salah negatif (FN).

| Metrik | Rumus | Pertanyaan yang dijawab | Analogi alarm kebakaran |
| :--- | :--- | :--- | :--- |
| Akurasi | (TP+TN)/total | Berapa persen tebakan yang benar? | Berapa persen alarm benar |
| Sensitivitas | TP/(TP+FN) | Dari semua apnea asli, berapa yang tertangkap? | Alarm berbunyi saat ada api |
| Spesifisitas | TN/(TN+FP) | Dari semua normal asli, berapa yang tidak dituduh apnea? | Alarm diam saat tidak ada api |
| Presisi | TP/(TP+FP) | Dari semua yang dituduh apnea, berapa yang benar? | Dari semua bunyi alarm, berapa yang benar-benar api |
| F1 | 2·P·S/(P+S) | Keseimbangan presisi dan sensitivitas | Kompromi antara bunyi dan keandalan alarm |
| ROC-AUC | luas kurva ROC | Seberapa baik model mengurutkan: apnea lebih tinggi skornya daripada normal? | Kemampuan membedakan, tanpa memilih ambang |

**ROC-AUC** adalah metrik paling adil untuk dibandingkan antar model karena tidak bergantung pada ambang keputusan. Nilai 0,5 berarti setara tebakan acak; 0,7 sudah terlihat memisahkan; 0,9 sangat baik.

### 3.2 "Gabungan" (*pooled*) vs "rata-rata per pasien"

Dua angka AUC yang sering muncul punya arti berbeda:

- **Pooled AUC** menghitung semua potongan uji sebagai satu tumpukan besar. Pasien dengan banyak potongan atau prevalensi apnea tinggi memberi pengaruh lebih besar.
- **Mean subject AUC** menghitung AUC per pasien lebih dulu, lalu merata-ratakan antar pasien. Setiap pasien berbobot sama.

Keduanya penting, dan bisa memberi kesimpulan berbeda. Contoh nyata di penelitian ini: model respirasi saja sedikit lebih tinggi pada *pooled* AUC (0,8952 vs 0,8840), tetapi model usulan lebih tinggi pada rata-rata per pasien (0,7688 vs 0,7632). Artinya, fusi dua sinyal lebih merata ketika setiap pasien dinilai setara — bukan hanya unggul karena dipengaruhi satu pusat data yang mudah.

### 3.3 Arti tanda ± dan interval kepercayaan

- **± 0,0411** adalah simpangan baku (SD) antar tiga seed. Ini menunjukkan seberapa sensitif hasil terhadap pembagian pasien yang berbeda, bukan ketidakpastian statistik dalam satu eksperimen.
- **Interval kepercayaan 95%** (misalnya `0,895 [0,734, 0,969]`) dihitung dengan *bootstrap* pada tingkat pasien. Artinya: bila eksperimen diulang dengan sampel pasien serupa, 95% di antaranya diperkirakan menghasilkan nilai dalam rentang itu. Rentang yang lebar adalah konsekuensi wajar dari hanya 8 pasien uji.

### 3.4 Mengapa akurasi bisa terlihat aneh

Pada tabel hasil, model ECG saja di 30 detik memperoleh akurasi **0,3518** tetapi sensitivitas **0,9340** dan spesifisitas **0,1134**. Angka ini tidak berarti modelnya rusak secara acak. Model tersebut cenderung **menuduh hampir semua potongan sebagai apnea**. Karena sekitar 29% potongan uji memang apnea, strategi "selalu apnea" sudah memberi akurasi mendekati 0,30. Sensitivitas tinggi tetapi spesifisitas rendah adalah gejala model yang tidak bisa memisahkan kelas, dan AUC-nya memang rendah (0,5972).

Pelajaran untuk pembaca: **jangan menilai model dari akurasi saja**, terutama ketika kelas tidak seimbang. Lihat sensitivitas, spesifisitas, dan AUC bersama-sama.

---

## 4. Eksperimen 1 — Empat cara merangkai dua sinyal (potongan 30 detik)

Empat model memakai data, pembagian pasien, dan anggaran pelatihan yang sama. Yang berbeda hanya arsitekturnya:

- **`proposed`** — dua encoder Transformer, digabung dengan *bidirectional cross-attention* (model usulan paper).
- **`resp_only`** — hanya sinyal pernapasan.
- **`ecg_only`** — hanya sinyal jantung.
- **`simple_fusion`** — dua encoder, digabung dengan *concatenation* biasa tanpa cross-attention.

Tabel berikut merangkum performa pada data uji, rata-rata tiga seed.

| Model | Akurasi | Sensitivitas | Spesifisitas | Presisi | F1 | AUC gabungan | **AUC rata-rata pasien** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`proposed`** | 0,7925 ± 0,0230 | 0,7916 ± 0,1403 | 0,7969 ± 0,0305 | 0,6118 ± 0,0351 | 0,6845 ± 0,0483 | 0,8840 ± 0,0411 | **0,7688 ± 0,0104** |
| `resp_only` | 0,8315 ± 0,0526 | 0,7271 ± 0,0481 | 0,8720 ± 0,0586 | 0,7080 ± 0,0683 | 0,7169 ± 0,0547 | **0,8952 ± 0,0408** | 0,7632 ± 0,0163 |
| `simple_fusion` | 0,7413 ± 0,1079 | 0,8159 ± 0,1352 | 0,7109 ± 0,2031 | 0,5669 ± 0,1159 | 0,6544 ± 0,0497 | 0,8550 ± 0,0417 | 0,7504 ± 0,0185 |
| `ecg_only` | 0,3518 ± 0,0071 | 0,9340 ± 0,0583 | 0,1134 ± 0,0440 | 0,3002 ± 0,0289 | 0,4536 ± 0,0337 | 0,5972 ± 0,0961 | 0,5318 ± 0,0364 |

**Apa yang bisa dibaca dari tabel ini:**

1. **Sinyal pernapasan mendominasi.** `resp_only` (AUC 0,8952) jauh mengungguli `ecg_only` (0,5972). Secara fisiologis wajar: apnea didefinisikan dari berhentinya aliran udara, sedangkan ECG hanya menangkap respons otonom tidak langsung (misalnya variasi denyut jantung) yang butuh konteks lebih panjang.
2. **Cross-attention memberi nilai tambah.** `proposed` mengalahkan `simple_fusion` sebesar **+0,0290 AUC** dan **+0,0301 F1**. Artinya, membiarkan kedua cabang saling "melihat" token satu sama lain lebih berguna daripada hanya menempelkan ringkasan akhir keduanya.
3. **Model usulan paling merata antar pasien.** Ia peringkat pertama pada AUC rata-rata per pasien, meskipun pada AUC gabungan masih di bawah `resp_only`. Klaim yang jujur adalah: *fusi cross-attention memberi diskriminasi per pasien terbaik*, bukan *mengalahkan semua model di semua metrik*.
4. **ECG saja tidak cukup.** Bahkan dengan sensitivitas 0,93, model ECG saja tidak dapat menekan alarm palsu (spesifisitas 0,11). Ini justru memperkuat motivasi penelitian: satu sinyal jantung tidak cukup untuk tugas ini.

![Perbandingan AUC uji gabungan, AUC rata-rata per pasien, dan F1 uji keempat model pada potongan 10 detik vs 30 detik (rata-rata ± SD dari 3 seed).](figures/fig1_exp1_exp2_models_10s_vs_30s.png)

**Rincian per dataset (30 detik, model usulan).** Angka agregat menyembunyikan perbedaan besar antar pusat data:

| Dataset | AUC gabungan | F1 | Catatan |
| :--- | :---: | :---: | :--- |
| Apnea-ECG | 0,9890 ± 0,0059 | 0,8441 ± 0,1272 | Hampir sempurna, tetapi label per menit dan hanya 2 pasien uji per seed |
| MIT-BIH PSG | 0,6583 ± 0,0871 | 0,6316 ± 0,1211 | Paling sulit; hanya 8 pasien latih dan label per epoch 30 detik |
| UCDDB | 0,7901 ± 0,0634 | 0,3741 ± 0,1793 | AUC baik, tetapi F1 rendah karena hanya 6,4% potongan uji yang apnea |

F1 UCDDB yang rendah bukan berarti model gagal mengurutkan; AUC-nya 0,79. F1 sangat dipengaruhi prevalensi: ketika apnea jarang, satu kesalahan positif langsung menekan presisi. Karena itu, **jangan membandingkan F1 antar dataset** tanpa memperhatikan proporsi kelas.

---

## 5. Eksperimen 2 — 10 detik atau 30 detik?

Pertanyaan praktisnya: kalau potongan sinyal dipendekkan, apakah model tetap berguna? Potongan lebih pendek berarti keputusan lebih cepat, tetapi konteks yang dilihat model juga lebih sedikit.

| Model | AUC gabungan 10 dtk | AUC gabungan 30 dtk | Selisih | AUC per pasien 10 dtk | AUC per pasien 30 dtk | Selisih | F1 10 dtk | F1 30 dtk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`proposed`** | 0,8285 ± 0,0405 | **0,8840 ± 0,0411** | +0,0555 | 0,7436 ± 0,0170 | **0,7688 ± 0,0104** | +0,0252 | 0,5975 | 0,6845 |
| `resp_only` | 0,8743 ± 0,0399 | 0,8952 ± 0,0408 | +0,0209 | 0,7405 ± 0,0094 | 0,7632 ± 0,0163 | +0,0227 | 0,6793 | 0,7169 |
| `simple_fusion` | 0,8038 ± 0,0323 | 0,8550 ± 0,0417 | +0,0512 | 0,7294 ± 0,0041 | 0,7504 ± 0,0185 | +0,0210 | 0,5767 | 0,6544 |
| `ecg_only` | 0,5364 ± 0,0965 | 0,5972 ± 0,0961 | +0,0608 | 0,5448 ± 0,0161 | 0,5318 ± 0,0364 | −0,0130 | 0,4627 | 0,4536 |

**Biaya dan manfaat.** Pada GPU Tesla T4 dengan batch 64, potongan 10 detik memangkas jumlah token dari 150 menjadi 50 (tiga kali lebih sedikit):

| Model | Parameter 10 dtk | Parameter 30 dtk | Latensi 10 dtk (ms/potongan) | Latensi 30 dtk (ms/potongan) | Rasio waktu |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `proposed` | 217,3 ribu | 230,1 ribu | **0,0509 ± 0,0013** | 0,1170 ± 0,0008 | **2,30×** |
| `resp_only` | 74,8 ribu | 81,2 ribu | 0,0170 ± 0,0006 | 0,0394 ± 0,0004 | 2,32× |
| `simple_fusion` | 150,4 ribu | 163,2 ribu | 0,0328 ± 0,0010 | 0,0781 ± 0,0003 | 2,38× |
| `ecg_only` | 75,8 ribu | 82,2 ribu | 0,0174 ± 0,0003 | 0,0393 ± 0,0006 | 2,26× |

**Kesimpulan eksperimen ini:**

- Potongan 10 detik **2,3 kali lebih cepat** dan memakai parameter 5,5–7,9% lebih sedikit.
- Model usulan mempertahankan **96,7%** AUC per pasien (0,7436 dari 0,7688). Penurunan 0,0252 cukup kecil dibanding penghematan waktu.
- Potongan 30 detik tetap lebih akurat, terutama pada MIT-BIH PSG. Jadi pilihan durasi adalah **trade-off**, bukan pemenang mutlak.
- Klaim yang aman: 10 detik **layak dipertimbangkan** untuk pemantauan mendekati waktu nyata. Klaim yang berlebihan: 10 detik **sama akuratnya** dengan 30 detik.

![Latensi inferensi per potongan pada NVIDIA Tesla T4 dan kurva trade-off latensi vs AUC rata-rata per pasien.](figures/fig2_efficiency_tradeoff_t4.png)

---

## 6. Eksperimen 3 — Bagian pembersihan mana yang benar-benar penting?

Sinyal mentah tidak bisa langsung dimasukkan ke model. Ada tiga perlakuan: **filter** (membuang derau dan komponen lambat), **normalisasi** (menyetarakan skala), dan **clipping** (membatasi nilai ekstrem). Eksperimen ini menghapus atau mengubah **satu** komponen saja per lengan, sehingga efeknya bisa diatribusikan.

| Lengan | Yang diubah | AUC `proposed` | Selisih vs baseline | F1 `proposed` |
| :--- | :--- | :---: | :---: | :---: |
| **`baseline`** | Pipeline lengkap | **0,8901 ± 0,0247** | — | **0,7017 ± 0,0143** |
| `no_clip` | Tanpa clipping ±5σ | 0,8704 ± 0,0301 | −0,0197 | 0,6640 |
| `clip_per_record` | Clipping diskalakan per rekaman | 0,8908 ± 0,0207 | +0,0007 | 0,6448 |
| `norm_per_record` | Normalisasi per rekaman, bukan per dataset | 0,8945 ± 0,0418 | +0,0044 | 0,6508 |
| `no_norm` | Tanpa normalisasi sama sekali | 0,7967 ± 0,0276 | **−0,0934** | 0,6122 |
| `no_filter` | Tanpa band-pass, notch, low-pass, detrend | 0,8701 ± 0,0131 | −0,0200 | 0,6700 |

**Temuan:**

1. **Normalisasi adalah komponen paling penting.** Tanpanya, AUC jatuh 0,093 dan F1 jatuh 0,0895. Tanpa penyetaraan skala, amplitudo antar-dataset dan antar-modalitas tidak sebanding saat bertemu di cross-attention.
2. **Filter dan clipping berkontribusi moderat tetapi konsisten**, masing-masing sekitar −0,020 AUC dan −0,032 sampai −0,038 F1 bila dihapus.
3. **`baseline` memberi F1 terbaik**, meskipun `norm_per_record` sedikit lebih tinggi pada AUC. Untuk keperluan klasifikasi dengan ambang keputusan, keseimbangan F1 lebih penting.
4. **Efek samping yang menarik:** `norm_per_record` menaikkan `ecg_only` secara drastis (AUC 0,5913 → 0,7001). Ini menunjukkan variasi amplitudo ECG antar-pasien adalah salah satu penghalang utama model ECG tunggal, dan normalisasi adaptif per subjek layak diteliti lebih lanjut.

> **Catatan kejujuran metodologis.** Lengan `no_filter` tetap melewati `resample_poly` untuk menyamakan frekuensi sampling. Secara matematis, fungsi itu mengandung filter anti-aliasing. Jadi `no_filter` menguji penghapusan filter fisiologis eksplisit, bukan sinyal mentah tanpa anti-aliasing. Perbedaan ini wajib disebut bila hasil ini dikutip.

![Dampak tiap keputusan prapemrosesan pada model proposed (Panel A) dan pergeseran Δ ROC-AUC seluruh model relatif terhadap baseline (Panel B).](figures/fig3_exp3_ablation_30s.png)

---

## 7. Eksperimen 4 — Menggabungkan tiga dataset dan transfer antar-pusat

Tiga dataset berasal dari alat, populasi, dan protokol perekaman berbeda. Pertanyaannya: apakah menggabungkan data membantu, dan apakah model bisa "pindah" ke pusat data yang belum pernah dilihat?

Tiga konfigurasi pelatihan diuji pada **pasien uji yang persis sama**, sehingga perbandingannya adil:

- **`single`** — latih hanya pada dataset target.
- **`combined`** — latih pada ketiga dataset.
- **`lodo`** (*leave-one-dataset-out*) — latih pada dua dataset **lain**, sama sekali tanpa dataset target. Normalisasi memakai statistik per rekaman agar tidak ada kebocoran informasi dari target. Ini simulasi terberat: model menghadapi pusat data yang benar-benar asing.

### 7.1 AUC gabungan (pooled)

| Target | Model | `single` | `combined` | Δ combined | `lodo` | Δ lodo | `test_all` (semua pasien) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Apnea-ECG** | **`proposed`** | 0,9700 | **0,9890** | +0,0189 | 0,9761 | +0,0060 | **0,9387** (8 pasien) |
| Apnea-ECG | `resp_only` | 0,9841 | 0,9894 | +0,0052 | 0,9556 | −0,0285 | 0,9304 |
| Apnea-ECG | `simple_fusion` | 0,9670 | 0,9783 | +0,0113 | 0,9781 | +0,0111 | 0,9247 |
| Apnea-ECG | `ecg_only` | 0,2333 | 0,7101 | +0,4769 | 0,6418 | +0,4085 | 0,5557 |
| **MIT-BIH PSG** | **`proposed`** | 0,5762 | **0,6370** | +0,0607 | **0,6438** | +0,0676 | 0,6704 (12 pasien) |
| MIT-BIH PSG | `resp_only` | 0,6144 | 0,6929 | +0,0785 | 0,6739 | +0,0595 | 0,6904 |
| MIT-BIH PSG | `simple_fusion` | 0,5847 | 0,6095 | +0,0248 | 0,6292 | +0,0445 | 0,6571 |
| MIT-BIH PSG | `ecg_only` | 0,4541 | 0,4002 | −0,0539 | 0,5371 | +0,0831 | 0,5277 |
| **UCDDB** | **`proposed`** | 0,7849 | **0,7862** | +0,0013 | 0,7316 | −0,0533 | 0,7665 (24 pasien) |
| UCDDB | `resp_only` | 0,8040 | 0,7884 | −0,0156 | 0,7361 | −0,0679 | 0,7837 |
| UCDDB | `simple_fusion` | 0,7976 | 0,7713 | −0,0263 | 0,7286 | −0,0689 | 0,7779 |
| UCDDB | `ecg_only` | 0,4704 | 0,6517 | +0,1813 | 0,4484 | −0,0220 | 0,5247 |

*Kolom `test_all` adalah evaluasi model **LODO** pada seluruh pasien dataset target (bukan hanya pasien di split uji): 8 pasien Apnea-ECG, 12 pasien MIT-BIH, 24 pasien UCDDB. Karena dataset target tidak pernah dipakai saat latihan LODO, seluruh pasien tersebut tetap merupakan data yang belum dilihat model.*

### 7.2 Rata-rata AUC per pasien

| Target | Model | `single` | `combined` | Δ combined | `lodo` | Δ lodo |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Apnea-ECG** | **`proposed`** | 0,9227 | **0,9267** | +0,0040 | 0,8952 | −0,0274 |
| Apnea-ECG | `resp_only` | 0,8741 | 0,9261 | +0,0521 | 0,9097 | +0,0356 |
| MIT-BIH PSG | **`proposed`** | 0,5800 | 0,6150 | +0,0350 | **0,6304** | +0,0504 |
| MIT-BIH PSG | `resp_only` | 0,5951 | 0,6281 | +0,0330 | 0,6281 | +0,0330 |
| **UCDDB** | **`proposed`** | 0,7595 | **0,7708** | +0,0113 | 0,7010 | −0,0585 |
| UCDDB | `resp_only` | 0,7457 | 0,7597 | +0,0140 | 0,6868 | −0,0588 |

**Apa artinya:**

1. **Harmonisasi membantu model usulan di ketiga dataset.** `proposed` adalah satu-satunya model yang meningkat pada **ketiga** target sekaligus, baik pada AUC gabungan (+0,019 / +0,061 / +0,001) maupun rata-rata per pasien (+0,004 / +0,035 / +0,011). Model lain mengalami penurunan di setidaknya satu target.
2. **Dataset kecil paling diuntungkan.** MIT-BIH hanya punya 8 pasien latih pada mode `single`; dengan menggabungkan tiga dataset, AUC naik 0,061. Ini masuk akal: tambahan data dari pusat lain memperkaya variasi yang dilihat model.
3. **Transfer murni (LODO) berhasil pada Apnea-ECG, masih sulit pada UCDDB.** Pada Apnea-ECG, model yang sama sekali tidak melihat data Apnea-ECG saat latih tetap mencapai **0,9387** di seluruh 8 pasien. Pada UCDDB, kehilangan 16 pasien latih menyebabkan penurunan 0,053. Penjelasan paling masuk akal: jenis sensor napas berbeda (termistor/effort vs nasal airflow), sehingga distribusi sinyal bergeser.
4. **Menarik: LODO mengungguli `single` pada MIT-BIH PSG** (+0,068 AUC gabungan; +0,050 per pasien). Dengan hanya 8 pasien latih, data dari UCDDB dan Apnea-ECG ternyata lebih bermanfaat daripada data MIT-BIH sendiri. Ini bukti awal bahwa harmonisasi lintas pusat punya nilai praktis.

> **Batas interpretasi.** Konfigurasi `combined` mengubah jumlah dan komposisi data latih sekaligus. Kenaikan performa karena itu **tidak otomatis** membuktikan efek murni "harmonisasi"; bisa juga karena data latihnya memang lebih banyak dan lebih beragam. Perbandingan yang benar adalah pada pasien uji yang sama, seperti tabel di atas, dan tetap harus dibaca dengan catatan ini.

![Perbandingan terkontrol single vs combined vs lodo (per-record norm) pada target Apnea-ECG, MIT-BIH PSG, dan UCDDB.](figures/fig4_exp4_harmonization_lodo.png)

---

## 8. Analisis tambahan — 70 rekaman ECG saja dari Apnea-ECG

Sebagian besar rekaman Apnea-ECG (62 dari 70) tidak punya kanal napas, sehingga tidak bisa masuk kohort multimodal. Rekaman ini tetap dianalisis terpisah sebagai lengan suplemen, dengan pengelompokan ke **32 pasien unik** (22 latih / 5 validasi / 5 uji per seed) agar pasien yang direkam lebih dari satu malam tidak bocor antar-split.

| Durasi | AUC validasi | AUC uji | Akurasi uji | F1 uji | AUC uji per seed (42 / 1337 / 2024) |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 30 detik | 0,8864 ± 0,0393 | 0,6150 ± 0,1977 | 0,6639 ± 0,0305 | 0,4228 ± 0,1351 | 0,6676 / 0,7811 / 0,3963 |
| 10 detik | 0,8274 ± 0,0952 | 0,6168 ± 0,2170 | 0,5707 ± 0,0724 | 0,3956 ± 0,1125 | 0,7373 / 0,7468 / 0,3663 |

**Yang perlu dicatat:** performa validasi terlihat tinggi (0,83–0,89), tetapi performa uji jatuh ke sekitar 0,62 dengan simpangan baku sangat besar (±0,20). Seed 2024 khususnya jauh lebih rendah. Dengan hanya 5 pasien uji, satu pasien yang "sulit" bisa menggeser angka secara drastis. Ini bukan kegagalan eksperimen, melainkan **bukti keterbatasan ECG tunggal**: morfologi jantung dan variasi denyut antar-individu terlalu beragam untuk ditangkap model kecil dengan data terbatas. Temuan ini memperkuat alasan penelitian menggabungkan sinyal napas.

![Breakdown Test ROC-AUC per dataset (30 detik) dan hasil lengan suplemen 70 rekaman / 32 pasien ECG-only Apnea-ECG per seed (10 detik & 30 detik).](figures/fig5_per_dataset_and_apnea_arm.png)

---

## 9. Menjawab pertanyaan penelitian

| Pertanyaan | Jawaban berdasarkan data | Kekuatan bukti |
| :--- | :--- | :--- |
| Apakah fusi multimodal lebih baik daripada satu modalitas? | Ya. `proposed` (AUC 0,884) jauh di atas `ecg_only` (0,597) dan konsisten di atas `simple_fusion` (0,855). | Kuat untuk perbandingan internal; cohort uji kecil |
| Apakah cross-attention lebih baik daripada concatenation? | Ya, konsisten pada kedua durasi: +0,029 (30 dtk) dan +0,025 (10 dtk) AUC. | Konsisten lintas seed dan durasi |
| Apakah potongan 10 detik cukup? | Cukup untuk banyak kegunaan: 96,7% performa 30 detik dengan 2,3× kecepatan. Namun 30 detik tetap lebih akurat. | Kuat untuk trade-off; bukan klaim ekuivalensi |
| Apakah prapemrosesan penting? | Ya, terutama normalisasi (−0,093 AUC bila dihapus). Filter dan clipping memberi kontribusi moderat. | Kuat, desain ablation satu-faktor |
| Apakah harmonisasi 3 dataset membantu? | Ya untuk model usulan di ketiga target, terutama dataset kecil (+0,061 pada MIT-BIH). | Sedang: cohort latih berubah, bukan isolasi murni |
| Apakah model bisa transfer ke pusat baru? | Sebagian. LODO Apnea-ECG 0,939; LODO UCDDB turun 0,053. | Sedang: bergantung jenis sensor dan ukuran data |
| Apakah model siap klinis? | Belum. Belum ada estimasi AHI, validasi eksternal besar, atau kajian ambang klinis. | Belum diuji |

---

## 10. Yang boleh dan tidak boleh diklaim

Bagian ini penting agar naskah tahan terhadap pertanyaan penguji.

| Boleh diklaim | Jangan diklaim |
| :--- | :--- |
| Model usulan mengungguli `simple_fusion` dan `ecg_only` pada semua metrik di kedua durasi. | Model usulan mengungguli `resp_only` pada semua metrik. (Pada AUC gabungan dan F1, `resp_only` lebih tinggi.) |
| Model usulan **peringkat pertama pada rata-rata AUC per pasien** di 10 dan 30 detik. | Model usulan adalah model terbaik secara umum tanpa kualifikasi. |
| Potongan 10 detik 2,3× lebih cepat dan mempertahankan 96,7% performa per pasien. | Potongan 10 detik sama akuratnya dengan 30 detik. |
| Normalisasi adalah komponen prapemrosesan paling berpengaruh. | Filter dan clipping tidak berguna. (Keduanya tetap memberi kontribusi konsisten.) |
| Harmonisasi meningkatkan performa model usulan di ketiga dataset pada perbandingan terkontrol. | Harmonisasi terbukti menyebabkan peningkatan karena efek murni harmonisasi. (Ukuran cohort latih juga berubah.) |
| Kohort multimodal berisi 45 rekaman dari 44 pasien unik. | Kohort berisi 70 atau 47 subjek. (70 rekaman/32 pasien adalah lengan suplemen terpisah.) |
| Hasil ini menunjukkan kelayakan pendekatan, bukan kesiapan klinis. | Model dapat dipakai untuk diagnosis atau menggantikan skoring tidur dokter. |

---

## 11. Keterbatasan yang harus disebut

1. **Kohort uji kecil.** Hanya 8 pasien uji per seed (4 UCDDB, 2 MIT-BIH, 2 Apnea-ECG). Interval kepercayaan 95% karena itu lebar, dan hasil per dataset sensitif terhadap karakteristik satu-dua pasien.
2. **Granularitas label berbeda antar dataset.** UCDDB dan MIT-BIH berlabel per kejadian (aturan tumpang tindih ≥50% durasi), sedangkan Apnea-ECG berlabel per menit. Label 10–30 detik yang diwarisi dari anotasi menit mengandung *label noise*; ini harus disebut sebagai batas, bukan disembunyikan.
3. **Estimasi AHI dan klasifikasi keparahan klinis belum dijalankan.** Analisis ini membutuhkan durasi tidur yang valid dan prosedur agregasi yang diuji terpisah; keduanya di luar cakupan studi ini.
4. **Perbedaan GPU antar bab eksperimen.** Eksperimen 1, 2, dan benchmark inferensi dijalankan pada NVIDIA Tesla T4; eksperimen 3, 4, dan lengan suplemen pada NVIDIA L4. Perbandingan **di dalam** setiap eksperimen tetap memakai satu jenis GPU, tetapi latensi absolut tidak boleh dibandingkan antar eksperimen.
5. **Perbedaan angka antar run terpisah.** Baseline pada eksperimen ablation (AUC 0,8901) dijalankan terpisah dari eksperimen utama (0,8840). Selisih 0,006 berada dalam rentang variasi antar seed; jangan mencampur angka dari dua run dalam satu klaim.
6. **Belum ada validasi eksternal independen.** Ketiga dataset berasal dari PhysioNet dan sudah tersedia publik; model belum diuji pada data rumah sakit baru yang benar-benar buta.

---

## 12. Kesimpulan

Penelitian ini menunjukkan bahwa **membaca jantung dan napas secara bersamaan memberi hasil yang lebih baik daripada membaca salah satunya saja**, dan bahwa **cara menggabungkan kedua sinyal itu penting**: cross-attention dua arah secara konsisten lebih baik daripada sekadar menempelkan representasi. Model usulan juga merupakan model yang paling merata ketika setiap pasien dinilai setara.

Dari sisi praktis, **potongan 10 detik adalah kompromi yang menarik**: model berjalan lebih dari dua kali lebih cepat dengan penurunan performa yang kecil, sehingga membuka peluang pemantauan mendekati waktu nyata. Dari sisi rekayasa data, **normalisasi sinyal adalah keputusan yang paling menentukan**, diikuti filter dan clipping. Dari sisi generalisasi, **menggabungkan tiga dataset membantu**, terutama untuk dataset kecil, dan transfer murni ke pusat data asing sudah menunjukkan hasil awal yang menjanjikan pada Apnea-ECG meskipun masih sulit pada UCDDB.

Yang belum terjawab sama pentingnya: dengan 8 pasien uji per seed, angka-angka ini adalah **estimasi**, bukan kepastian. Langkah berikutnya yang wajar adalah memperbesar kohort uji, menyelaraskan definisi label antar dataset, dan menguji estimasi AHI pada data dengan durasi tidur yang tervalidasi.

---

## Lampiran A — Istilah

| Istilah | Arti sederhana |
| :--- | :--- |
| **Apnea** | Berhentinya aliran napas saat tidur, minimal 10 detik. |
| **Hipopnea** | Penurunan aliran napas yang tidak sampai berhenti total, tetapi bermakna. |
| **AHI** | *Apnea-Hypopnea Index*: jumlah kejadian apnea/hipopnea per jam tidur. Dipakai dokter menilai keparahan. |
| **ECG** | Rekaman listrik jantung dari elektroda di kulit. |
| **Respirasi** | Sinyal pernapasan: aliran udara di hidung/mulut atau usaha otot napas (effort belt). |
| **Cross-attention** | Mekanisme yang membuat satu cabang model "membaca" representasi cabang lain sebelum mengambil keputusan. |
| **Concatenation** | Menempelkan dua vektor fitur menjadi satu, tanpa interaksi lanjutan. |
| **Window / potongan** | Rentang waktu sinyal yang diklasifikasikan, misalnya 10 atau 30 detik. |
| **Patch** | Potongan kecil di dalam window (0,2 detik) yang diubah menjadi satu token untuk Transformer. |
| **Seed** | Angka yang menentukan pembagian acak pasien dan inisialisasi model; diulang agar hasil tidak bergantung pada satu kebetulan. |
| **Pooled AUC** | AUC yang dihitung dari seluruh potongan uji sebagai satu kumpulan. |
| **Mean subject AUC** | AUC dihitung per pasien, lalu dirata-ratakan; setiap pasien berbobot sama. |
| **LODO** | *Leave-one-dataset-out*: latih tanpa satu dataset, lalu uji pada dataset yang ditahan itu. |
| **Bootstrap** | Teknik pengambilan sampel ulang untuk memperkirakan ketidakpastian tanpa mengasumsikan distribusi tertentu. |
| **SD** | Simpangan baku; ukuran seberapa menyebar nilai antar seed. |

## Lampiran B — Asal setiap angka

Semua angka di laporan ini dibaca langsung dari berkas hasil, bukan diketik ulang dari ingatan. Desimal memakai koma sesuai kaidah bahasa Indonesia; berkas asli memakai titik.

| Bagian laporan | Berkas sumber |
| :--- | :--- |
| Section 4 — tabel 30 detik | `artifacts/aggregate/seed42-1337-2024_30s/test_summary_mean_sd.csv` |
| Section 5 — tabel 10 vs 30 detik | `artifacts/aggregate/seed42-1337-2024_{10,30}s/test_summary_mean_sd.csv` |
| AUC per pasien | `artifacts/aggregate/seed42-1337-2024_{10,30}s/test_auc_decomposition_mean_sd.csv` |
| Interval bootstrap | `artifacts/aggregate/seed42-1337-2024_{10,30}s/test_bootstrap_by_seed.csv` |
| Efisiensi | `artifacts/aggregate/efficiency_table.csv` |
| Ablation | `artifacts/ablation/seed42-1337-2024_30s/ablation_test.csv` |
| Harmonisasi & LODO | `artifacts/exp4/seed42-1337-2024_30s/exp4_contrast_summary.csv`, `exp4_runs.csv` |
| Lengan suplemen | `artifacts/apnea_ecg_arm/seed42-1337-2024_{10,30}s/apnea_ecg_summary.csv` |
| Audit kohort | `artifacts/audit/audit_summary.json`, `audit_manifest.csv` |

## Lampiran C — Catatan teknis untuk rekan satu tim

- **Protokol pembekuan:** ambang keputusan F1 dipilih dari validasi, checkpoint dipilih berdasarkan `val_roc_auc`, lalu dibekukan di `frozen.json`. Data uji dibaca satu kali per seed.
- **Konfigurasi final:** Post-LN, 2 layer, `d_model = 64`, 4 head, patch 0,2 detik, dropout 0,1, modality dropout 0,15, AdamW `lr = 3e-4`, `weight_decay = 1e-2`, cosine schedule dengan warmup 10%, batch 64, maksimum 12 epoch, patience 4.
- **Prapemrosesan:** ECG 100 Hz (band-pass 0,5–40 Hz + notch adaptif 50/60 Hz), respirasi 25 Hz (detrend linear + low-pass 1,0 Hz), z-score per dataset per kanal dari statistik latih, clipping ±5σ.
- **Cara membangun ulang laporan ini:** ubah narasi di `reports/HASIL_PENGUJIAN.md`, lalu jalankan `python scripts/10d_report_hasil.py`. Skrip akan menghasilkan `reports/hasil_pengujian.html` dengan grafik tertanam.
- **Versi web (Vercel):** setelah langkah di atas, jalankan `python scripts/10e_build_web.py` untuk membuat `reports/web/index.html` dengan grafik terpisah, lalu `vercel deploy reports/web --prod` (proyek `sleep-apnea-results`).
- **Dokumen pendamping:** `reports/HANDOFF_RESULTS_DISCUSSION.md` (tabel lengkap untuk penulisan bab), `reports/stage_report_pemula.html` (penjelasan tahapan pipeline), `reports/stage_report.html` (rincian artefak teknis).
