# Visualisasi pola cuaca Bandung dengan Relative Position Matrix

Studi ini memakai Relative Position Matrix (RPM) deterministik untuk membaca pola pada 35.064 pengamatan per jam Open-Meteo tahun 2022–2025. Data mewakili satu titik grid di sekitar Bandung dalam zona waktu WIB. Tujuannya eksplorasi pola harian, musiman, dan kejadian pada tujuh variabel kontinu.

## Hasil utama

- Pada rata-rata suhu DJF dan JJA, selisih baku absolut sekitar **0.03** pada jarak 24 jam, dibanding **1.60–1.66** pada 12 jam. [Profil grup](output/rpm/group_profiles.csv)
- Rata-rata rentang suhu mencapai **13.27 °C** pada 75 jendela kering dan **9.62 °C** pada 654 jendela basah. Status basah mengikuti ambang presipitasi Tahap 5. [Profil grup](output/rpm/group_profiles.csv)
- Pearson suhu–kelembapan sebesar **−0.858** pada seluruh jam dan **−0.672** setelah pengurangan rerata menurut bulan dan jam. [Korelasi](output/rpm/cross_variable_correlations.csv)
- Rasio jarak antargrup terhadap dalam grup menurut jam mulai mencapai **3.573** untuk RPM dan **1.507** untuk rekurensi simetris. Untuk musim kalender, kedua rasio mendekati satu. Jendela bergeser bertumpang tindih. [Jarak Euclidean](output/rpm/similarity_distances.csv)

## Protokol

1. Tahap 1–5 mengaudit, membersihkan, dan merangkum data mentah. Pemeriksa EDA berjalan sebelum analisis RPM.
2. Tahap 6 membentuk jendela nonoverlap menurut tahun. Ada **364 / 183 / 182** jendela 48 jam untuk 2022–2023, 2024, dan 2025, serta skala mingguan dan tahunan. Tahun disejajarkan pada 365 rerata harian dengan mengeluarkan 29 Februari dari citra tahunan.
3. Untuk tiap variabel dan jendela, RPM menerapkan z-score, Piecewise Aggregation Approximation (PAA), dan selisih bertanda antara waktu pembanding dan referensi. Mode `paper` membentangkan nilai tiap citra ke 0–255. Mode `shared` memakai skala warna simetris tetap per variabel pada seluruh jendela dan skala. Satuan baku mempertahankan perbandingan kontras relatif.
4. Pemilihan k memakai galat PAA 2022–2024. Syaratnya RMSE gabungan ≤ 0.50 pada setiap variabel nonkonstan. **k=1** memberi citra 48 × 48. Presipitasi sudah mencapai RMSE **0.554** pada k=2. Hasil 2025 hanya dilaporkan. Citra mingguan menggunakan blok enam jam dan citra tahunan blok tujuh hari. Perataan pada kedua skala itu dapat meredam lonjakan hujan singkat.
5. Tahap 7 membandingkan rerata menurut bulan, musim kalender, dan status hujan menurut ambang Tahap 5. Analisis menautkan peristiwa ke data asli dan mengukur kemiripan citra suhu terhadap rekurensi simetris. Semua hasil merupakan ringkasan deskriptif.

Metode RPM mengikuti Chen dan Shi, Sec. 3.2, dan jarak citra mengikuti Pers. 7. [Makalah rujukan](references/RPMCNN.pdf)

## Reproduksi

Di PowerShell, gunakan lingkungan proyek dengan paket dalam `requirements.txt`. Jalur utama berjalan menggunakan CSV lokal. Pembangun PDF memerlukan font Times New Roman di `C:/Windows/Fonts`.

```powershell
.\.venv\Scripts\python.exe src/run_all.py --with-rpm
```

Untuk membangun ulang bagian RPM setelah Tahap 1–5 sukses, atau memeriksa artefak yang sudah dibangun:

```powershell
.\.venv\Scripts\python.exe src/stage6_rpm_visualization.py
.\.venv\Scripts\python.exe src/stage7_rpm_insight.py
.\.venv\Scripts\python.exe src/build_ieee_report.py
.\.venv\Scripts\python.exe src/verify_rpm_results.py
```

Tambahkan `--exploratory-grouping` pada perintah dengan `--with-rpm` atau pada Tahap 7 untuk menyertakan K-Means dan PCA. Opsi ini mati secara bawaan. Labelnya adalah ringkasan algoritmis dan tidak menetapkan kelas cuaca alami.

## Struktur hasil

| Lokasi | Isi |
| --- | --- |
| `data/raw/`, `data/processed/` | Input Open-Meteo dan dataset bersih |
| `src/stage1_validation.py`–`stage5_patterns.py`, `src/verify_results.py` | Audit, EDA, preprocessing, analisis pola, dan pemeriksaan EDA |
| `src/rpm.py`, `src/stage6_rpm_visualization.py` | Transformasi RPM, pemilihan k, dan keluaran tensor |
| `src/stage7_rpm_insight.py` | Galeri, profil, jarak citra, dan hubungan dengan kandidat kejadian |
| `output/rpm/` | Tensor 48 jam, indeks jendela, protokol, tabel bukti, dan manifest |
| `output/rpm/168h/`, `output/rpm/year/` | Tensor mingguan dan tahunan |
| `output/rpm/figures/` | Gambar PNG 300 dpi, terdaftar di [manifest](output/rpm/figure_manifest.json) |
| `src/build_ieee_report.py`, `src/verify_rpm_results.py` | Pembuatan dan verifikasi laporan serta hasil RPM |
| `reports/`, `output/report_preview/` | [Panduan dan temuan](reports/09_rpm_insight.md), [laporan IEEE](reports/13524022_13524063_Visualisasi_RPM_IEEE_Format.pdf), dan pratinjau halaman |
| `legacy_cnn/` dan tag `cnn-version` | Skrip dan hasil alur lama. Transformasi langsung mendukung tujuan eksplorasi visual proyek. |

Setiap baris `window_metadata.csv` merujuk indeks `window_id` pada tensor untuk `scale` yang sama. Kolom `constant_window_*` menandai variabel konstan di setiap jendela. Jumlahnya tersedia di `rpm_protocol.json`.
