# Visualisasi Pola Time-Series Cuaca Bandung Menggunakan Relative Position Matrix

Ishak Palentino Napitupulu (13524022) dan Marcel Luther Sitorus (13524063)

Sistem Cerdas TF4018, Institut Teknologi Bandung, 2026

Abstrak—Studi ini menggunakan Relative Position Matrix (RPM) untuk membaca pola cuaca Bandung pada 35.064 observasi per jam Open-Meteo sepanjang 2022–2025. Transformasi selisih berarah dua waktu memperlihatkan pengulangan suhu harian, keterkaitan suhu–kelembapan, dan perubahan di sekitar kandidat kejadian. Perbandingan jarak dengan rekurensi simetris menunjukkan bahwa hasil bergantung pada definisi grup. Analisis mendeskripsikan satu titik grid.

Kata kunci—Relative Position Matrix, cuaca Bandung, visualisasi, deret waktu.

## I. DATA DAN TUJUAN

Data grid Open-Meteo [2] mencakup tujuh variabel cuaca kontinu dalam zona Asia/Jakarta (WIB). Titik respons berjarak 1.698 km dari koordinat yang diminta. Audit, statistik, korelasi, dan kandidat nilai ekstrem berasal dari Tahap 1–5. RPM digunakan untuk mengeksplorasi keteraturan waktu dengan transformasi deterministik.

## II. METODE TRANSFORMASI

Mengikuti Chen dan Shi [1], setiap jendela dibakukan dengan mengurangi rerata dan membagi simpangan baku (1). PAA mengambil rerata segmen k, termasuk sisa segmen terakhir (2). Untuk baris i dan kolom j, RPM menghitung M(i,j) = x(j) − x(i) (3). Diagonal bernilai nol dan M(i,j) = −M(j,i). Mode paper memetakan nilai tiap gambar ke 0–255 (4). Mode shared menggunakan satu batas simetris per variabel yang dihitung dari seluruh jendela tiga skala. Satuan baku membandingkan selisih di dalam jendela. Besaran °C dan mm tersedia melalui metadata.

Warna gelap berarti nilai pembanding di bawah waktu referensi, dan warna terang berarti di atas. Blok seragam menunjukkan perubahan kecil, pita berulang menunjukkan kemungkinan siklus, dan baris atau kolom tajam menunjukkan perubahan mendadak. Jendela konstan menghasilkan bidang abu-abu tengah dalam mode paper dan selisih nol dalam mode shared.

**TABEL I. JUMLAH JENDELA KONSTAN**

| Variabel | 48 jam | 168 jam | Tahunan |
| --- | --- | --- | --- |
| Suhu | 0 | 0 | 0 |
| Kelembapan | 0 | 0 | 0 |
| Titik embun | 0 | 0 | 0 |
| Presipitasi | 75 | 0 | 0 |
| Tekanan muka laut | 0 | 0 | 0 |
| Tutupan awan | 10 | 0 | 0 |
| Kecepatan angin | 0 | 0 | 0 |

### A. Cakupan jendela dan pemilihan PAA

Jendela utama nonoverlap tidak melintasi tahun. Jumlahnya 364 untuk 2022–2023, 183 untuk 2024, dan 182 untuk 2025. Skala mingguan memuat 208 jendela dengan PAA 6 jam. Skala tahunan memuat 4 citra. Tiap tahun diringkas menjadi 365 hari dengan mengeluarkan 29 Februari dan menggunakan segmen PAA 7 hari. Bulan dan musim kalender mengikuti stempel waktu awal jendela.

Faktor dipilih dengan membandingkan deret baku dan PAA yang diperpanjang kembali ke resolusi asal. Dipilih k terbesar dengan RMSE gabungan setiap variabel nonkonstan ≤ 0.50 pada 2022–2024. Hasilnya k=1. Pada k=2, presipitasi sudah melampaui batas (0.554). Nilai 2025 dilaporkan sesudah pemilihan k.

**TABEL II. GALAT TERBESAR ANTARVARIABEL**

| k | Sisi (px) | 2022–2024 | 2025 |
| --- | --- | --- | --- |
| 1 | 48 | 0.000 | 0.000 |
| 2 | 24 | 0.554 | 0.550 |
| 3 | 16 | 0.688 | 0.664 |
| 4 | 12 | 0.740 | 0.736 |
| 6 | 8 | 0.806 | 0.794 |

### B. Pembanding gambar

Jarak L2 antara piksel yang dinormalisasi mengikuti (7) [1]. Sampel acak menampung 12 citra suhu per grup dengan benih 42. Pembanding adalah rekurensi simetris terdahulu. Bulan, musim, dan status hujan memakai jendela utama. Jendela bergeser dengan tanggal jangkar yang sama membedakan jam mulai. Pada jendela utama, seluruh awal berada di tengah malam WIB. Jam basah didefinisikan sebagai presipitasi > 0 mm. Jendela kering memiliki total 0 mm.

## III. HASIL DAN PEMBAHASAN

### A. Siklus harian serta jendela basah dan kering

Pada citra suhu rata-rata dalam DJF, rerata absolut selisih baku pada 24 jam sebesar 0.03, dibanding 1.60 pada 12 jam. Pada JJA, kedua nilai itu 0.03 dan 1.66. Ini sesuai dengan pengulangan harian pada rerata. Perataan dapat mengaburkan peristiwa individual.

Rerata rentang suhu jendela kering adalah 13.27 °C (75 jendela), dan pada jendela basah 9.62 °C (654 jendela). Kelompok didasarkan pada ada-tidaknya hujan. Panel selisih memakai batas warna variabel yang sama.

![Gbr. 1. Rata-rata RPM Suhu menurut musim kalender dan status hujan (shared). Panel basah − kering memakai batas warna yang sama.](../output/rpm/figures/groups_temperature_2m.png)

Gbr. 1. Rata-rata RPM Suhu menurut musim kalender dan status hujan (shared). Panel basah − kering memakai batas warna yang sama.

### B. Hubungan serempak antarvariabel

Pada contoh yang ditampilkan, suhu dan kelembapan memiliki Pearson -0.837. Untuk seluruh seri nilainya -0.858 dan pada residual bulan–jam -0.672. Korelasi suhu–awan seluruh jam adalah -0.046. Satu contoh membantu membaca pola lokal. Skala warna antarvariabel dapat berbeda.

![Gbr. 2. Suhu, kelembapan, dan tutupan awan pada waktu yang sama (shared, skala tetap per variabel).](../output/rpm/figures/cross_variable.png)

Gbr. 2. Suhu, kelembapan, dan tutupan awan pada waktu yang sama (shared, skala tetap per variabel).

### C. Tanda perubahan dan kemiripan

Contoh naik dan turun memiliki selisih blok akhir terhadap awal +3.50 dan -2.50 °C. RPM membalik tanda ketika deret dicerminkan. Perbedaan piksel rekurensi terhadap citra cermin mencapai 3e-07 pada skala 0–1.

**TABEL III. RASIO L2 ANTARGRUP / DALAM GRUP**

| Grup | RPM paper | Rekurensi |
| --- | --- | --- |
| Bulan | 1.084 | 1.059 |
| Musim kalender | 1.000 | 1.006 |
| Basah/kering | 1.190 | 1.123 |
| Jam mulai (geser) | 3.573 | 1.507 |

Rasio musiman mendekati satu pada kedua citra. Perbedaan terbesar terlihat pada grup jam mulai. Rasio membandingkan jarak dalam representasi yang sama dan membantu membaca pengelompokan dengan ukuran gambar berbeda. Jendela jam mulai dapat tumpang tindih. Perbandingan ini deskriptif.

![Gbr. 3. Rata-rata jarak Euclidean citra suhu (RPM paper dan rekurensi), dibagi akar jumlah piksel untuk grafik.](../output/rpm/figures/similarity_groups.png)

Gbr. 3. Rata-rata jarak Euclidean citra suhu (RPM paper dan rekurensi), dibagi akar jumlah piksel untuk grafik.

### D. Kandidat anomali dan hujan

Kandidat anomali suhu pada 2025-08-14 10:00 WIB memiliki z termodifikasi -6.34. Langkah terbesar di sekitar segmennya setidaknya sebesar 92.8% langkah suhu. Pada 2023-05-04 total hujan 67.1 mm. Langkah di sekitar jam puncaknya setidaknya sebesar 95.7% langkah hujan. Tanda pada RPM menghubungkan waktu kejadian dengan baris dan kolom terkait.

![Gbr. 4. Kandidat anomali suhu dan jam puncak di hari hujan teratas yang tercakup (shared). Garis menandai segmen kejadian pada kedua sumbu RPM.](../output/rpm/figures/event_rpm.png)

Gbr. 4. Kandidat anomali suhu dan jam puncak di hari hujan teratas yang tercakup (shared). Garis menandai segmen kejadian pada kedua sumbu RPM.

## IV. KETERBATASAN DAN KESIMPULAN

Normalisasi per jendela menghilangkan level absolut. PAA meratakan lonjakan pendek pada skala yang memakai k>1, terutama hujan. Satu titik grid dan periode empat tahun membatasi generalisasi. RPM menampilkan arah perubahan dan pola harian secara deterministik. Tabel jarak menunjukkan batas pemisahan deskriptif menurut label cuaca dan kalender.

## DAFTAR PUSTAKA

[1] W. Chen dan K. Shi, “A deep learning framework for time series classification using Relative Position Matrix and Convolutional Neural Network,” Neurocomputing, vol. 359, hlm. 384–394, 2019. https://doi.org/10.1016/j.neucom.2019.06.032

[2] Open-Meteo, Historical Weather API. https://open-meteo.com/en/docs/historical-weather-api
