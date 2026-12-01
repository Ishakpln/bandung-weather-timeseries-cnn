# Membaca Relative Position Matrix cuaca Bandung

## Panduan visual

- Pilih baris sebagai waktu referensi dan kolom sebagai waktu pembanding. Warna gelap menunjukkan nilai pembanding lebih rendah, warna terang lebih tinggi, dan diagonal menunjukkan selisih nol. Blok berwarna seragam menunjukkan nilai yang tetap atau berubah perlahan.
- Garis atau kotak yang berulang menunjukkan kemungkinan siklus harian. Periksa pengulangan pada selisih 24 jam dan cocokkan dengan deret asli. Baris atau kolom yang tajam menandai perubahan mendadak. Periksa posisinya terhadap waktu kejadian.
- Mode *paper* memetakan setiap gambar ke 0–255 sehingga cocok untuk melihat bentuk. Jendela konstan berwarna abu-abu tengah. Mode *shared* memakai satu batas simetris per variabel dari seluruh jendela dan skala, dengan nol sebagai titik tengah. Warna membandingkan besarnya selisih dalam satuan baku. Besar perubahan dalam °C atau mm dibaca dari tabel atau deret asli.

## Cakupan dan resolusi

Ada 364 / 183 / 182 jendela 48 jam untuk 2022–2023, 2024, dan 2025. Jendela utama mulai pukul 00.00 WIB dan berhenti di batas tahun. Skala mingguan memakai segmen 6 jam. Skala tahunan merata-ratakan data per hari selama 365 hari, mengeluarkan 29 Februari agar kalender sejajar, lalu memakai PAA 7 hari. Bulan dan musim mengikuti awal jendela. Musim kalender DJF, MAM, JJA, dan SON adalah kelompok deskriptif. Sesuai Tahap 5, jam basah punya presipitasi > 0 mm. Jendela basah memuat minimal satu jam basah. Jendela kering punya total 0 mm.

Untuk jendela 48 jam, k=1 menghasilkan 48 × 48 piksel. Batas RMSE gabungan per variabel adalah 0.50 satuan baku pada 2022–2024, setara dengan mempertahankan sekurangnya 75% variasi baku pada setiap variabel nonkonstan. RMSE terburuk pada k=2 adalah 0.554. Deret 2025 hanya dipakai untuk melaporkan hasil. PAA pada k>1 dapat meratakan hujan singkat, khususnya pada pandangan mingguan dan tahunan. [Cakupan](../output/rpm/window_coverage.csv) · [RMSE dan ukuran citra](../output/rpm/paa_factor_evaluation.csv) · [Protokol](../output/rpm/rpm_protocol.json) · [Mingguan](../output/rpm/figures/scale_168h.png) · [Tahunan](../output/rpm/figures/scale_year.png)

| Variabel | Konstan 48 jam | Konstan 168 jam | Konstan tahunan |
| --- | ---: | ---: | ---: |
| Suhu | 0 | 0 | 0 |
| Kelembapan | 0 | 0 | 0 |
| Titik embun | 0 | 0 | 0 |
| Presipitasi | 75 | 0 | 0 |
| Tekanan muka laut | 0 | 0 | 0 |
| Tutupan awan | 10 | 0 | 0 |
| Kecepatan angin | 0 | 0 | 0 |

## Temuan

### 1. Suhu mengulang pola harian pada rerata jendela

Citra suhu rata-rata memperlihatkan pita yang berulang. Untuk DJF, rerata selisih absolut pada diagonal berjarak 24 jam adalah **0.03** satuan baku, dibanding **1.60** pada 12 jam. Untuk JJA nilainya **0.03** dan **1.66**. Rerata dapat menyamarkan jendela yang menyimpang. [Profil grup](../output/rpm/group_profiles.csv) · [Rerata bulanan, shared](../output/rpm/figures/monthly_temperature_2m.png)

### 2. Rentang suhu lebih lebar pada jendela tanpa hujan

Rerata rentang suhu untuk 75 jendela kering adalah **13.27 °C**, dibanding **9.62 °C** pada 654 jendela basah. Profil warna serta panel basah − kering memberi konteks tentang waktu perbedaannya. Kelompok basah mencakup hujan ringan hingga deras. Angka ini merangkum keterkaitan pada grid yang diamati. [Profil grup](../output/rpm/group_profiles.csv) · [Rerata kelompok dan selisih, shared](../output/rpm/figures/groups_temperature_2m.png)

### 3. Suhu dan kelembapan cenderung berlawanan

Pita suhu dan kelembapan pada contoh 2022-02-26 memiliki tanda yang sering berlawanan. Pearson jendela itu adalah **-0.837**, dibanding **-0.858** untuk seluruh jam dan **-0.672** setelah rerata bulan dan jam dikurangi. Korelasi suhu–awan pada seluruh jam adalah **-0.046**. Satu jendela membantu membaca pola lokal. Warna antarvariabel memakai batas masing-masing. [Korelasi contoh](../output/rpm/cross_variable_correlations.csv) · [Korelasi Tahap 5](../output/tables/correlation_pearson.csv) · [Panel serempak, shared](../output/rpm/figures/cross_variable.png)

### 4. Tanda perubahan suhu terbaca, sedangkan pemisahan grup bergantung pada pengelompokan

Selisih suhu dari blok awal ke akhir adalah **+3.50 °C** dan **-2.50 °C** pada dua contoh aktual. Uji membalik tanda suhu pada contoh tersebut mengubah rekurensi simetris paling banyak 3e-07 pada skala 0–1. Uji itu mengisolasi hilangnya arah dari rekurensi.

Rasio jarak Euclidean antargrup terhadap dalam grup dihitung dari 12 citra suhu per grup dengan benih 42. Nilai mendekati satu berarti kedua rerata hampir sama. Pengujian jam mulai menggunakan jendela bergeser 00.00, 06.00, 12.00, dan 18.00 WIB pada tanggal jangkar yang sama. Karena jendela bergeser bertumpang tindih, rasio bersifat deskriptif.

| Grup | RPM paper | Rekurensi simetris |
| --- | ---: | ---: |
| Bulan | 1.084 | 1.059 |
| Musim kalender | 1.000 | 1.006 |
| Basah/kering | 1.190 | 1.123 |
| Jam mulai (geser) | 3.573 | 1.507 |

Perbedaan terbesar tampak pada jam mulai. Rasio musim kalender mendekati satu pada kedua representasi.

[Contoh arah, shared dan rekurensi](../output/rpm/figures/temperature_direction.png) · [Jarak dan jumlah pasangan](../output/rpm/similarity_distances.csv) · [Sampel](../output/rpm/similarity_sample.csv) · [Grafik jarak](../output/rpm/figures/similarity_groups.png)

### 5. Perubahan tajam terlihat di sekitar kandidat kejadian

Pada kandidat suhu 2025-08-14 10:00 WIB (skor z termodifikasi **-6.34**), langkah baku terbesar yang mengapit segmen bertanda adalah **0.74**, setidaknya sebesar 92.8% langkah suhu. Pada jam puncak 2023-05-04 16:00 WIB, total hari mencapai **67.1 mm**. Langkah terbesar di dekat segmen bertanda setidaknya sebesar **95.7%** langkah hujan. Garis pada citra menandai segmen kejadian. Kandidat suhu dan hari hujan teratas berasal dari Tahap 5. Nilai ekstrem dalam grid memerlukan konteks lokal untuk ditafsirkan. [Indeks kejadian](../output/rpm/event_windows.csv) · [Kandidat suhu](../output/tables/temperature_anomaly_candidates.csv) · [Hari hujan teratas](../output/tables/top_rain_days.csv) · [Kejadian bertanda, shared](../output/rpm/figures/event_rpm.png)

Data Open-Meteo mewakili satu titik grid di sekitar Bandung. Analisis ini bersifat deskriptif. Pembandingan antarperiode mencakup empat tahun dan setiap citra dibakukan dalam jendelanya sendiri.
