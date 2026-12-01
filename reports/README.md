# Laporan penelitian cuaca Bandung

- [Laporan IEEE A4 dua kolom](13524022_13524063_Visualisasi_RPM_IEEE_Format.pdf)
- [Sumber Markdown laporan IEEE](13524022_13524063_Visualisasi_RPM_IEEE_Format.md)
- [Panduan membaca RPM, temuan, dan keterbatasan](09_rpm_insight.md)
- [Manifest laporan](report_manifest.json) dan [pratinjau setiap halaman](../output/report_preview/)

Laporan IEEE menggabungkan tiga skala waktu dan mencatat pilihan k=1 untuk jendela 48 jam. Tabel sumber dan gambar dapat ditelusuri melalui [manifest visualisasi](../output/rpm/visualization_manifest.json) dan [manifest analisis](../output/rpm/insight_manifest.json). Laporan tahap 01–06 mendokumentasikan audit, persiapan data, dan EDA. Laporan lama tersedia melalui `legacy_cnn/reports/` dan tag `cnn-version`.

Bangun ulang dengan `.\.venv\Scripts\python.exe src/run_all.py --with-rpm`. Untuk membangun ulang laporan dari artefak yang sudah diverifikasi, jalankan `src/build_ieee_report.py` dan `src/verify_rpm_results.py` dengan Python di lingkungan proyek.
