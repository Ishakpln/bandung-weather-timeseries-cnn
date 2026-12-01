"""Build the two-column A4 report and previews from RPM evidence."""
from __future__ import annotations

import html
import re
from pathlib import Path

from PIL import Image as PILImage
import pypdfium2 as pdfium
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

from common import CONTINUOUS, REPORTS, ROOT, TABLES, json_write, read_json, sha256
from stage6_rpm_visualization import OUT, check_manifest, manifest_entries
from stage7_rpm_insight import CLOUD, GROUPS, HUMIDITY, NAMES, TEMP, analysis_tables

STEM = "13524022_13524063_Visualisasi_RPM_IEEE_Format"
TITLE = "Visualisasi Pola Time-Series Cuaca Bandung Menggunakan Relative Position Matrix"
AUTHORS = "Ishak Palentino Napitupulu (13524022) dan Marcel Luther Sitorus (13524063)"
AFFILIATION = "Sistem Cerdas TF4018, Institut Teknologi Bandung, 2026"
PREVIEW = ROOT / "output" / "report_preview"


def build_content():
    tables = analysis_tables()
    protocol = read_json(OUT / "rpm_protocol.json")
    figure_index = {Path(entry["file"]).name: entry for entry in read_json(OUT / "figure_manifest.json")["figures"]}
    coverage = tables["window_coverage"]
    hourly = coverage.query("scale == '48h'").groupby("split").windows.sum()
    weekly = coverage.query("scale == '168h'").windows.sum()
    annual = coverage.query("scale == 'year'").windows.sum()
    k = protocol["factors"]["48h"]
    candidates = tables["paa_factor_evaluation"].groupby(["period", "k"], as_index=False).agg(
        rmse=("rmse", "max"), side_px=("side_px", "first"))
    tuning = candidates.query("period == '2022–2024'").set_index("k")
    later = candidates.query("period == '2025'").set_index("k")
    rain_k2 = tables["paa_factor_evaluation"].query("period == '2022–2024' and k == 2 and variable == 'precipitation'").iloc[0]
    profiles = tables["group_profiles"].set_index(["grouping", "group"])
    wet, dry = (profiles.loc[("rain_state", s)] for s in ("basah", "kering"))
    djf, jja = (profiles.loc[("season", s)] for s in ("DJF", "JJA"))
    cross = tables["cross_variable_correlations"].set_index(["x", "y"])
    th, tc = cross.loc[(TEMP, HUMIDITY)], cross.loc[(TEMP, CLOUD)]
    up, down = tables["temperature_direction"].itertuples(index=False)
    distances = tables["similarity_distances"].set_index(["grouping", "representation"])
    links = tables["event_windows"]
    t, r = [links.loc[links.type.eq(kind) & links.covered].iloc[0] for kind in ("suhu", "hujan")]
    source = read_json(TABLES / "source_metadata.json")
    blocks = []

    def paragraph(text):
        blocks.append({"type": "paragraph", "text": text})

    def heading(text):
        blocks.append({"type": "heading", "text": text})

    def subheading(text):
        blocks.append({"type": "subheading", "text": text})

    def table(caption, columns, rows):
        blocks.append({"type": "table", "caption": caption, "columns": columns, "rows": list(rows)})

    def figure(name):
        item = figure_index[name]
        number = 1 + sum(b["type"] == "figure" for b in blocks)
        blocks.append({"type": "figure", "path": str(OUT / item["file"]),
                       "caption": f"Gbr. {number}. {item['caption']}"})

    paragraph(f"Abstrak—Studi ini menggunakan Relative Position Matrix (RPM) untuk membaca pola cuaca Bandung "
              f"pada {format(protocol['observations'], ',d').replace(',', '.')} observasi per jam Open-Meteo "
              "sepanjang 2022–2025. Transformasi "
              "selisih berarah dua waktu memperlihatkan pengulangan suhu harian, keterkaitan suhu–kelembapan, "
              "dan perubahan di sekitar kandidat kejadian. Perbandingan jarak dengan rekurensi simetris "
              "menunjukkan bahwa hasil bergantung pada definisi grup. Analisis mendeskripsikan satu titik grid.")
    paragraph("Kata kunci—Relative Position Matrix, cuaca Bandung, visualisasi, deret waktu.")
    heading("I. DATA DAN TUJUAN")
    paragraph(f"Data grid Open-Meteo [2] mencakup tujuh variabel cuaca kontinu dalam zona Asia/Jakarta (WIB). "
              f"Titik respons berjarak {source['distance_km']:.3f} km dari koordinat yang diminta. Audit, "
              "statistik, korelasi, dan kandidat nilai ekstrem berasal dari Tahap 1–5. RPM digunakan "
              "untuk mengeksplorasi keteraturan waktu dengan transformasi deterministik.")
    heading("II. METODE TRANSFORMASI")
    paragraph("Mengikuti Chen dan Shi [1], setiap jendela dibakukan dengan mengurangi rerata dan membagi "
              "simpangan baku (1). PAA mengambil rerata segmen k, termasuk sisa segmen terakhir (2). "
              "Untuk baris i dan kolom j, RPM menghitung M(i,j) = x(j) − x(i) (3). Diagonal bernilai nol "
              "dan M(i,j) = −M(j,i). Mode paper memetakan nilai tiap gambar ke 0–255 (4). Mode shared "
              "menggunakan satu batas simetris per variabel yang dihitung dari seluruh jendela tiga skala. "
              "Satuan baku membandingkan selisih di dalam jendela. Besaran °C dan mm tersedia melalui metadata.")
    paragraph("Warna gelap berarti nilai pembanding di bawah waktu referensi, dan warna terang berarti di atas. "
              "Blok seragam menunjukkan perubahan kecil, pita berulang menunjukkan kemungkinan siklus, "
              "dan baris atau kolom tajam menunjukkan perubahan mendadak. Jendela konstan menghasilkan "
              "bidang abu-abu tengah dalam mode paper dan selisih nol dalam mode shared.")
    table("TABEL I. JUMLAH JENDELA KONSTAN", ["Variabel", "48 jam", "168 jam", "Tahunan"],
          ([NAMES[v], *(str(protocol["constant_windows"][v][scale]) for scale in ("48h", "168h", "year"))]
           for v in CONTINUOUS))
    subheading("A. Cakupan jendela dan pemilihan PAA")
    paragraph(f"Jendela utama nonoverlap tidak melintasi tahun. Jumlahnya {hourly['2022–2023']} untuk "
              f"2022–2023, {hourly['2024']} untuk 2024, dan {hourly['2025']} untuk 2025. "
              f"Skala mingguan memuat {weekly} jendela dengan PAA {protocol['factors']['168h']} jam. "
              f"Skala tahunan memuat {annual} citra. Tiap tahun diringkas menjadi {protocol['year_points']} hari "
              f"dengan mengeluarkan 29 Februari dan menggunakan segmen PAA {protocol['annual_paa_days']} hari. "
              "Bulan dan musim kalender mengikuti stempel waktu awal jendela.")
    paragraph(f"Faktor dipilih dengan membandingkan deret baku dan PAA yang diperpanjang kembali ke resolusi asal. "
              f"Dipilih k terbesar dengan RMSE gabungan setiap variabel nonkonstan ≤ {protocol['max_pooled_rmse']:.2f} "
              f"pada 2022–2024. Hasilnya k={k}. Pada k={int(rain_k2.k)}, presipitasi sudah melampaui batas "
              f"({rain_k2.rmse:.3f}). Nilai 2025 dilaporkan sesudah pemilihan k.")
    table("TABEL II. GALAT TERBESAR ANTARVARIABEL", ["k", "Sisi (px)", "2022–2024", "2025"],
          ([str(c), str(int(row.side_px)), f"{row.rmse:.3f}", f"{later.loc[c, 'rmse']:.3f}"]
           for c, row in tuning.iterrows()))
    subheading("B. Pembanding gambar")
    month = distances.loc[("month", "RPM paper")]
    paragraph(f"Jarak L2 antara piksel yang dinormalisasi mengikuti (7) [1]. Sampel acak menampung "
              f"{int(month.sample_per_group)} citra suhu per grup dengan benih {int(month.seed)}. Pembanding "
              "adalah rekurensi simetris terdahulu. Bulan, musim, dan status hujan memakai jendela utama. "
              "Jendela bergeser dengan tanggal jangkar yang sama membedakan jam mulai. Pada jendela "
              "utama, seluruh awal berada di tengah malam WIB. Jam basah didefinisikan sebagai presipitasi > 0 mm. "
              "Jendela kering memiliki total 0 mm.")
    heading("III. HASIL DAN PEMBAHASAN")
    subheading("A. Siklus harian serta jendela basah dan kering")
    paragraph(f"Pada citra suhu rata-rata dalam DJF, rerata absolut selisih baku pada 24 jam sebesar "
              f"{djf.temperature_mean_rpm_lag24_abs_z:.2f}, dibanding {djf.temperature_mean_rpm_lag12_abs_z:.2f} "
              f"pada 12 jam. Pada JJA, kedua nilai itu {jja.temperature_mean_rpm_lag24_abs_z:.2f} dan "
              f"{jja.temperature_mean_rpm_lag12_abs_z:.2f}. Ini sesuai dengan pengulangan harian pada "
              "rerata. Perataan dapat mengaburkan peristiwa individual.")
    paragraph(f"Rerata rentang suhu jendela kering adalah {dry.mean_temperature_range_C:.2f} °C "
              f"({int(dry.n)} jendela), dan pada jendela basah {wet.mean_temperature_range_C:.2f} °C "
              f"({int(wet.n)} jendela). Kelompok didasarkan pada ada-tidaknya hujan. Panel selisih "
              "memakai batas warna variabel yang sama.")
    figure("groups_temperature_2m.png")
    subheading("B. Hubungan serempak antarvariabel")
    paragraph(f"Pada contoh yang ditampilkan, suhu dan kelembapan memiliki Pearson {th.pearson_window:.3f}. "
              f"Untuk seluruh seri nilainya {th.pearson:.3f} dan pada residual bulan–jam {th.pearson_residual:.3f}. "
              f"Korelasi suhu–awan seluruh jam adalah {tc.pearson:.3f}. Satu contoh membantu membaca "
              "pola lokal. Skala warna antarvariabel dapat berbeda.")
    figure("cross_variable.png")
    subheading("C. Tanda perubahan dan kemiripan")
    paragraph(f"Contoh naik dan turun memiliki selisih blok akhir terhadap awal {up.end_minus_start_C:+.2f} "
              f"dan {down.end_minus_start_C:+.2f} °C. RPM membalik tanda ketika deret dicerminkan. "
              f"Perbedaan piksel rekurensi terhadap citra cermin mencapai "
              f"{max(up.recurrence_mirror_max_abs_difference, down.recurrence_mirror_max_abs_difference):.2g} "
              "pada skala 0–1.")
    table("TABEL III. RASIO L2 ANTARGRUP / DALAM GRUP", ["Grup", "RPM paper", "Rekurensi"],
          ([label, f"{distances.loc[(key, 'RPM paper'), 'between_over_within']:.3f}",
            f"{distances.loc[(key, 'Rekurensi simetris'), 'between_over_within']:.3f}"]
           for key, label in GROUPS.items()))
    paragraph("Rasio musiman mendekati satu pada kedua citra. Perbedaan terbesar terlihat pada grup jam mulai. "
              "Rasio membandingkan jarak "
              "dalam representasi yang sama dan membantu membaca pengelompokan dengan ukuran gambar berbeda. "
              "Jendela jam mulai dapat tumpang tindih. Perbandingan ini deskriptif.")
    figure("similarity_groups.png")
    subheading("D. Kandidat anomali dan hujan")
    paragraph(f"Kandidat anomali suhu pada {t.marked_time[:16].replace('T', ' ')} WIB memiliki z termodifikasi "
              f"{t.source_value:.2f}. Langkah terbesar di sekitar segmennya setidaknya sebesar "
              f"{t.pct_steps_at_or_below:.1f}% langkah suhu. Pada {r.source_time[:10]} total hujan "
              f"{r.source_value:.1f} mm. Langkah di sekitar jam puncaknya setidaknya sebesar "
              f"{r.pct_steps_at_or_below:.1f}% langkah hujan. Tanda pada RPM menghubungkan waktu "
              "kejadian dengan baris dan kolom terkait.")
    figure("event_rpm.png")
    heading("IV. KETERBATASAN DAN KESIMPULAN")
    paragraph("Normalisasi per jendela menghilangkan level absolut. PAA meratakan lonjakan pendek pada skala "
              "yang memakai k>1, terutama hujan. Satu titik grid dan periode empat tahun membatasi "
              "generalisasi. RPM menampilkan arah perubahan dan pola harian secara deterministik. "
              "Tabel jarak menunjukkan batas pemisahan deskriptif menurut label cuaca dan kalender.")
    heading("DAFTAR PUSTAKA")
    blocks.extend({"type": "reference", "text": text} for text in (
        '[1] W. Chen dan K. Shi, “A deep learning framework for time series classification using Relative Position Matrix and Convolutional Neural Network,” Neurocomputing, vol. 359, hlm. 384–394, 2019. https://doi.org/10.1016/j.neucom.2019.06.032',
        "[2] Open-Meteo, Historical Weather API. https://open-meteo.com/en/docs/historical-weather-api",
    ))
    return blocks


def markdown(blocks):
    lines = ["# "+TITLE, "", AUTHORS, "", AFFILIATION, ""]
    for block in blocks:
        kind = block["type"]
        if kind in {"heading", "subheading"}:
            lines.append(("### " if kind == "subheading" else "## ")+block["text"])
        elif kind == "table":
            lines += ["**"+block["caption"]+"**", "", "| "+" | ".join(block["columns"])+" |",
                      "| "+" | ".join(["---"]*len(block["columns"]))+" |"]
            lines += ["| "+" | ".join(row)+" |" for row in block["rows"]]
        elif kind == "figure":
            lines += [f"![{block['caption']}](../{Path(block['path']).relative_to(ROOT).as_posix()})", "", block["caption"]]
        else:
            lines.append(block["text"])
        lines.append("")
    return "\n".join(lines)


def render_pdf(blocks, path):
    fonts = Path("C:/Windows/Fonts")
    for name, filename in (("StudyTimes", "times.ttf"), ("StudyTimes-Bold", "timesbd.ttf"), ("StudyTimes-Italic", "timesi.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(fonts/filename)))
    pdfmetrics.registerFontFamily("StudyTimes", normal="StudyTimes", bold="StudyTimes-Bold", italic="StudyTimes-Italic", boldItalic="StudyTimes-Bold")
    width, height = A4
    margin, bottom, gap = 19*mm, 21*mm, 5*mm
    column = (width-2*margin-gap)/2
    styles = {
        "body": ParagraphStyle("body", fontName="StudyTimes", fontSize=10, leading=11.7,
                               alignment=TA_JUSTIFY, spaceAfter=5, splitLongWords=True, allowWidows=0, allowOrphans=0),
        "heading": ParagraphStyle("heading", fontName="StudyTimes-Bold", fontSize=10, leading=12,
                                  alignment=TA_CENTER, spaceBefore=9, spaceAfter=5, keepWithNext=True),
        "subheading": ParagraphStyle("subheading", fontName="StudyTimes-Italic", fontSize=10, leading=12,
                                     spaceBefore=6, spaceAfter=4, keepWithNext=True),
        "caption": ParagraphStyle("caption", fontName="StudyTimes", fontSize=8, leading=9.3,
                                  alignment=TA_CENTER, spaceBefore=3, spaceAfter=6),
        "cell": ParagraphStyle("cell", fontName="StudyTimes", fontSize=7.5, leading=8.6, alignment=TA_LEFT),
        "reference": ParagraphStyle("reference", fontName="StudyTimes", fontSize=8, leading=9.5, spaceAfter=5, splitLongWords=True),
    }
    def para(text, style="body"):
        escaped = html.escape(text)
        # Add hyperlink annotations without depending on a network connection.
        escaped = re.sub(r"https://[^\s,]+", lambda m: f'<link href="{m.group(0).rstrip(".")}" color="#194f90">{m.group(0)}</link>', escaped)
        return Paragraph(escaped, styles[style])
    def on_page(canvas, doc):
        canvas.setTitle(TITLE)
        canvas.setAuthor(AUTHORS)
        canvas.setSubject("Visualisasi dan eksplorasi pola cuaca dengan Relative Position Matrix")
        canvas.saveState()
        canvas.setFont("StudyTimes", 8)
        canvas.setFillColor(colors.HexColor("#444444"))
        canvas.drawCentredString(width/2, 12*mm, str(doc.page))
        if doc.page == 1:
            title_style = ParagraphStyle("title", fontName="StudyTimes", fontSize=24, leading=27, alignment=TA_CENTER)
            title = Paragraph(html.escape(TITLE), title_style)
            _, h = title.wrap(width-2*margin, 150)
            top = height-18*mm
            title.drawOn(canvas, margin, top-h)
            canvas.setFont("StudyTimes", 10)
            canvas.drawCentredString(width/2, top-h-20, "Ishak Palentino Napitupulu — 13524022")
            canvas.drawCentredString(width/2, top-h-33, "Marcel Luther Sitorus — 13524063")
            canvas.drawCentredString(width/2, top-h-48, AFFILIATION)
        canvas.restoreState()
    document = BaseDocTemplate(str(path), pagesize=A4, leftMargin=margin, rightMargin=margin,
                               topMargin=19*mm, bottomMargin=bottom, title=TITLE, author=AUTHORS,
                               pageCompression=1, allowSplitting=1)
    body_height = height-bottom-19*mm
    first_top = height-195
    first_frames = [Frame(margin+i*(column+gap), bottom, column, first_top-bottom,
                          leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id=f"first{i}") for i in range(2)]
    body_frames = [Frame(margin+i*(column+gap), bottom, column, body_height,
                         leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id=f"body{i}") for i in range(2)]
    document.addPageTemplates([PageTemplate(id="first", frames=first_frames, onPage=on_page, autoNextPageTemplate="body"),
                               PageTemplate(id="body", frames=body_frames, onPage=on_page)])
    story = []
    for block in blocks:
        kind = block["type"]
        if kind in {"paragraph", "reference", "heading", "subheading"}:
            story.append(para(block["text"], "body" if kind == "paragraph" else kind))
        elif kind == "table":
            cells = [[para(text, "cell") for text in block["columns"]]]
            cells += [[para(text, "cell") for text in row] for row in block["rows"]]
            widths = [column/len(block["columns"])]*len(block["columns"])
            if len(widths) == 3:
                widths = [column*.35, column*.34, column*.31]
            elif len(widths) == 4:
                widths = [column*.36, column*.15, column*.23, column*.26]
            t = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
            t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), .6, colors.black),
                ("LINEBELOW", (0, 0), (-1, 0), .4, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), .6, colors.black),
                ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2), ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
            story.append(KeepTogether([para(block["caption"], "caption"), t, Spacer(1, 5)]))
        elif kind == "figure":
            with PILImage.open(block["path"]) as image:
                ratio = image.height/image.width
            image_width = column
            image_height = image_width*ratio
            if image_height > 390:
                image_width *= 390/image_height
                image_height = 390
            picture = Image(block["path"], width=image_width, height=image_height, hAlign="CENTER")
            story.append(KeepTogether([Spacer(1, 4), picture, para(block["caption"], "caption")]))
    document.build(story)


def render_previews(path):
    PREVIEW.mkdir(parents=True, exist_ok=True)
    previews = []
    with pdfium.PdfDocument(str(path)) as document:
        for number, page in enumerate(document, start=1):
            image_path = PREVIEW / f"page_{number:02d}.png"
            bitmap = page.render(scale=1.6)
            bitmap.to_pil().save(image_path)
            bitmap.close()
            page.close()
            previews.append(image_path)
    return previews


def main():
    check_manifest("visualization_manifest.json")
    check_manifest("insight_manifest.json")
    blocks = build_content()
    source = REPORTS / f"{STEM}.md"
    source.write_text(markdown(blocks), encoding="utf-8")
    pdf = REPORTS / f"{STEM}.pdf"
    render_pdf(blocks, pdf)
    previews = render_previews(pdf)
    json_write(REPORTS / "report_manifest.json", {
        "status": "passed", "canonical_pdf": pdf.name,
        "insight_manifest_sha256": sha256(OUT / "insight_manifest.json"),
        "builder_sha256": sha256(Path(__file__)),
        "inputs": manifest_entries([TABLES / "source_metadata.json"]),
        "artifacts": manifest_entries([source, pdf, *previews]),
        "layout": "A4, dua kolom, Times New Roman tertanam, gaya IEEE",
        "figure_count": sum(b["type"] == "figure" for b in blocks),
        "table_count": sum(b["type"] == "table" for b in blocks),
        "pdf_pages": len(previews),
    })
    print(f"LAPORAN RPM: {len(previews)} halaman PDF dan pratinjau.", flush=True)


if __name__ == "__main__":
    main()
