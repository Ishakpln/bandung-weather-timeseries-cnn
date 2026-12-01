"""Verify RPM equations, data lineage, figures, and the report."""
from collections import Counter
from pathlib import Path
import math
import re

import numpy as np
import pandas as pd
from PIL import Image, ImageStat
from pypdf import PdfReader
import pypdfium2 as pdfium

from build_ieee_report import PREVIEW, STEM, build_content, markdown
from common import CONTINUOUS, REPORTS, ROOT, TABLES, json_write, load_clean, read_json, sha256
from rpm import paa, paper_grayscale, transform
from stage6_rpm_visualization import (MODES, OUT, SCALES, check_manifest, select_factor, tensor_path, windows)
from stage7_rpm_insight import (CLOUD, CORRELATION_FILES, HUMIDITY, RAIN, START_HOURS, TEMP, WINDOW,
                                      correlations, event_links, examples, grouped_views, insight_markdown,
                                      recurrence, similarity)


def same_table(actual, expected):
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-8, atol=1e-9)


def verify_equations(check):
    series = np.arange(48, dtype=np.float64)
    for k in (4, 5):
        expected = np.array([series[start:start + k].mean() for start in range(0, 48, k)])
        check(f"paa_eq2_k{k}", np.array_equal(paa(series, k), expected))
        matrix, constant = transform(series, k)
        z = (series - series.mean()) / series.std(ddof=0)
        reference = [z[i:i + k].mean() for i in range(0, len(z), k)]
        expected_matrix = np.array([[j - i for j in reference] for i in reference])
        m = math.ceil(len(series) / k)
        check(f"shape_and_equations_k{k}", matrix.shape == (m, m) and np.allclose(matrix, expected_matrix)
              and np.array_equal(np.diag(matrix), np.zeros(m)) and np.array_equal(matrix, -matrix.T)
              and not constant)
        gray = paper_grayscale(matrix)
        expected_gray = (expected_matrix - expected_matrix.min()) / np.ptp(expected_matrix) * 255
        check(f"paper_and_determinism_k{k}", np.allclose(gray, expected_gray)
              and np.array_equal(matrix, transform(series, k)[0])
              and np.array_equal(gray, paper_grayscale(transform(series, k)[0])))
    matrix, flag = transform(np.full(48, .1), 5)
    check("constant_nonzero_and_finite", flag and np.all(matrix == 0) and np.all(paper_grayscale(matrix) == 127.5))
    check("regression_temporal_direction", np.array_equal(transform(series, 5)[0], -transform(-series, 5)[0])
          and np.allclose(recurrence(series), recurrence(-series), atol=1e-6))


def verify_tensors(check, frame, metadata, coverage, protocol):
    samples, expected, expected_coverage = windows(frame)
    same_table(coverage, expected_coverage)
    same_table(metadata[expected.columns], expected)
    hourly = metadata.loc[metadata.scale.eq("48h")]
    check("window_count_364_183_182", hourly.groupby("split").size().to_dict() ==
          {"2022–2023": 364, "2024": 183, "2025": 182})
    check("windows_within_years", metadata.start.str[:4].eq(metadata.end.str[:4]).all()
          and metadata.start.str[:4].astype(int).eq(metadata.year).all())
    for scale, group in metadata.groupby("scale"):
        check(f"no_overlap_{scale}", np.all(group.start_row.to_numpy()[1:] >=
              (group.start_row + group.hourly_span).to_numpy()[:-1]))
    check("annual_365_days", metadata.loc[metadata.scale.eq("year"), "input_points"].eq(365).all())
    check("main_start_hour_and_rain_definition", hourly.start_hour.eq(0).all()
          and metadata.rain_state.eq(np.where(metadata.rain_sum.gt(0), "basah", "kering")).all()
          and metadata.rain_sum.eq(0).equals(metadata.wet_pct.eq(0)))
    k, evaluation = select_factor(samples["48h"], hourly.year.to_numpy())
    same_table(pd.read_csv(OUT / "paa_factor_evaluation.csv"), evaluation)
    check("factor_from_2022_2024_only", k == protocol["factors"]["48h"]
          and protocol["factor_selection_period"] == [2022, 2023, 2024])
    for column, variable in enumerate(CONTINUOUS):
        max_bound = 0
        for scale in SCALES:
            rows = metadata.loc[metadata.scale.eq(scale)]
            k = protocol["factors"][scale]
            m = math.ceil(rows.input_points.iloc[0] / k)
            paper, shared = (np.load(tensor_path(scale, variable, mode), mmap_mode="r") for mode in MODES)
            checks = [transform(sample, k) for sample in samples[scale][:, :, column]]
            flags = np.asarray([constant for _, constant in checks])
            check(f"shape_and_flags_{scale}_{variable}", shared.shape == paper.shape == (len(rows), m, m)
                  and rows.matrix_side_px.eq(m).all() and rows.k.eq(k).all()
                  and np.array_equal(flags, rows[f"constant_window_{variable}"])
                  and flags.sum() == protocol["constant_windows"][variable][scale])
            expected_shared = np.stack([matrix for matrix, _ in checks]).astype(np.float32)
            expected_paper = np.stack([paper_grayscale(matrix) for matrix, _ in checks]).astype(np.float32)
            check(f"finite_and_exact_tensor_{scale}_{variable}", np.array_equal(shared, expected_shared)
                  and np.array_equal(paper, expected_paper) and np.isfinite(shared).all()
                  and paper.min() >= 0 and paper.max() <= 255 and np.all(paper[flags] == 127.5)
                  and np.all(shared[flags] == 0) and np.array_equal(shared, -shared.transpose(0, 2, 1))
                  and np.all(shared.diagonal(axis1=1, axis2=2) == 0))
            max_bound = max(max_bound, max(np.abs(matrix).max() for matrix, _ in checks))
        check(f"fixed_shared_scale_{variable}", np.isclose(protocol["shared_abs_max"][variable], max_bound or 1))
    return hourly.set_index("window_id")


def verify_analysis(check, frame, meta, protocol):
    shared = {name: np.load(tensor_path("48h", name, "shared"), mmap_mode="r") for name in (TEMP, RAIN)}
    paper = np.load(tensor_path("48h", TEMP, "paper"), mmap_mode="r")
    chosen = examples(meta)
    start = meta.loc[chosen["basah"], "start_row"]
    local = frame.iloc[start:start + WINDOW]
    k = protocol["factors"]["48h"]
    samples, distances = similarity(frame, meta, paper, k)
    phase = samples.loc[samples.grouping.eq("start_hour")]
    check("phase_samples_are_matched_and_within_year", set(phase.group.astype(int)) == set(START_HOURS)
          and phase.groupby("anchor_window_id").size().eq(len(START_HOURS)).all()
          and all(frame.year.iloc[row.start_row] == frame.year.iloc[row.start_row + WINDOW - 1]
                  and frame.hour.iloc[row.start_row] == int(row.group) for row in phase.itertuples()))
    expected_tables = {
        "group_profiles": grouped_views(meta, shared[TEMP], protocol["shared_abs_max"][TEMP]),
        "similarity_sample": samples, "similarity_distances": distances,
        "cross_variable_correlations": correlations(local), "event_windows": event_links(frame, meta, shared),
        "example_windows": meta.loc[list(chosen.values())].assign(role=list(chosen)).reset_index(),
    }
    for name, expected in expected_tables.items():
        same_table(pd.read_csv(OUT / f"{name}.csv"), expected)
        check(f"numeric_source_{name}", True)
    columns = [TEMP, HUMIDITY, CLOUD]
    vals = frame[columns]
    residuals = vals - vals.groupby([frame.month, frame.hour]).transform("mean")
    for name, expected in (("pearson", vals.corr()), ("spearman", vals.corr(method="spearman")),
                           ("pearson_residual", residuals.corr())):
        observed = pd.read_csv(TABLES / CORRELATION_FILES[name], index_col="variable")
        check(f"source_correlation_{name}", np.allclose(observed.loc[columns, columns], expected, atol=1e-9))
    direction = pd.read_csv(OUT / "temperature_direction.csv")
    extreme_ids = (shared[TEMP][:, 0, -1].argmax(), shared[TEMP][:, 0, -1].argmin())
    for row, index in zip(direction.itertuples(index=False), extreme_ids, strict=True):
        begin = meta.loc[index, "start_row"]
        values = frame[TEMP].to_numpy()[begin:begin + WINDOW]
        check(f"reported_temperature_direction_{row.direction}", row.window_id == index
              and row.start == meta.loc[index, "start"] and row.k == k
              and np.isclose(row.end_minus_start_C, values[-k:].mean() - values[:k].mean())
              and np.isclose(row.end_minus_start_z, shared[TEMP][index, 0, -1])
              and np.isclose(row.recurrence_mirror_max_abs_difference,
                             np.abs(recurrence(values) - recurrence(-values)).max()))


def numeric_tokens(text):
    return Counter(re.findall(r"[+\-−]?\d+(?:[.,]\d+)*", text))


def verify_report(check, insight):
    report = read_json(REPORTS / "report_manifest.json")
    check("report_lineage", report["status"] == "passed"
          and report["insight_manifest_sha256"] == sha256(OUT / "insight_manifest.json")
          and report["builder_sha256"] == sha256(ROOT / "src" / "build_ieee_report.py")
          and all(sha256(ROOT / name) == digest for name, digest in report["inputs"].items())
          and all(sha256(ROOT / name) == digest for name, digest in report["artifacts"].items()))
    blocks = build_content()
    draft = (REPORTS / f"{STEM}.md").read_text(encoding="utf-8")
    check("all_markdown_figures_and_numbers_from_source", draft == markdown(blocks)
          and (REPORTS / "09_rpm_insight.md").read_text(encoding="utf-8") == insight_markdown())
    path = REPORTS / f"{STEM}.pdf"
    reader = PdfReader(path)
    pdf_parts, fonts = [], []
    for number, page in enumerate(reader.pages, 1):
        lines = page.extract_text().splitlines()
        lines.remove(str(number))
        pdf_parts.append("\n".join(lines))
        for entry in page["/Resources"].get("/Font", {}).values():
            descriptor = entry.get_object().get("/FontDescriptor")
            if descriptor:
                fonts.append("/FontFile2" in descriptor.get_object())
        check(f"a4_page_{number}", abs(float(page.mediabox.width) - 595.276) < .1
              and abs(float(page.mediabox.height) - 841.890) < .1)
    # Rendered charts are checked by their signed source PNGs. Exclude their
    # Markdown alt text and links to compare the rest of the page numerals.
    expected = numeric_tokens(re.sub(r"^!\[.*$", "", draft, flags=re.MULTILINE))
    observed = numeric_tokens("\n".join(pdf_parts))
    check("all_pdf_numbers_match_numeric_source_report", observed == expected,
          f"kurang={expected - observed}, lebih={observed - expected}")
    check("embedded_fonts", fonts and all(fonts))
    with pdfium.PdfDocument(str(path)) as document:
        check("preview_page_count", len(document) == report["pdf_pages"])
        for number, page in enumerate(document, 1):
            preview = PREVIEW / f"page_{number:02d}.png"
            with Image.open(preview) as im:
                expected_size = (math.ceil(page.get_width() * 1.6), math.ceil(page.get_height() * 1.6))
                check(f"preview_render_{number}", im.format == "PNG" and im.size == expected_size
                      and max(ImageStat.Stat(im.convert("RGB")).stddev) > 5
                      and preview.relative_to(ROOT).as_posix() in report["artifacts"])
            textpage = page.get_textpage()
            boxes = [textpage.get_charbox(i) for i in range(textpage.count_chars())]
            check(f"pdf_page_text_bounds_{number}", all(
                left >= -1 and bottom >= -1 and right <= page.get_width() + 1 and top <= page.get_height() + 1
                for left, bottom, right, top in boxes if right - left > .1 and top - bottom > .1))
            textpage.close()
            page.close()
    check("report_figure_manifest_alignment", report["figure_count"] == sum(b["type"] == "figure" for b in blocks)
          and sha256(REPORTS / "09_rpm_insight.md") == insight["artifacts"]["reports/09_rpm_insight.md"])
    return len(reader.pages), sha256(path), "\n".join(pdf_parts)


def main():
    checks = []

    def check(name, condition, details=""):
        if not condition:
            raise AssertionError(f"Pemeriksaan gagal: {name}. {details}")
        checks.append(name)

    verify_equations(check)
    visual = check_manifest("visualization_manifest.json")
    insight = check_manifest("insight_manifest.json")
    check("stage_manifest_lineage", insight["inputs"]["output/rpm/visualization_manifest.json"]
          == sha256(OUT / "visualization_manifest.json"))
    protocol = read_json(OUT / "rpm_protocol.json")
    frame = load_clean()
    metadata, coverage = (pd.read_csv(OUT / f"{name}.csv") for name in ("window_metadata", "window_coverage"))
    meta = verify_tensors(check, frame, metadata, coverage, protocol)
    raw_hashes = [digest for path, digest in visual["inputs"].items() if path.startswith("data/raw/")]
    check("observations_and_raw_hash", protocol["observations"] == len(frame)
          and raw_hashes == [read_json(TABLES / "source_metadata.json")["raw_sha256"]])
    verify_analysis(check, frame, meta, protocol)
    figure_manifest = read_json(OUT / "figure_manifest.json")
    figures = figure_manifest["figures"]
    check("figure_inventory", figure_manifest["dpi"] == 300
          and len({item["file"] for item in figures}) == len(figures) == 27 + insight["exploratory_grouping"])
    for item in figures:
        figure = OUT / item["file"]
        key = figure.relative_to(ROOT).as_posix()
        caption = item["caption"].lower()
        with Image.open(figure) as image:
            check("figure_" + figure.stem, figure.suffix == ".png" and image.format == "PNG"
                  and item["sha256"] == sha256(figure) == insight["artifacts"][key]
                  and image.size == (item["width_px"], item["height_px"])
                  and all(abs(value - 300) < .1 for value in image.info["dpi"])
                  and max(ImageStat.Stat(image.convert("RGB")).stddev) > 5
                  and all(mode in caption for mode in item["mode"].split(" + ")))
    pages, pdf_hash, pdf_text = verify_report(check, insight)
    source_files = [
        *map(lambda name: ROOT / "src" / name, ("rpm.py", "stage6_rpm_visualization.py", "stage7_rpm_insight.py",
                                               "run_all.py", "build_ieee_report.py", Path(__file__).name)),
        ROOT / "README.md", ROOT / "requirements.txt", REPORTS / "README.md",
        REPORTS / "09_rpm_insight.md", REPORTS / f"{STEM}.md",
    ]
    legacy_terms = (r"\bimport\s+to" + r"rch\b", r"\.p" + r"t\b", r"auto" + r"encoder",
                    r"em" + r"bedding", r"\bA" + r"RI\b", r"MSE " + r"rekonstruksi")
    deprecated = re.compile("|".join(legacy_terms), re.IGNORECASE)
    for path in source_files:
        check("active_text_" + path.name, not deprecated.search(path.read_text(encoding="utf-8")))
    check("active_pdf_text", not deprecated.search(pdf_text))
    json_write(OUT / "verification_results.json", {
        "status": "passed", "checks_count": len(checks), "checks": checks,
        "figures": len(figures), "pdf_pages": pages, "pdf_sha256": pdf_hash,
    })
    print(f"RPM TERVERIFIKASI: {len(checks)} pemeriksaan, {len(figures)} gambar, {pages} halaman PDF.", flush=True)


if __name__ == "__main__":
    main()
