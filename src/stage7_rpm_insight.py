"""Explore weather patterns in signed RPM images, with a deterministic baseline."""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.distance import pdist

from common import CONTINUOUS, LABELS, REPORTS, TABLES, json_write, load_clean, read_json, sha256
from rpm import paper_grayscale, transform
from stage6_rpm_visualization import (CLEAN, OUT, SEASONS, WINDOW, check_manifest,
                                      manifest_entries, season, tensor_path)

TEMP, HUMIDITY, RAIN, CLOUD = "temperature_2m", "relative_humidity_2m", "precipitation", "cloud_cover"
NAMES = {name: LABELS[name].split(" (")[0] for name in CONTINUOUS}
CMAP = LinearSegmentedColormap.from_list("rpm_signed", ["#23164c", "#808080", "#fff7ad"], N=257)
MONTHS = "Jan Feb Mar Apr Mei Jun Jul Agu Sep Okt Nov Des".split()
GROUPS = {"month": "Bulan", "season": "Musim kalender", "rain_state": "Basah/kering",
          "start_hour": "Jam mulai (geser)"}
SEED = 42
SAMPLE_PER_GROUP = 12
START_HOURS = (0, 6, 12, 18)
CORRELATION_FILES = {
    "pearson": "correlation_pearson.csv", "spearman": "correlation_spearman.csv",
    "pearson_residual": "correlation_month_hour_residual_pearson.csv",
}
ANOMALIES = TABLES / "temperature_anomaly_candidates.csv"
RAIN_DAYS = TABLES / "top_rain_days.csv"


def recurrence(values):
    """Reproduce the previous symmetric similarity image on 32 real samples."""
    ids = np.linspace(0, len(values) - 1, 32).round().astype(int)
    points = np.asarray(values[ids], dtype=np.float32)
    points = (points - points.min()) / (np.ptp(points) + 1e-6)
    return np.exp(-np.abs(points[:, None] - points[None, :]) / .25).astype("float32")


def examples(metadata, require_rain_state=True):
    selected = {}
    for label, calendar, state in (("kering", "JJA", "kering"), ("basah", "DJF", "basah")):
        eligible = metadata.loc[metadata.season.eq(calendar)]
        if require_rain_state:
            eligible = eligible.loc[eligible.rain_state.eq(state)]
        measure = eligible.temperature_range if state == "kering" else eligible.rain_sum
        selected[label] = int((measure - measure.median()).abs().idxmin())
    return selected


def hourly_samples(frame, meta, start_hours):
    """Use the same randomly chosen calendar anchors at every phase."""
    rng = np.random.default_rng(SEED)
    valid = meta.loc[meta.start_row + max(start_hours) + WINDOW - 1 < len(frame)]
    last_years = frame.year.to_numpy()[valid.start_row.to_numpy() + max(start_hours) + WINDOW - 1]
    valid = valid.loc[valid.year.to_numpy() == last_years]
    anchors = valid.loc[np.sort(rng.choice(valid.index, size=SAMPLE_PER_GROUP, replace=False))]
    rows = []
    for hour in start_hours:
        for anchor, base in anchors.iterrows():
            start = int(base.start_row) + hour
            rows.append({"group": str(hour), "start_row": start, "anchor_window_id": anchor,
                         "start": frame.time.iloc[start].isoformat()})
    return pd.DataFrame(rows)


def similarity(frame, meta, paper, k):
    rng = np.random.default_rng(SEED)
    samples, metrics = [], []
    series = frame.temperature_2m.to_numpy()
    for key in GROUPS:
        if key == "start_hour":
            sample = hourly_samples(frame, meta, START_HOURS)
            windows = [series[s:s + WINDOW] for s in sample.start_row]
            images = [paper_grayscale(transform(window, k)[0]) / 255 for window in windows]
        else:
            records = []
            for group, members in meta.groupby(key, sort=True):
                ids = np.sort(rng.choice(members.index, size=SAMPLE_PER_GROUP, replace=False))
                for index, row in members.loc[ids].iterrows():
                    records.append({"group": str(group), "start_row": int(row.start_row),
                                    "anchor_window_id": index, "start": row.start})
            sample = pd.DataFrame(records)
            windows = [series[s:s + WINDOW] for s in sample.start_row]
            images = paper[sample.anchor_window_id] / 255
        samples.append(sample.assign(grouping=key))
        labels = sample.group.to_numpy()
        first, second = np.triu_indices(len(sample), k=1)
        within = labels[first] == labels[second]
        for name, matrices in (("RPM paper", np.stack(images)),
                               ("Rekurensi simetris", np.stack([recurrence(window) for window in windows]))):
            flat = matrices.reshape(len(sample), -1)
            distances = pdist(flat, "euclidean")
            inside, outside = distances[within].mean(), distances[~within].mean()
            metrics.append({"grouping": key, "representation": name, "groups": len(set(labels)),
                            "sample_per_group": SAMPLE_PER_GROUP, "seed": SEED, "pixels": flat.shape[1],
                            "pairs_within": within.sum(), "pairs_between": (~within).sum(),
                            "within_l2": inside, "between_l2": outside, "between_over_within": outside / inside,
                            "within_l2_per_sqrt_pixel": inside / np.sqrt(flat.shape[1]),
                            "between_l2_per_sqrt_pixel": outside / np.sqrt(flat.shape[1])})
    return pd.concat(samples, ignore_index=True), pd.DataFrame(metrics)


def correlations(window):
    reference = {key: pd.read_csv(TABLES / filename, index_col="variable")
                 for key, filename in CORRELATION_FILES.items()}
    local = window[[TEMP, HUMIDITY, CLOUD]].corr()
    return pd.DataFrame([{"x": x, "y": y, "pearson_window": local.loc[x, y],
                          **{key: table.loc[x, y] for key, table in reference.items()}}
                         for x, y in combinations(local.columns, 2)])


def grouped_views(meta, shared, limit):
    rows = []
    for key, groups in (("month", range(1, 13)), ("season", SEASONS),
                        ("rain_state", ("kering", "basah"))):
        for group in groups:
            subset = meta.loc[meta[key].eq(group)]
            average = shared[subset.index].mean(axis=0, dtype=np.float64)
            pixels_12h = int(12 / meta.k.iloc[0])
            pixels_24h = int(24 / meta.k.iloc[0])
            rows.append({"grouping": key, "group": str(group), "n": len(subset),
                         "mean_temperature_range_C": subset.temperature_range.mean(),
                         "mean_rain_sum_mm": subset.rain_sum.mean(),
                         "mean_wet_pct": subset.wet_pct.mean(),
                         "temperature_mean_rpm_lag12_abs_z": np.abs(np.diag(average, pixels_12h)).mean(),
                         "temperature_mean_rpm_lag24_abs_z": np.abs(np.diag(average, pixels_24h)).mean(),
                         "temperature_mean_rpm_peak_fraction_of_scale": np.abs(average).max() / limit})
    return pd.DataFrame(rows)


def event_links(frame, meta, shared):
    starts = meta.start_row.to_numpy()
    dates = frame.set_index("time")
    k = int(meta.k.iloc[0])
    adjacent = {variable: np.abs(np.diff(shared[variable][:, 0, :], axis=1))
                for variable in (TEMP, RAIN)}
    rows = []
    for kind, source, variable, metric in (
        ("suhu", ANOMALIES, TEMP, "modified_z"),
        ("hujan", RAIN_DAYS, RAIN, "precipitation_sum"),
    ):
        events = pd.read_csv(source, parse_dates=["time"])
        events = events.loc[events[metric].abs().sort_values(ascending=False, kind="stable").index]
        for rank, item in enumerate(events.itertuples(index=False), start=1):
            stamp = item.time
            marked = stamp if kind == "suhu" else dates.loc[stamp:stamp + pd.Timedelta(hours=23), RAIN].idxmax()
            row = int(dates.index.get_loc(marked))
            index = np.searchsorted(starts, row, side="right") - 1
            covered = index >= 0 and row < starts[index] + WINDOW
            record = {"type": kind, "rank": rank, "source_time": stamp.isoformat(), "marked_time": marked.isoformat(),
                      "source_value": getattr(item, metric), "marked_hour_value": frame[variable].iloc[row],
                      "covered": covered, "window_id": None, "segment": None,
                      "near_event_abs_paa_step_z": None, "pct_steps_at_or_below": None}
            if covered:
                segment = (row - starts[index]) // k
                local = adjacent[variable][index, max(0, segment - 1):segment + 1].max()
                record.update(window_id=index, segment=segment, near_event_abs_paa_step_z=local,
                              pct_steps_at_or_below=(adjacent[variable] <= local).mean() * 100)
            rows.append(record)
    return pd.DataFrame(rows)


def save_figure(fig, filename, caption, mode, manifest):
    path = OUT / "figures" / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    with Image.open(path) as image:
        manifest.append({"file": path.relative_to(OUT).as_posix(), "caption": caption, "mode": mode,
                         "width_px": image.width, "height_px": image.height})
    return path


def show_matrix(ax, matrix, limit=None):
    if limit is None:
        image = ax.imshow(matrix, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    else:
        image = ax.imshow(matrix, cmap=CMAP, norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
                          interpolation="nearest")
    ax.set(xticks=[], yticks=[])
    return image


def gallery_figures(meta, selected, paper, shared, bounds, manifest):
    artifacts = []
    for variable in CONTINUOUS:
        fig, axes = plt.subplots(2, 2, figsize=(6.2, 5.9), layout="constrained")
        fig.suptitle(NAMES[variable])
        for j, (state, index) in enumerate(selected.items()):
            row = meta.loc[index]
            axes[0, j].set_title(f"{row.season} · {row.start[:10]}")
            gray = show_matrix(axes[0, j], paper[variable][index])
            signed = show_matrix(axes[1, j], shared[variable][index], bounds[variable])
        axes[0, 0].set_ylabel("Paper")
        axes[1, 0].set_ylabel("Shared")
        fig.colorbar(gray, ax=axes[0, :], shrink=.7, label="Abu-abu")
        fig.colorbar(signed, ax=axes[1, :], shrink=.7, label="Selisih baku")
        artifacts.append(save_figure(
            fig, f"gallery_{variable}.png", f"{NAMES[variable]} untuk contoh JJA kering dan DJF basah. "
            "Paper (atas), shared (bawah). Sumbu mendatar adalah waktu pembanding.", "paper + shared", manifest))
    return artifacts


def aggregate_figures(meta, shared, bounds, manifest):
    artifacts = []
    for name in CONTINUOUS:
        values, limit = shared[name], bounds[name]
        fig, axes = plt.subplots(3, 4, figsize=(9, 7.3), layout="constrained")
        fig.suptitle(f"Rata-rata RPM bulanan · {NAMES[name]} (shared)")
        for i, ax in enumerate(axes.flat, start=1):
            selected = meta.month.eq(i)
            image = show_matrix(ax, values[selected].mean(axis=0), limit)
            ax.set_title(f"{MONTHS[i-1]} (n={selected.sum()})", fontsize=10)
        fig.colorbar(image, ax=axes, shrink=.72, label="Selisih baku")
        artifacts.append(save_figure(fig, f"monthly_{name}.png",
            f"Rata-rata RPM {NAMES[name]} menurut bulan awal (shared).", "shared", manifest))

        fig, axes = plt.subplots(2, 4, figsize=(9, 4.5), layout="constrained")
        fig.suptitle(f"Rata-rata RPM menurut musim dan hujan · {NAMES[name]} (shared)")
        for s, ax in zip(SEASONS, axes[0]):
            selected = meta.season.eq(s)
            image = show_matrix(ax, values[selected].mean(axis=0), limit)
            ax.set_title(f"{s} (n={selected.sum()})", fontsize=10)
        fig.colorbar(image, ax=axes[0], shrink=.75, label="Selisih baku")
        means = {}
        for state, ax in zip(("kering", "basah"), axes[1]):
            selected = meta.rain_state.eq(state)
            means[state] = values[selected].mean(axis=0)
            image = show_matrix(ax, means[state], limit)
            ax.set_title(f"{state.title()} (n={selected.sum()})", fontsize=10)
        fig.colorbar(image, ax=axes[1, :2], shrink=.75, label="Selisih baku")
        difference = means["basah"] - means["kering"]
        contrast = show_matrix(axes[1, 2], difference, limit)
        axes[1, 2].set_title("Basah − kering", fontsize=10)
        axes[1, 3].axis("off")
        fig.colorbar(contrast, ax=axes[1, 2:], location="right", shrink=.75, label="Selisih antarrata-rata")
        artifacts.append(save_figure(fig, f"groups_{name}.png",
            f"Rata-rata RPM {NAMES[name]} menurut musim kalender dan status hujan (shared). "
            "Panel basah − kering memakai batas warna yang sama.", "shared", manifest))
    return artifacts


def multiscale_figures(metadata, bounds, manifest):
    artifacts = []
    for scale in ("168h", "year"):
        meta = metadata.loc[metadata.scale.eq(scale)].set_index("window_id")
        indices = list(examples(meta, require_rain_state=False).values()) if scale == "168h" else list(meta.index)
        fig, axes = plt.subplots(len(CONTINUOUS), len(indices), figsize=(2.7 * len(indices), 12.7),
                                 layout="constrained", squeeze=False)
        title = "Contoh RPM mingguan" if scale == "168h" else "RPM tahunan dari rerata harian"
        fig.suptitle(f"{title} (shared)")
        for i, variable in enumerate(CONTINUOUS):
            tensor = np.load(tensor_path(scale, variable, "shared"), mmap_mode="r")
            for ax, index in zip(axes[i], indices):
                image = show_matrix(ax, tensor[index], bounds[variable])
                if i == 0:
                    date = meta.loc[index, "start"][:10]
                    ax.set_title(f"{meta.loc[index, 'season']} · {date}" if scale == "168h" else date[:4])
            axes[i, 0].set_ylabel(NAMES[variable], fontsize=9)
            fig.colorbar(image, ax=axes[i], shrink=.66, label="Selisih baku")
        artifacts.append(save_figure(fig, f"scale_{scale}.png", f"{title} (shared) untuk tujuh variabel.",
                                     "shared", manifest))
    return artifacts


def example_figures(frame, meta, selected, shared, bounds, links, manifest):
    artifacts = []
    deltas = shared[TEMP][:, 0, -1]
    k = int(meta.k.iloc[0])
    series = frame[TEMP].to_numpy()
    trends = []
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.1), layout="constrained")
    for i, (direction, index) in enumerate((("Naik", deltas.argmax()), ("Turun", deltas.argmin()))):
        row = meta.loc[index]
        window = series[row.start_row:row.start_row + WINDOW]
        mirror = recurrence(window) - recurrence(-window)
        trends.append({"direction": direction, "window_id": index, "start": row.start, "k": k,
                       "end_minus_start_z": deltas[index], "end_minus_start_C": window[-k:].mean() - window[:k].mean(),
                       "recurrence_mirror_max_abs_difference": np.abs(mirror).max()})
        axes[i, 0].plot(np.arange(WINDOW), window, color="#375a78")
        axes[i, 0].set(title=f"{direction} · {row.start[:10]}", ylabel="Suhu (°C)", xlabel="Jam sejak awal")
        image = show_matrix(axes[i, 1], shared[TEMP][index], bounds[TEMP])
        axes[i, 1].set_title("RPM (shared)")
        axes[i, 2].imshow(recurrence(window), cmap="gray", vmin=0, vmax=1)
        axes[i, 2].set(title="Rekurensi simetris", xticks=[], yticks=[])
    fig.colorbar(image, ax=axes[:, 1], shrink=.7, label="Selisih baku")
    artifacts.append(save_figure(fig, "temperature_direction.png",
        "Dua jendela aktual dengan perubahan suhu terbesar antara blok awal dan akhir. "
        "RPM (shared) memberi tanda selisih. Rekurensi hanya mengukur kemiripan.", "shared + rekurensi", manifest))

    index = selected["basah"]
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.0), layout="constrained")
    fig.suptitle(f"Jendela yang sama · {meta.loc[index, 'start'][:10]} WIB (shared)")
    for ax, variable in zip(axes, (TEMP, HUMIDITY, CLOUD)):
        image = show_matrix(ax, shared[variable][index], bounds[variable])
        ax.set_title(NAMES[variable])
        fig.colorbar(image, ax=ax, orientation="horizontal", shrink=.78, label="Selisih baku")
    artifacts.append(save_figure(fig, "cross_variable.png",
        "Suhu, kelembapan, dan tutupan awan pada waktu yang sama (shared, skala tetap per variabel).",
        "shared", manifest))

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.5), layout="constrained",
                             gridspec_kw={"width_ratios": [1.35, 1]})
    for i, (kind, variable) in enumerate((("suhu", TEMP), ("hujan", RAIN))):
        event = links.loc[links.type.eq(kind) & links.covered].iloc[0]
        row = meta.loc[int(event.window_id)]
        block = frame.iloc[row.start_row:row.start_row + WINDOW]
        hours = np.arange(WINDOW)
        marked = int((pd.Timestamp(event.marked_time) - block.time.iloc[0]).total_seconds() / 3600)
        axes[i, 0].plot(hours, block[variable], color="#375a78")
        axes[i, 0].scatter(marked, block[variable].iloc[marked], color="#ad3f2c", zorder=3)
        axes[i, 0].axvline(marked, color="#ad3f2c", linestyle="--", linewidth=1)
        stamp = pd.Timestamp(event.marked_time)
        axes[i, 0].set(title=f"{stamp:%Y-%m-%d %H:%M} WIB", ylabel=LABELS[variable], xlabel="Jam sejak awal")
        image = show_matrix(axes[i, 1], shared[variable][row.name], bounds[variable])
        axes[i, 1].axhline(event.segment, color="#ad3f2c", linestyle="--", linewidth=.9)
        axes[i, 1].axvline(event.segment, color="#ad3f2c", linestyle="--", linewidth=.9)
        axes[i, 1].set_title(f"RPM {kind} (shared)")
        fig.colorbar(image, ax=axes[i, 1], shrink=.8, label="Selisih baku")
    artifacts.append(save_figure(fig, "event_rpm.png",
        "Kandidat anomali suhu dan jam puncak di hari hujan teratas yang tercakup (shared). "
        "Garis menandai segmen kejadian pada kedua sumbu RPM.", "shared", manifest))
    return artifacts, pd.DataFrame(trends)


def similarity_figure(metrics, manifest):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained", sharey=True)
    positions = np.arange(len(GROUPS))
    for (representation, data), ax in zip(metrics.groupby("representation", sort=False), axes):
        ax.bar(positions - .17, data.within_l2_per_sqrt_pixel, width=.34, color="#456da2", label="Dalam grup")
        ax.bar(positions + .17, data.between_l2_per_sqrt_pixel, width=.34, color="#c07437", label="Antargrup")
        ax.set_title(representation)
        ax.set_xticks(positions, ["Bulan", "Musim", "Basah /\nkering", "Jam\nmulai"])
        ax.legend(fontsize=8, loc="upper left")
        ax.margins(y=.28)
    axes[0].set_ylabel("Jarak L2 / √jumlah piksel")
    return save_figure(fig, "similarity_groups.png",
        "Rata-rata jarak Euclidean citra suhu (RPM paper dan rekurensi), dibagi akar jumlah piksel untuk grafik.",
        "paper + rekurensi", manifest)


def exploratory_grouping(meta, shared, manifest):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    values = shared[TEMP].reshape(len(meta), -1)
    groups = KMeans(n_clusters=3, random_state=SEED, n_init=10).fit_predict(values)
    coords = PCA(n_components=2, random_state=SEED).fit_transform(values)
    table = OUT / "exploratory_grouping.csv"
    pd.DataFrame({"window_id": meta.index, "group": groups, "pc1": coords[:, 0], "pc2": coords[:, 1]}).to_csv(table, index=False)
    fig, ax = plt.subplots(figsize=(6.6, 4.2), layout="constrained")
    for group in np.unique(groups):
        include = groups == group
        ax.scatter(*coords[include].T, s=10, alpha=.65, label=f"Kelompok {group + 1}")
    ax.set(title="K-Means eksploratif pada RPM suhu (shared)", xlabel="Komponen utama 1", ylabel="Komponen utama 2")
    ax.legend()
    plot = save_figure(fig, "exploratory_grouping.png",
        "K-Means eksploratif pada RPM suhu (shared). Kelompok merupakan ringkasan algoritmis "
        "dan tidak menetapkan kelas cuaca alami.", "shared", manifest)
    return [table, plot]


def analysis_tables():
    names = ("window_coverage", "paa_factor_evaluation", "group_profiles", "cross_variable_correlations",
             "temperature_direction", "event_windows", "similarity_distances", "example_windows")
    return {name: pd.read_csv(OUT / f"{name}.csv") for name in names}


def insight_markdown():
    tables = analysis_tables()
    protocol = read_json(OUT / "rpm_protocol.json")
    counts = tables["window_coverage"].query("scale == '48h'").groupby("split").windows.sum()
    profiles = tables["group_profiles"].set_index(["grouping", "group"])
    wet, dry = (profiles.loc[("rain_state", state)] for state in ("basah", "kering"))
    djf, jja = (profiles.loc[("season", key)] for key in ("DJF", "JJA"))
    distances = tables["similarity_distances"].set_index(["grouping", "representation"])
    r = tables["cross_variable_correlations"].set_index(["x", "y"])
    th, tc = r.loc[(TEMP, HUMIDITY)], r.loc[(TEMP, CLOUD)]
    up, down = tables["temperature_direction"].itertuples(index=False)
    links = tables["event_windows"]
    t, p = [links.loc[links.type.eq(kind) & links.covered].iloc[0] for kind in ("suhu", "hujan")]
    max_by_k = tables["paa_factor_evaluation"].query("period == '2022–2024'").groupby("k").rmse.max()
    cases = tables["example_windows"].set_index("role")
    k = protocol["factors"]["48h"]
    limit = protocol["max_pooled_rmse"]
    window_points = int(cases.loc["basah", "matrix_side_px"])
    constants = [
        f"| {NAMES[variable]} | " +
        " | ".join(str(protocol["constant_windows"][variable][scale]) for scale in ("48h", "168h", "year")) + " |"
        for variable in CONTINUOUS
    ]
    comparison = "\n".join(
        f"| {label} | {distances.loc[(group, 'RPM paper'), 'between_over_within']:.3f} | "
        f"{distances.loc[(group, 'Rekurensi simetris'), 'between_over_within']:.3f} |"
        for group, label in GROUPS.items()
    )
    return f"""# Membaca Relative Position Matrix cuaca Bandung

## Panduan visual

- Pilih baris sebagai waktu referensi dan kolom sebagai waktu pembanding. Warna gelap menunjukkan nilai pembanding lebih rendah, warna terang lebih tinggi, dan diagonal menunjukkan selisih nol. Blok berwarna seragam menunjukkan nilai yang tetap atau berubah perlahan.
- Garis atau kotak yang berulang menunjukkan kemungkinan siklus harian. Periksa pengulangan pada selisih 24 jam dan cocokkan dengan deret asli. Baris atau kolom yang tajam menandai perubahan mendadak. Periksa posisinya terhadap waktu kejadian.
- Mode *paper* memetakan setiap gambar ke 0–255 sehingga cocok untuk melihat bentuk. Jendela konstan berwarna abu-abu tengah. Mode *shared* memakai satu batas simetris per variabel dari seluruh jendela dan skala, dengan nol sebagai titik tengah. Warna membandingkan besarnya selisih dalam satuan baku. Besar perubahan dalam °C atau mm dibaca dari tabel atau deret asli.

## Cakupan dan resolusi

Ada {counts["2022–2023"]} / {counts["2024"]} / {counts["2025"]} jendela 48 jam untuk 2022–2023, 2024, dan 2025. Jendela utama mulai pukul 00.00 WIB dan berhenti di batas tahun. Skala mingguan memakai segmen {protocol["factors"]["168h"]} jam. Skala tahunan merata-ratakan data per hari selama {protocol["year_points"]} hari, mengeluarkan 29 Februari agar kalender sejajar, lalu memakai PAA {protocol["annual_paa_days"]} hari. Bulan dan musim mengikuti awal jendela. Musim kalender DJF, MAM, JJA, dan SON adalah kelompok deskriptif. Sesuai Tahap 5, jam basah punya presipitasi > 0 mm. Jendela basah memuat minimal satu jam basah. Jendela kering punya total 0 mm.

Untuk jendela 48 jam, k={k} menghasilkan {window_points} × {window_points} piksel. Batas RMSE gabungan per variabel adalah {limit:.2f} satuan baku pada 2022–2024, setara dengan mempertahankan sekurangnya 75% variasi baku pada setiap variabel nonkonstan. RMSE terburuk pada k=2 adalah {max_by_k.loc[2]:.3f}. Deret 2025 hanya dipakai untuk melaporkan hasil. PAA pada k>1 dapat meratakan hujan singkat, khususnya pada pandangan mingguan dan tahunan. [Cakupan](../output/rpm/window_coverage.csv) · [RMSE dan ukuran citra](../output/rpm/paa_factor_evaluation.csv) · [Protokol](../output/rpm/rpm_protocol.json) · [Mingguan](../output/rpm/figures/scale_168h.png) · [Tahunan](../output/rpm/figures/scale_year.png)

| Variabel | Konstan 48 jam | Konstan 168 jam | Konstan tahunan |
| --- | ---: | ---: | ---: |
{chr(10).join(constants)}

## Temuan

### 1. Suhu mengulang pola harian pada rerata jendela

Citra suhu rata-rata memperlihatkan pita yang berulang. Untuk DJF, rerata selisih absolut pada diagonal berjarak 24 jam adalah **{djf.temperature_mean_rpm_lag24_abs_z:.2f}** satuan baku, dibanding **{djf.temperature_mean_rpm_lag12_abs_z:.2f}** pada 12 jam. Untuk JJA nilainya **{jja.temperature_mean_rpm_lag24_abs_z:.2f}** dan **{jja.temperature_mean_rpm_lag12_abs_z:.2f}**. Rerata dapat menyamarkan jendela yang menyimpang. [Profil grup](../output/rpm/group_profiles.csv) · [Rerata bulanan, shared](../output/rpm/figures/monthly_temperature_2m.png)

### 2. Rentang suhu lebih lebar pada jendela tanpa hujan

Rerata rentang suhu untuk {int(dry.n)} jendela kering adalah **{dry.mean_temperature_range_C:.2f} °C**, dibanding **{wet.mean_temperature_range_C:.2f} °C** pada {int(wet.n)} jendela basah. Profil warna serta panel basah − kering memberi konteks tentang waktu perbedaannya. Kelompok basah mencakup hujan ringan hingga deras. Angka ini merangkum keterkaitan pada grid yang diamati. [Profil grup](../output/rpm/group_profiles.csv) · [Rerata kelompok dan selisih, shared](../output/rpm/figures/groups_temperature_2m.png)

### 3. Suhu dan kelembapan cenderung berlawanan

Pita suhu dan kelembapan pada contoh {cases.loc["basah", "start"][:10]} memiliki tanda yang sering berlawanan. Pearson jendela itu adalah **{th.pearson_window:.3f}**, dibanding **{th.pearson:.3f}** untuk seluruh jam dan **{th.pearson_residual:.3f}** setelah rerata bulan dan jam dikurangi. Korelasi suhu–awan pada seluruh jam adalah **{tc.pearson:.3f}**. Satu jendela membantu membaca pola lokal. Warna antarvariabel memakai batas masing-masing. [Korelasi contoh](../output/rpm/cross_variable_correlations.csv) · [Korelasi Tahap 5](../output/tables/correlation_pearson.csv) · [Panel serempak, shared](../output/rpm/figures/cross_variable.png)

### 4. Tanda perubahan suhu terbaca, sedangkan pemisahan grup bergantung pada pengelompokan

Selisih suhu dari blok awal ke akhir adalah **{up.end_minus_start_C:+.2f} °C** dan **{down.end_minus_start_C:+.2f} °C** pada dua contoh aktual. Uji membalik tanda suhu pada contoh tersebut mengubah rekurensi simetris paling banyak {max(up.recurrence_mirror_max_abs_difference, down.recurrence_mirror_max_abs_difference):.2g} pada skala 0–1. Uji itu mengisolasi hilangnya arah dari rekurensi.

Rasio jarak Euclidean antargrup terhadap dalam grup dihitung dari {SAMPLE_PER_GROUP} citra suhu per grup dengan benih {SEED}. Nilai mendekati satu berarti kedua rerata hampir sama. Pengujian jam mulai menggunakan jendela bergeser 00.00, 06.00, 12.00, dan 18.00 WIB pada tanggal jangkar yang sama. Karena jendela bergeser bertumpang tindih, rasio bersifat deskriptif.

| Grup | RPM paper | Rekurensi simetris |
| --- | ---: | ---: |
{comparison}

Perbedaan terbesar tampak pada jam mulai. Rasio musim kalender mendekati satu pada kedua representasi.

[Contoh arah, shared dan rekurensi](../output/rpm/figures/temperature_direction.png) · [Jarak dan jumlah pasangan](../output/rpm/similarity_distances.csv) · [Sampel](../output/rpm/similarity_sample.csv) · [Grafik jarak](../output/rpm/figures/similarity_groups.png)

### 5. Perubahan tajam terlihat di sekitar kandidat kejadian

Pada kandidat suhu {t.marked_time[:16].replace("T", " ")} WIB (skor z termodifikasi **{t.source_value:.2f}**), langkah baku terbesar yang mengapit segmen bertanda adalah **{t.near_event_abs_paa_step_z:.2f}**, setidaknya sebesar {t.pct_steps_at_or_below:.1f}% langkah suhu. Pada jam puncak {p.marked_time[:16].replace("T", " ")} WIB, total hari mencapai **{p.source_value:.1f} mm**. Langkah terbesar di dekat segmen bertanda setidaknya sebesar **{p.pct_steps_at_or_below:.1f}%** langkah hujan. Garis pada citra menandai segmen kejadian. Kandidat suhu dan hari hujan teratas berasal dari Tahap 5. Nilai ekstrem dalam grid memerlukan konteks lokal untuk ditafsirkan. [Indeks kejadian](../output/rpm/event_windows.csv) · [Kandidat suhu](../output/tables/temperature_anomaly_candidates.csv) · [Hari hujan teratas](../output/tables/top_rain_days.csv) · [Kejadian bertanda, shared](../output/rpm/figures/event_rpm.png)

Data Open-Meteo mewakili satu titik grid di sekitar Bandung. Analisis ini bersifat deskriptif. Pembandingan antarperiode mencakup empat tahun dan setiap citra dibakukan dalam jendelanya sendiri.
"""


def run(grouping=False):
    check_manifest("visualization_manifest.json")
    (OUT / "figures").mkdir(exist_ok=True)
    frame = load_clean()
    metadata = pd.read_csv(OUT / "window_metadata.csv")
    meta = metadata.loc[metadata.scale.eq("48h")].set_index("window_id")
    protocol = read_json(OUT / "rpm_protocol.json")
    k, bounds = protocol["factors"]["48h"], protocol["shared_abs_max"]
    shared, paper = ({name: np.load(tensor_path("48h", name, mode), mmap_mode="r") for name in CONTINUOUS}
                     for mode in ("shared", "paper"))
    chosen = examples(meta)
    cross_start = meta.loc[chosen["basah"], "start_row"]
    cross = correlations(frame.iloc[cross_start:cross_start + WINDOW])
    samples, distances = similarity(frame, meta, paper[TEMP], k)
    links = event_links(frame, meta, shared)
    grouped = grouped_views(meta, shared[TEMP], bounds[TEMP])
    example_table = meta.loc[list(chosen.values())].assign(role=list(chosen)).reset_index()
    figures = []
    artifacts, trends = example_figures(frame, meta, chosen, shared, bounds, links, figures)
    artifacts += gallery_figures(meta, chosen, paper, shared, bounds, figures)
    artifacts += aggregate_figures(meta, shared, bounds, figures)
    artifacts += multiscale_figures(metadata, bounds, figures)
    artifacts.append(similarity_figure(distances, figures))
    for name, table in (("example_windows", example_table), ("group_profiles", grouped),
                        ("cross_variable_correlations", cross), ("similarity_sample", samples),
                        ("similarity_distances", distances), ("temperature_direction", trends),
                        ("event_windows", links)):
        path = OUT / f"{name}.csv"
        table.to_csv(path, index=False, float_format="%.10g")
        artifacts.append(path)
    if grouping:
        artifacts.extend(exploratory_grouping(meta, shared, figures))

    insight = REPORTS / "09_rpm_insight.md"
    insight.write_text(insight_markdown(), encoding="utf-8")
    artifacts.append(insight)
    figure_manifest = OUT / "figure_manifest.json"
    for entry in figures:
        entry["sha256"] = sha256(OUT / entry["file"])
    json_write(figure_manifest, {"dpi": 300, "figures": figures})
    artifacts.append(figure_manifest)
    json_write(OUT / "insight_manifest.json", {
        "status": "passed", "exploratory_grouping": grouping,
        "inputs": manifest_entries([CLEAN, Path(__file__), OUT / "visualization_manifest.json",
                                    ANOMALIES, RAIN_DAYS, *(TABLES / name for name in CORRELATION_FILES.values())]),
        "artifacts": manifest_entries(artifacts),
    })
    print(f"RPM INSIGHT: {len(figures)} gambar 300 dpi, tabel bukti, dan laporan interpretasi.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exploratory-grouping", action="store_true")
    run(parser.parse_args().exploratory_grouping)
