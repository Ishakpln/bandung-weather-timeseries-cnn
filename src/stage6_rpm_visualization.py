"""Build deterministic RPM tensors and the window index for Bandung."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from common import (CONTINUOUS, PROCESSED, ROOT, json_write, load_clean, raw_argument,
                    read_json, require_previous, resolve_raw, sha256)
from rpm import paa, paper_grayscale, position_matrix, zscore

OUT = ROOT / "output" / "rpm"
CLEAN = PROCESSED / "bandung_weather_hourly_clean.csv"
WINDOW = 48
WEEK = 168
WEEK_K = 6
YEAR_K = 7
FACTORS = (1, 2, 3, 4, 6)
MAX_RMSE = 0.5
SEASONS = ("DJF", "MAM", "JJA", "SON")
SCALES = ("48h", "168h", "year")
MODES = ("paper", "shared")


def tensor_path(scale, variable, mode):
    folder = OUT if scale == "48h" else OUT / scale
    return folder / f"rpm_{variable}_{mode}.npy"


def season(month):
    return SEASONS[(month % 12) // 3]


def split(year):
    return "2022–2023" if year <= 2023 else str(year)


def select_factor(windows, years):
    """Require >=75% retained standardized variance for each variable in 2022–2024."""
    rows = []
    for period, include in (("2022–2024", years <= 2024), ("2025", years == 2025)):
        for variable, samples in zip(CONTINUOUS, windows[include].transpose(2, 0, 1)):
            standardized = [z for sample in samples for z, constant in [zscore(sample)] if not constant]
            for k in FACTORS:
                errors = [np.mean((z - np.repeat(paa(z, k), k)[:WINDOW]) ** 2)
                          for z in standardized]
                m = math.ceil(WINDOW / k)
                rows.append({"period": period, "variable": variable, "k": k, "side_px": m,
                             "pixels": m * m, "n_nonconstant": len(errors),
                             "rmse": np.sqrt(np.mean(errors)) if errors else 0.0,
                             "window_rmse_p90": np.quantile(np.sqrt(errors), .90) if errors else 0.0})
    scores = pd.DataFrame(rows)
    tuning = scores[scores.period.eq("2022–2024")].groupby("k").rmse.max()
    return int(tuning[tuning <= MAX_RMSE].index.max()), scores


def windows(frame):
    """Partition the hourly grid by year and build all three views."""
    samples = {scale: [] for scale in SCALES}
    metadata, coverage = [], []
    for year, annual in frame.groupby(frame.time.dt.year):
        daily = annual.set_index("time")[CONTINUOUS].resample("D").mean()
        daily = daily.loc[~((daily.index.month == 2) & (daily.index.day == 29))]
        for scale, width in (("48h", WINDOW), ("168h", WEEK), ("year", len(annual))):
            count = len(annual) // width
            for begin in range(0, count * width, width):
                block = annual.iloc[begin:begin + width]
                values = daily.to_numpy() if scale == "year" else block[CONTINUOUS].to_numpy()
                index = len(samples[scale])
                samples[scale].append(values)
                start, end = block.time.iloc[[0, -1]]
                wet_pct = block.precipitation.gt(0).mean() * 100
                metadata.append({
                    "scale": scale, "window_id": index, "split": split(year),
                    "start_row": int(block.index[0]), "start": start.isoformat(), "end": end.isoformat(),
                    "month": start.month, "year": year, "start_hour": start.hour,
                    "season": season(start.month), "input_points": len(values), "hourly_span": width,
                    "temperature_mean": block.temperature_2m.mean(),
                    "temperature_range": block.temperature_2m.max() - block.temperature_2m.min(),
                    "temperature_std": block.temperature_2m.std(ddof=0),
                    "humidity_mean": block.relative_humidity_2m.mean(),
                    "rain_sum": block.precipitation.sum(), "wet_pct": wet_pct,
                    "cloud_mean": block.cloud_cover.mean(), "wind_mean": block.wind_speed_10m.mean(),
                    "rain_state": "basah" if wet_pct > 0 else "kering",
                })
            coverage.append({
                "scale": scale, "year": year, "split": split(year), "rows": len(annual),
                "windows": count, "tail_hours": len(annual) - count * width,
                "leap_day_hours_excluded_from_rpm": len(annual) - len(daily) * 24 if scale == "year" else 0,
            })
    return {scale: np.stack(values) for scale, values in samples.items()}, pd.DataFrame(metadata), pd.DataFrame(coverage)


def manifest_entries(paths):
    return {Path(path).relative_to(ROOT).as_posix(): sha256(path) for path in paths}


def check_manifest(name):
    manifest = read_json(OUT / name)
    if manifest["status"] != "passed":
        raise RuntimeError(f"Manifest gagal: {name}")
    for item in ("inputs", "artifacts"):
        for path, digest in manifest[item].items():
            if not (ROOT / path).is_file() or sha256(ROOT / path) != digest:
                raise RuntimeError(f"Artefak hilang atau berubah: {path}")
    return manifest


def run(raw=None):
    raw = resolve_raw(raw)
    require_previous(6, raw)
    frame = load_clean()
    if not frame.time.diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Grid waktu tidak lengkap atau tidak berurutan.")
    for scale in SCALES:
        tensor_path(scale, CONTINUOUS[0], "paper").parent.mkdir(parents=True, exist_ok=True)
    samples, metadata, coverage = windows(frame)
    chosen_k, scores = select_factor(samples["48h"], metadata.loc[metadata.scale.eq("48h"), "year"].to_numpy())
    factors = {"48h": chosen_k, "168h": WEEK_K, "year": YEAR_K}
    metadata["k"] = metadata.scale.map(factors)
    metadata["matrix_side_px"] = np.ceil(metadata.input_points / metadata.k).astype(int)
    artifacts = [OUT / "window_metadata.csv", OUT / "window_coverage.csv",
                 OUT / "paa_factor_evaluation.csv", OUT / "rpm_protocol.json"]
    bounds, constants = {}, {}
    for column, variable in enumerate(CONTINUOUS):
        matrices = {}
        constants[variable] = {}
        for scale, values in samples.items():
            transforms = [zscore(sample) for sample in values[:, :, column]]
            matrices[scale] = np.stack([position_matrix(paa(z, factors[scale])) for z, _ in transforms])
            flags = [constant for _, constant in transforms]
            label = f"constant_window_{variable}"
            if label not in metadata:
                metadata[label] = False
            metadata.loc[metadata.scale.eq(scale), label] = flags
            constants[variable][scale] = sum(flags)
        bounds[variable] = max(float(np.abs(matrix).max()) for matrix in matrices.values()) or 1.0
        for scale, matrix in matrices.items():
            # Shared tensors store signed standardized differences. The common
            # display bound is applied only when rendering the data.
            data = {"paper": np.stack([paper_grayscale(image) for image in matrix]), "shared": matrix}
            for mode, tensor in data.items():
                path = tensor_path(scale, variable, mode)
                np.save(path, tensor.astype(np.float32), allow_pickle=False)
                artifacts.append(path)
    metadata.to_csv(artifacts[0], index=False, float_format="%.10g")
    coverage.to_csv(artifacts[1], index=False)
    scores.to_csv(artifacts[2], index=False, float_format="%.10g")
    json_write(artifacts[3], {
        "observations": len(frame), "factors": factors, "factor_candidates": list(FACTORS),
        "factor_selection_period": [2022, 2023, 2024], "max_pooled_rmse": MAX_RMSE,
        "shared_abs_max": bounds, "constant_windows": constants,
        "wet_hour_mm_gt": 0, "wet_window_wet_pct_gt": 0, "dry_window_rain_sum_mm_eq": 0,
        "season_months": {s: [m for m in range(1, 13) if season(m) == s] for s in SEASONS},
        "year_points": 365, "annual_paa_days": YEAR_K, "year_excludes_feb29": True,
    })
    json_write(OUT / "visualization_manifest.json", {
        "status": "passed",
        "inputs": manifest_entries([raw, CLEAN, Path(__file__), Path(__file__).with_name("rpm.py"),
                                    Path(__file__).with_name("common.py"), ROOT / "references" / "RPMCNN.pdf"]),
        "artifacts": manifest_entries(artifacts),
    })
    print(f"RPM VISUAL: {len(metadata)} jendela tiga skala, k={chosen_k} untuk jendela 48 jam.", flush=True)


if __name__ == "__main__":
    args = raw_argument(__doc__).parse_args()
    run(args.raw)
