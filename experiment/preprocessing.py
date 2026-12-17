#!/usr/bin/env python3
"""Prepare complete GeoLife PLT files without introducing trip segmentation."""

from __future__ import annotations

import csv
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from geometry import local_xy


EARTH_RADIUS_M = 6_371_008.8


def haversine_segments_m(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    if len(lon) < 2:
        return np.empty(0, dtype=float)
    lon1 = np.radians(lon[:-1])
    lon2 = np.radians(lon[1:])
    lat1 = np.radians(lat[:-1])
    lat2 = np.radians(lat[1:])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def load_labels(user_dir: Path) -> pd.DataFrame:
    path = user_dir / "labels.txt"
    if not path.exists():
        return pd.DataFrame(columns=["start", "end", "mode"])
    labels = pd.read_csv(path, sep="\t")
    labels.columns = [
        str(col).strip().lower().replace(" ", "_") for col in labels.columns
    ]
    labels = labels.rename(
        columns={
            "start_time": "start",
            "end_time": "end",
            "transportation_mode": "mode",
        }
    )
    labels["start"] = pd.to_datetime(
        labels["start"], format="%Y/%m/%d %H:%M:%S", errors="coerce"
    )
    labels["end"] = pd.to_datetime(
        labels["end"], format="%Y/%m/%d %H:%M:%S", errors="coerce"
    )
    labels["mode"] = (
        labels["mode"].fillna("unknown").astype(str).str.strip().str.lower()
    )
    return labels.dropna(subset=["start", "end"])[["start", "end", "mode"]].reset_index(
        drop=True
    )


def read_plt(path: Path) -> tuple[pd.DataFrame, int]:
    rows: list[tuple[float, float, float, datetime]] = []
    raw_line_count = 0
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        for _ in range(6):
            next(reader, None)
        for fields in reader:
            raw_line_count += 1
            if len(fields) < 7:
                continue
            try:
                latitude = float(fields[0])
                longitude = float(fields[1])
                altitude = float(fields[3])
                timestamp = datetime.fromisoformat(f"{fields[5]} {fields[6]}")
            except (TypeError, ValueError):
                continue
            if not (-90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0):
                continue
            rows.append((latitude, longitude, altitude, timestamp))
    return (
        pd.DataFrame(
            rows, columns=["latitude", "longitude", "altitude_ft", "datetime"]
        ),
        raw_line_count,
    )


def labelled_modes(times: pd.Series, labels: pd.DataFrame) -> tuple[list[str], float]:
    assigned = np.full(len(times), "unknown", dtype=object)
    if labels.empty or len(times) == 0:
        return assigned.tolist(), 0.0
    values = times.to_numpy(dtype="datetime64[ns]")
    ordered = labels.sort_values(["start", "end"]).reset_index(drop=True)
    starts = ordered["start"].to_numpy(dtype="datetime64[ns]")
    ends = ordered["end"].to_numpy(dtype="datetime64[ns]")
    modes = ordered["mode"].astype(str).to_numpy()
    positions = np.searchsorted(starts, values, side="right") - 1
    valid = positions >= 0
    valid_positions = positions[valid]
    valid_indices = np.flatnonzero(valid)
    overlaps = values[valid] <= ends[valid_positions]
    assigned[valid_indices[overlaps]] = modes[valid_positions[overlaps]]
    known_share = float(np.mean(assigned != "unknown")) if len(assigned) else 0.0
    return assigned.tolist(), known_share


def overlapping_label_modes(
    start: datetime | pd.Timestamp,
    end: datetime | pd.Timestamp,
    labels: pd.DataFrame,
) -> list[str]:
    """Return modes whose inclusive label intervals overlap a file interval.

    This file-level operation is deliberately independent of GPS sampling.  A
    label can overlap the interval between two recorded points even when no
    point timestamp falls inside the label interval.
    """
    if labels.empty:
        return []
    start_time = pd.Timestamp(start)
    end_time = pd.Timestamp(end)
    overlaps = (labels["start"] <= end_time) & (labels["end"] >= start_time)
    return sorted(set(labels.loc[overlaps, "mode"].astype(str)))


def even_indices(length: int, maximum: int) -> np.ndarray:
    if length <= maximum:
        return np.arange(length, dtype=int)
    idx = np.unique(np.rint(np.linspace(0, length - 1, maximum)).astype(int))
    if idx[0] != 0:
        idx = np.insert(idx, 0, 0)
    if idx[-1] != length - 1:
        idx = np.append(idx, length - 1)
    return idx


def dominant_known_mode(modes: list[str]) -> str:
    counts = Counter(mode for mode in modes if mode != "unknown")
    if not counts:
        return "unknown"
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def inspect_trip(
    path: Path,
    user_id: int,
    labels: pd.DataFrame,
    cfg: dict,
    raw_root: Path,
) -> tuple[dict | None, dict]:
    frame, raw_line_count = read_plt(path)
    audit: dict[str, object] = {
        "user_id": user_id,
        "source_file": path.relative_to(raw_root).as_posix(),
        "source_stem": path.stem,
        "raw_points": raw_line_count,
        "valid_points": int(len(frame)),
        "invalid_rows": int(raw_line_count - len(frame)),
        "status": "eligible",
        "reason": "retained",
    }
    if len(frame) == 0:
        audit.update(status="excluded", reason="no_valid_points")
        return None, audit

    times_ns = frame["datetime"].astype("int64").to_numpy()
    delta_s = np.diff(times_ns) / 1e9
    duration_s = float(
        (frame["datetime"].iloc[-1] - frame["datetime"].iloc[0]).total_seconds()
    )
    lon = frame["longitude"].to_numpy(dtype=float)
    lat = frame["latitude"].to_numpy(dtype=float)
    segment_m = haversine_segments_m(lon, lat)
    positive = delta_s > 0
    speed_mps = np.full(len(delta_s), np.nan, dtype=float)
    speed_mps[positive] = segment_m[positive] / delta_s[positive]
    start_time = frame["datetime"].iloc[0]
    end_time = frame["datetime"].iloc[-1]
    modes, labelled_share = labelled_modes(frame["datetime"], labels)
    known_modes = sorted(set(mode for mode in modes if mode != "unknown"))
    interval_modes = overlapping_label_modes(start_time, end_time, labels)
    non_ground = sorted(set(interval_modes).intersection(set(cfg["non_ground_modes"])))

    audit.update(
        start_datetime=start_time.isoformat(),
        end_datetime=end_time.isoformat(),
        duration_s=duration_s,
        labelled_point_share=labelled_share,
        known_modes="|".join(known_modes),
        non_ground_modes="|".join(non_ground),
        duplicate_or_nonpositive_time_steps=int((delta_s <= 0).sum()),
        max_recording_gap_s=float(np.max(delta_s)) if len(delta_s) else 0.0,
        path_length_m=float(segment_m.sum()),
        max_implied_speed_mps=(
            float(np.nanmax(speed_mps)) if np.isfinite(speed_mps).any() else np.nan
        ),
    )
    if len(frame) < int(cfg["min_points_per_trajectory"]):
        audit.update(status="excluded", reason="too_few_valid_points")
        return None, audit
    if duration_s < float(cfg["min_duration_seconds"]):
        audit.update(status="excluded", reason="duration_below_minimum")
        return None, audit
    if bool(cfg["exclude_entire_trajectory_if_any_label_is_non_ground"]) and non_ground:
        audit.update(status="excluded", reason="whole_trajectory_non_ground_overlap")
        return None, audit

    idx = even_indices(len(frame), int(cfg["max_points_after_even_downsampling"]))
    selected = frame.iloc[idx]
    start = frame["datetime"].iloc[0]
    record = {
        "user_id": int(user_id),
        "trip_id": path.stem,
        "source_file": path.relative_to(raw_root).as_posix(),
        "start_datetime": start.isoformat(),
        "end_datetime": frame["datetime"].iloc[-1].isoformat(),
        "mode": dominant_known_mode(modes),
        "known_modes": known_modes,
        "labelled_point_share": labelled_share,
        "raw_points": int(raw_line_count),
        "valid_points": int(len(frame)),
        "trajlen": int(len(selected)),
        "wgs_seq": [
            [float(lon_value), float(lat_value)]
            for lon_value, lat_value in zip(selected["longitude"], selected["latitude"])
        ],
        "time_seq_s": (
            (selected["datetime"] - start).dt.total_seconds().astype(float).tolist()
        ),
        "path_length_m": float(segment_m.sum()),
        "max_recording_gap_s": audit["max_recording_gap_s"],
        "max_implied_speed_mps": audit["max_implied_speed_mps"],
        "duplicate_or_nonpositive_time_steps": audit[
            "duplicate_or_nonpositive_time_steps"
        ],
    }
    return record, audit


def split_labels(
    n: int, outer_fraction: float, validation_fraction: float
) -> list[str]:
    n_outer = min(n - 1, max(1, int(math.floor(n * outer_fraction))))
    n_val = max(1, int(round(n_outer * validation_fraction)))
    n_fit = max(1, n_outer - n_val)
    return (
        ["fit"] * n_fit + ["validation"] * (n_outer - n_fit) + ["test"] * (n - n_outer)
    )


def user_origins(train: pd.DataFrame) -> dict[int, tuple[float, float]]:
    origins: dict[int, tuple[float, float]] = {}
    for user_id, group in train.groupby("user_id", sort=True):
        points = np.asarray(
            [point for seq in group["wgs_seq"] for point in seq], dtype=float
        )
        origins[int(user_id)] = (
            float(np.median(points[:, 0])),
            float(np.median(points[:, 1])),
        )
    return origins


def add_local_sequences(
    frame: pd.DataFrame, origins: dict[int, tuple[float, float]]
) -> pd.DataFrame:
    out = frame.copy()
    local_sequences = []
    for row in out.itertuples(index=False):
        lon0, lat0 = origins[int(row.user_id)]
        seq = np.asarray(row.wgs_seq, dtype=float)
        local_sequences.append(local_xy(seq[:, 0], seq[:, 1], lon0, lat0).tolist())
    out["local_seq"] = local_sequences
    return out
