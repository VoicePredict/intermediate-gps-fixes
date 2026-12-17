"""Matched continuous-coordinate retrieval and independent scoring."""

import math
from collections import defaultdict
import numpy as np
import pandas as pd
from geometry import local_xy, haversine_m, resample_path


def minute_vote(
    squared_distance: np.ndarray,
    candidate_trip_ids: np.ndarray,
    candidate_regions: np.ndarray,
    sigma_cells: float,
    top_k: int,
) -> tuple[int, float, int, float]:
    """Apply the frozen deterministic-ID candidate and region tie rules."""
    squared = np.asarray(squared_distance, dtype=float)
    distance_tolerance = mass_tolerance = 1e-12
    scores = -0.5 * squared / max(float(sigma_cells) ** 2, 1e-12)
    scores -= float(scores.max())
    posterior = np.exp(scores)
    posterior /= float(posterior.sum())
    # Group distances that differ only at floating-point noise scale, then
    # apply the declared immutable-ID rule inside each numerical tie group.
    raw_order = np.argsort(squared, kind="mergesort")
    ordered_positions: list[int] = []
    start = 0
    identifiers = candidate_trip_ids.astype(str)
    while start < len(raw_order):
        reference = float(squared[raw_order[start]])
        stop = start + 1
        while (
            stop < len(raw_order)
            and float(squared[raw_order[stop]]) - reference <= distance_tolerance
        ):
            stop += 1
        group = raw_order[start:stop]
        ordered_positions.extend(
            sorted(map(int, group), key=lambda position: str(identifiers[position]))
        )
        start = stop
    order = np.asarray(ordered_positions, dtype=int)
    selected = order[: min(int(top_k), len(order))]
    mass_parts: dict[int, list[float]] = {}
    for position in selected:
        region = int(candidate_regions[position])
        mass_parts.setdefault(region, []).append(float(posterior[position]))
    mass = {region: math.fsum(values) for region, values in mass_parts.items()}
    largest = max(mass.values())
    emitted = min(
        region for region, value in mass.items() if largest - value <= mass_tolerance
    )
    boundary = float(squared[selected[-1]])
    return emitted, float(mass[emitted]), int(len(selected)), boundary


def states(prefix, arm):
    if arm == "full":
        return resample_path(prefix, 32) / 800.0
    if arm == "first_last":
        return prefix[[0, -1]] / 800.0
    return prefix[-1:] / 800.0


def vote(patterns, query, ids, labels, minutes):
    d = np.square(patterns - query).sum(2).mean(1)
    if minutes:
        return minute_vote(d, ids, labels, 2.5, 10)[0]
    scores = -0.5 * d / 2.5**2
    weights = np.exp(scores - scores.max())
    weights /= weights.sum()
    mass = defaultdict(float)
    for i in np.lexsort((ids, d))[:10]:
        mass[labels[i]] += weights[i]
    return min(mass, key=lambda k: (-mass[k], k))


def retrieve(train, test, arm, minutes):
    grouped = defaultdict(list)
    for c in train:
        grouped[c["user_id"], c["stage"]].append(c)
    index = {
        k: (
            np.stack([states(c["prefix"], arm) for c in g]),
            np.array([c["trip_id"] for c in g]),
            np.array([c["target"] for c in g]),
        )
        for k, g in grouped.items()
    }
    predictions = []
    for c in test:
        pool = index.get((c["user_id"], c["stage"]))
        if pool is None:
            predictions.append(-1)
        else:
            patterns, ids, labels = pool
            predictions.append(
                vote(patterns, states(c["prefix"], arm), ids, labels, minutes)
            )
    return predictions


def score(test, predicted, cat):
    groups = dict(tuple(cat.groupby("user_id")))
    rows = []
    assert len(test) == len(predicted)
    for c, k in zip(test, predicted):
        uid = c["user_id"]
        centers = groups[uid]
        lon, lat = c["endpoint"]
        origin = centers.iloc[0]
        x, y = local_xy(np.array([lon]), np.array([lat]), origin.lon0, origin.lat0)[0]
        dist = np.hypot(
            centers.center_x_m.to_numpy() - x, centers.center_y_m.to_numpy() - y
        )
        ok = np.flatnonzero(dist <= centers.radius_q90_m.to_numpy())
        truth = centers.index[ok[np.argmin(dist[ok])]] if len(ok) else -1
        error = np.inf
        if k >= 0:
            row = cat.iloc[k]
            assert row.user_id == uid
            error = haversine_m(lon, lat, row.medoid_lon, row.medoid_lat)
        rows.append(
            (
                uid,
                c["trip_id"],
                c["stage"],
                k,
                int(k >= 0 and k == truth),
                int(error <= 200),
                int(error <= 1000),
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "trip_id",
            "stage",
            "class_id",
            "hit_r90_all",
            "within_200m",
            "within_1000m",
        ],
    )
