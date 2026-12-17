"""Frozen numerical rules and explicitly separate full/two-fix input paths."""

from pathlib import Path
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from geometry import local_xy, resample_path


class StreamBuffer:
    """Stores received valid (seconds, lon, lat) triples, not their future tail."""

    def __init__(self, arm):
        assert arm in ("full", "first_last")
        self.arm, self.count = arm, 0
        self.data = bytearray()

    def accept(self, triple_bytes):
        assert len(triple_bytes) == 24
        if self.arm == "full" or self.count < 2:
            self.data.extend(triple_bytes)
        else:
            self.data[24:48] = triple_bytes
        self.count += 1

    def array(self):
        return np.frombuffer(self.data, dtype="<f8").reshape(-1, 3)


def projected(buffer, arm, origin):
    a = np.frombuffer(buffer, dtype="<f8").reshape(-1, 3)
    if arm == "first_last":
        assert len(a) <= 2, "Reduced branch must never receive the full prefix"
    elif len(a) > 200:
        a = a[np.rint(np.linspace(0, len(a) - 1, 200)).astype(int)]
    return local_xy(a[:, 1], a[:, 2], *origin)


def representation(buffer, arm, origin):
    xy = projected(buffer, arm, origin)
    return (resample_path(xy, 32) if arm == "full" else xy) / 800.0


def features(buffer, arm, origin, scale):
    xy = projected(buffer, arm, origin).astype(np.float32) / np.asarray(
        scale, np.float32
    )
    delta = np.vstack([np.zeros((1, 2), np.float32), np.diff(xy, axis=0)])
    progress = np.linspace(0, 1, len(xy), dtype=np.float32)
    if len(xy) == 1:
        progress[:] = 1
    return np.column_stack([xy, delta, progress]).astype(np.float32)


def emit(squared, identifiers, regions):
    """Same fixed-minute Gaussian/top-10/tolerances as the frozen experiment.

    Numerical port of raw-prefix-fixed-time.emit_region; validated against all
    saved predictions and an independent scalar sorting/voting implementation.
    """
    scores = -0.5 * squared / (2.5**2)
    scores -= scores.max()
    posterior = np.exp(scores)
    posterior /= posterior.sum()
    raw_order = np.argsort(squared, kind="mergesort")
    ordered, start = [], 0
    while start < len(raw_order):
        reference = float(squared[raw_order[start]])
        stop = start + 1
        while (
            stop < len(raw_order)
            and float(squared[raw_order[stop]]) - reference <= 1e-12
        ):
            stop += 1
        ordered.extend(
            sorted(map(int, raw_order[start:stop]), key=lambda i: str(identifiers[i]))
        )
        start = stop
    parts = {}
    for i in ordered[:10]:
        parts.setdefault(int(regions[i]), []).append(float(posterior[i]))
    masses = {k: math.fsum(v) for k, v in parts.items()}
    high = max(masses.values())
    return min(k for k, v in masses.items() if high - v <= 1e-12)


def retrieve(query, index, medoids):
    squared = np.square(index["patterns"] - query).sum(2).mean(1)
    region = emit(squared, index["ids"], index["regions"])
    return region, medoids[region]


def load_gru(path, catalogue, cfg):
    import torch
    from recurrent import DestinationGRU

    model = DestinationGRU(
        int(catalogue.class_user_index.max()) + 1, len(catalogue), 64, 8, False, 0.15
    )
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def tensor_input(x, user_index):
    import torch

    return (
        torch.from_numpy(x)[None],
        torch.tensor([len(x)], dtype=torch.long),
        torch.tensor([user_index], dtype=torch.long),
    )


def classify(model, tensors, class_users, locations, regions):
    k = int(model(*tensors, class_users).argmax(1).item())
    return int(regions[k]), locations[k]
