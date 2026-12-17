"""Chronological splits and train-only personal catalogue from GeoLife 1.3."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from preprocessing import (
    inspect_trip,
    load_labels,
    read_plt,
    split_labels,
    user_origins,
    add_local_sequences,
)
from catalogue import build_catalogue, endpoint_catalogue_assignment
from geometry import local_xy, prefix_cutoff
from features import features, time_prefix

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads(Path(__file__).with_name("settings.json").read_text())


def prepare(root, cohort, out):
    rows = []
    assert not set(CFG["evaluation"]).intersection(CFG["discovery"])
    for uid in CFG[cohort]:
        folder = root / "Data" / f"{uid:03d}"
        labels = load_labels(folder)
        records = []
        for path in sorted((folder / "Trajectory").glob("*.plt")):
            record, _ = inspect_trip(path, uid, labels, CFG["filter"], root)
            if record:
                records.append(record)
        assert len(records) >= 40, folder
        records.sort(key=lambda r: (r["start_datetime"], r["trip_id"]))
        for r, split in zip(records, split_labels(len(records), 0.75, 0.2)):
            r["split"] = split
            rows.append(r)
        print(cohort, uid, len(records), flush=True)
    data = pd.DataFrame(rows)
    if cohort == "discovery":
        train, test = data[data.split == "fit"], data[data.split == "validation"]
    else:
        train, test = data[data.split != "test"], data[data.split == "test"]
    assert (len(train), len(test)) == (
        (4370, 1475) if cohort == "evaluation" else (2712, 682)
    )
    for uid, g in train.groupby("user_id"):
        assert g.end_datetime.max() < test[test.user_id == uid].start_datetime.min()
    origins = user_origins(train)
    train, test = [add_local_sequences(part, origins) for part in (train, test)]
    scales = {
        u: np.maximum(np.concatenate(g.local_seq.to_list()).std(0), 1.0)
        for u, g in train.groupby("user_id")
    }
    cat = (
        build_catalogue(train, 200.0, [0.8, 0.9, 0.95], 1)
        .sort_values(["user_id", "center_id"])
        .reset_index(drop=True)
    )
    users = {u: i for i, u in enumerate(sorted(train.user_id.unique()))}
    cat["class_id"] = np.arange(len(cat))
    cat["class_user_index"] = cat.user_id.map(users)
    labels = endpoint_catalogue_assignment(train, cat)
    mapping = {(r.user_id, r.center_id): r.class_id for r in cat.itertuples()}
    out.mkdir(parents=True, exist_ok=True)
    norms = {str(u): dict(origin=origins[u], scale=scales[u].tolist()) for u in users}
    (out / "normalization.json").write_text(json.dumps(norms))
    cat.to_csv(out / "catalogue.csv", index=False)
    for role, part in (("train", train), ("test", test)):
        result = {k: [] for k in ("point_fraction", "fixed_minutes", "dynamic")}
        for r in part.itertuples():
            u = r.user_id
            raw, _ = read_plt(root / r.source_file)
            t = (raw.datetime - raw.datetime.iloc[0]).dt.total_seconds().to_numpy()
            assert np.all(np.diff(t) >= 0)
            xy = local_xy(
                raw.longitude.to_numpy(), raw.latitude.to_numpy(), *origins[u]
            )
            common = t[-1] > 2400 and t[1] <= 300

            def add(protocol, stage, prefix):
                assert 2 <= len(prefix) <= 200
                c = dict(
                    user_id=u,
                    trip_id=r.trip_id,
                    user_index=users[u],
                    stage=float(stage),
                    prefix=prefix,
                    features=features(prefix, scales[u], "full"),
                )
                if role == "train":
                    c["target"] = mapping[u, labels[u, r.trip_id]]
                else:
                    c["endpoint"] = r.wgs_seq[-1]
                    if protocol != "point_fraction":
                        c["age"] = (
                            stage * 60
                            - t[np.searchsorted(t, stage * 60, side="right") - 1]
                        )
                result[protocol].append(c)

            for a in CFG["point_fractions"]:
                add(
                    "point_fraction",
                    a,
                    np.asarray(r.local_seq)[: prefix_cutoff(len(r.local_seq), a)],
                )
            for minute in CFG["fixed_minutes"]:
                if t[-1] > minute * 60 and t[1] <= minute * 60:
                    prefix = time_prefix(xy, t, minute)
                    add("dynamic", minute, prefix)
                    if common:
                        add("fixed_minutes", minute, prefix)
        for protocol, cases in result.items():
            pd.to_pickle(cases, out / f"{protocol}_{role}.pkl")
            print(protocol, role, len(cases), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--cohort", choices=["evaluation", "discovery"], default="evaluation"
    )
    args = parser.parse_args()
    prepare(args.root, args.cohort, ROOT / "private" / args.cohort)
