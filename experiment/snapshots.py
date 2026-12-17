"""Build replay snapshots from raw PLT, preserving all frozen input decisions."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from core import ROOT, StreamBuffer, representation, features
from preprocessing import read_plt

HERE = Path(__file__).resolve().parent

REC = ROOT / "private" / "evaluation"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def main(raw_root):
    cfg = json.loads((HERE / "config.json").read_text())
    out = ROOT / "private" / "snapshots"
    out.mkdir()
    train = pd.read_pickle(REC / "fixed_minutes_train.pkl")
    test = pd.read_pickle(REC / "fixed_minutes_test.pkl")
    cat = pd.read_csv(REC / "catalogue.csv", float_precision="round_trip")
    cat.to_csv(out / "catalogue.csv", index=False)
    norms = json.loads((REC / "normalization.json").read_text())
    write_json(out / "normalization.json", norms)
    assigned = {
        (c["user_id"], c["trip_id"], c["stage"]): int(cat.iloc[c["target"]].center_id)
        for c in train
    }
    expected_retrieval = {}
    for arm in cfg["arms"]:
        frame = pd.read_csv(
            REC / f"fixed_minutes_retrieval_{arm}.csv", dtype={"trip_id": str}
        )
        for r in frame.itertuples():
            expected_retrieval[r.user_id, r.trip_id, r.stage, arm] = int(
                cat.iloc[r.class_id].center_id
            )
    users = dict(zip(cat.user_id.astype(int), cat.class_user_index.astype(int)))
    audits, indices, queries, raw_used = [], {}, [], {}
    for role, cases in (("candidate", train), ("query", test)):
        grouped = {}
        for c in cases:
            grouped.setdefault((c["user_id"], c["trip_id"]), {})[int(c["stage"])] = c
        assert len(grouped) == (2438 if role == "candidate" else 908)
        for count, ((u, t), source) in enumerate(sorted(grouped.items())):
            rel = f"Data/{u:03d}/Trajectory/{t}.plt"
            path = raw_root / rel
            raw_used[rel] = sha(path)
            frame, _ = read_plt(path)
            secs = (
                (frame.datetime - frame.datetime.iloc[0]).dt.total_seconds().to_numpy()
            )
            records = np.column_stack([secs, frame.longitude, frame.latitude]).astype(
                "<f8"
            )
            norm = norms[str(u)]
            pos = 0
            buffers = {a: StreamBuffer(a) for a in cfg["arms"]}
            for stage in cfg["minutes"]:
                # Identical received messages; stop at the first unavailable fix.
                while pos < len(records) and records[pos, 0] <= stage * 60:
                    payload = records[pos].tobytes()
                    for b in buffers.values():
                        b.accept(payload)
                    pos += 1
                assert buffers["first_last"].count == pos and pos >= 2
                np.testing.assert_array_equal(
                    buffers["first_last"].array(), buffers["full"].array()[[0, -1]]
                )
                assert records[-1, 0] > 2400
                f = features(
                    buffers["full"].data, "full", norm["origin"], norm["scale"]
                )
                np.testing.assert_array_equal(f, source[stage]["features"])
                end_f = features(
                    buffers["first_last"].data,
                    "first_last",
                    norm["origin"],
                    norm["scale"],
                )
                xy = source[stage]["features"][[0, -1], :2]
                old = np.column_stack(
                    [
                        xy,
                        np.vstack([np.zeros((1, 2), np.float32), np.diff(xy, axis=0)]),
                        np.array([0, 1], np.float32),
                    ]
                )
                np.testing.assert_array_equal(end_f, old)
                for arm, b in buffers.items():
                    state = representation(b.data, arm, norm["origin"])
                    if role == "candidate":
                        index = indices.setdefault(
                            (u, stage, arm), {"patterns": [], "ids": [], "regions": []}
                        )
                        index["patterns"].append(state)
                        index["ids"].append(t)
                        index["regions"].append(assigned[u, t, stage])
                    else:
                        directory = out / "queries" / arm / str(stage)
                        directory.mkdir(parents=True, exist_ok=True)
                        fp = directory / f"{u}_{t}.bin"
                        fp.write_bytes(b.data)
                        audits.append(
                            dict(
                                user_id=u,
                                trip_id=t,
                                stage=stage,
                                arm=arm,
                                raw_points=pos,
                                stored_points=len(b.data) // 24,
                                buffer_payload_bytes=len(b.data),
                                buffer_bytearray_heap_bytes=sys.getsizeof(b.data),
                                serialized_bytes=fp.stat().st_size,
                                gru_input_points=len(f) if arm == "full" else 2,
                                gru_input_bytes=(
                                    f.nbytes if arm == "full" else end_f.nbytes
                                ),
                                retrieval_input_bytes=state.nbytes,
                                expected_region=expected_retrieval[u, t, stage, arm],
                            )
                        )
                if role == "query":
                    queries.append(
                        dict(user_id=u, trip_id=t, stage=stage, user_index=users[u])
                    )
            if count % 200 == 0:
                print(role, count, "verified", flush=True)
    for (u, s, arm), idx in indices.items():
        d = out / "indices" / arm / str(s)
        d.mkdir(parents=True, exist_ok=True)
        np.savez(
            d / f"{u}.npz",
            patterns=np.stack(idx["patterns"]),
            ids=np.array(idx["ids"]),
            regions=np.array(idx["regions"], np.int64),
        )
    pd.DataFrame(audits).to_csv(out / "storage.csv", index=False)
    pd.DataFrame(queries).to_csv(out / "queries.csv", index=False)
    write_json(out / "raw_source_sha256.json", raw_used)
    expected = []
    for seed in cfg["verification_seeds"]:
        for arm in cfg["arms"]:
            d = REC / "fits" / f"fixed_minutes_uni_{seed}_{arm}"
            target = out / "models"
            target.mkdir(exist_ok=True)
            (target / f"{seed}_{arm}.pt").write_bytes((d / "30.pt").read_bytes())
            frame = pd.read_csv(d / "30.csv", dtype={"trip_id": str})
            expected.append(
                frame.assign(
                    seed=seed,
                    arm=arm,
                    emitted_region=cat.center_id.to_numpy()[frame.class_id],
                )
            )
    pd.concat(expected).to_csv(out / "expected_gru.csv", index=False)
    write_json(
        out / "checksums.json",
        {str(p.relative_to(out)): sha(p) for p in out.rglob("*") if p.is_file()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=ROOT / "private" / "Geolife Trajectories 1.3"
    )
    main(parser.parse_args().root)
