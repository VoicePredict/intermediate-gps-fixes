"""CPU batch-one replay; frozen predictions are mandatory correctness gates."""

import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import threading
import time
import numpy as np
import pandas as pd
import psutil
from core import (
    features,
    representation,
    retrieve,
    load_gru,
    tensor_input,
    classify,
    StreamBuffer,
    ROOT,
)

HERE = Path(__file__).resolve().parent
IN = ROOT / "private" / "snapshots"
CFG = json.loads((HERE / "config.json").read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def table(name):
    return pd.read_csv(IN / name, dtype={"trip_id": str}, float_precision="round_trip")


def key(r):
    return int(r.user_id), str(r.trip_id), int(r.stage)


def blob(r, arm):
    return (
        IN / "queries" / arm / str(int(r.stage)) / f"{r.user_id}_{r.trip_id}.bin"
    ).read_bytes()


def configure(neural=True):
    if neural:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
    # Affinity is inherited by memory workers. No other process is modified.
    p = psutil.Process()
    available = p.cpu_affinity() if hasattr(p, "cpu_affinity") else []
    if available:
        load = psutil.cpu_percent(interval=1, percpu=True)
        core = min(available, key=lambda i: (load[i], i))
        p.cpu_affinity([core])
    else:
        core = None
    return dict(
        python=sys.version,
        torch=torch.__version__ if neural else None,
        numpy=np.__version__,
        platform=platform.platform(),
        processor=platform.processor(),
        cpu_count=psutil.cpu_count(),
        affinity=core,
        threads=torch.get_num_threads() if neural else 1,
        interop_threads=torch.get_num_interop_threads() if neural else None,
        load_average=list(os.getloadavg()),
        available_ram=psutil.virtual_memory().available,
        process_environment={
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        clock=(
            time.get_clock_info("perf_counter")._asdict()
            if hasattr(time.get_clock_info("perf_counter"), "_asdict")
            else str(time.get_clock_info("perf_counter"))
        ),
    )


class Runtime:
    def __init__(self, family, arms, stage, seed=20260723):
        self.family = family
        self.norms = json.loads((IN / "normalization.json").read_text())
        self.cat = table("catalogue.csv")
        self.locations = self.cat[["medoid_lon", "medoid_lat"]].to_numpy()
        self.regions = self.cat.center_id.to_numpy()
        if family == "gru":
            import torch

            self.class_users = torch.tensor(self.cat.class_user_index.to_numpy())
        self.medoids = {
            int(u): {
                int(r.center_id): np.array([r.medoid_lon, r.medoid_lat])
                for r in g.itertuples()
            }
            for u, g in self.cat.groupby("user_id")
        }
        self.indices = {}
        self.models = {}
        self.static = []
        for arm in arms:
            if family == "retrieval":
                for p in sorted((IN / "indices" / arm / str(stage)).glob("*.npz")):
                    with np.load(p, allow_pickle=False) as z:
                        idx = {k: z[k] for k in z.files}
                    self.indices[arm, int(p.stem)] = idx
                matching = [v for (a, u), v in self.indices.items() if a == arm]
                self.static.append(
                    dict(
                        arm=arm,
                        stage=stage,
                        family=family,
                        representation_bytes=sum(
                            v["patterns"].nbytes for v in matching
                        ),
                        identifier_label_bytes=sum(
                            v["ids"].nbytes + v["regions"].nbytes for v in matching
                        ),
                        serialized_bytes=sum(
                            p.stat().st_size
                            for p in (IN / "indices" / arm / str(stage)).glob("*.npz")
                        ),
                        candidate_records=sum(len(v["ids"]) for v in matching),
                    )
                )
            else:
                p = IN / "models" / f"{seed}_{arm}.pt"
                self.models[arm] = load_gru(p, self.cat, CFG)
                self.static.append(
                    dict(
                        arm=arm,
                        stage=stage,
                        family=family,
                        representation_bytes=sum(
                            v.numel() * v.element_size()
                            for v in self.models[arm].state_dict().values()
                        ),
                        identifier_label_bytes=self.class_users.numel()
                        * self.class_users.element_size(),
                        serialized_bytes=p.stat().st_size,
                        candidate_records=0,
                    )
                )

    def prepare(self, r, arm, b):
        n = self.norms[str(r.user_id)]
        if self.family == "retrieval":
            return representation(b, arm, n["origin"])
        return tensor_input(features(b, arm, n["origin"], n["scale"]), r.user_index)

    def predict(self, r, arm, x):
        if self.family == "retrieval":
            return retrieve(x, self.indices[arm, r.user_id], self.medoids[r.user_id])
        return classify(
            self.models[arm], x, self.class_users, self.locations, self.regions
        )


def expected_maps():
    r = table("storage.csv")
    ret = {
        (int(x.user_id), str(x.trip_id), int(x.stage), x.arm): int(x.expected_region)
        for x in r.itertuples()
    }
    g = table("expected_gru.csv")
    gru = {
        (int(x.user_id), str(x.trip_id), int(x.stage), x.arm, int(x.seed)): (
            int(x.emitted_region),
            int(x.class_id),
        )
        for x in g.itertuples()
    }
    return ret, gru


def verify_weights(cases, out):
    """All five frozen fits, original batch size, plus timing-stage batch-one gates."""
    import torch

    _, exp = expected_maps()
    counts = []
    cat = table("catalogue.csv")
    norms = json.loads((IN / "normalization.json").read_text())
    class_users = torch.tensor(cat.class_user_index.to_numpy())
    for seed in CFG["verification_seeds"]:
        for arm in CFG["arms"]:
            model = load_gru(IN / "models" / f"{seed}_{arm}.pt", cat, CFG)
            n = 0
            with torch.no_grad():
                for start in range(0, len(cases), 64):
                    rows = cases[start : start + 64]
                    seq = []
                    for r in rows:
                        z = norms[str(r.user_id)]
                        seq.append(
                            torch.from_numpy(
                                features(blob(r, arm), arm, z["origin"], z["scale"])
                            )
                        )
                    lengths = torch.tensor([len(x) for x in seq])
                    x = torch.zeros(len(seq), int(lengths.max()), 5)
                    for i, s in enumerate(seq):
                        x[i, : len(s)] = s
                    predicted = (
                        model(
                            x,
                            lengths,
                            torch.tensor([r.user_index for r in rows]),
                            class_users,
                        )
                        .argmax(1)
                        .tolist()
                    )
                    for r, k in zip(rows, predicted):
                        assert k == exp[(*key(r), arm, seed)][1], (
                            "frozen-class-mismatch",
                            key(r),
                            arm,
                            seed,
                            k,
                        )
                        n += 1
            counts.append(dict(seed=seed, arm=arm, classes_checked=n))
            print("verified frozen weights", seed, arm, n, flush=True)
    save(
        out / "weights_verification.json",
        dict(status="passed", fits=counts, batch_size=64),
    )


def time_cases(cases, out):
    import torch

    ret, gru = expected_maps()
    rng = np.random.default_rng(CFG["order_seed"])
    rows = []
    static = []
    pass_status = []
    for family in CFG["models"]:
        for stage in CFG["minutes"]:
            rt = Runtime(family, CFG["arms"], stage, CFG["timing_seed"])
            static.extend(rt.static)
            stagecases = [r for r in cases if r.stage == stage]
            with torch.no_grad():
                for repeat in range(-CFG["warmup_passes"], CFG["measured_passes"]):
                    load_before = list(os.getloadavg())
                    wall_start = time.time()
                    for order, j in enumerate(rng.permutation(len(stagecases))):
                        r = stagecases[j]
                        buffers = {a: blob(r, a) for a in CFG["arms"]}
                        arms = (
                            CFG["arms"]
                            if (order + repeat) % 2 == 0
                            else CFG["arms"][::-1]
                        )
                        for arm in arms:
                            # File reads, bookkeeping and assertions are outside the measured region.
                            b = buffers[arm]
                            c0 = time.process_time_ns()
                            w0 = time.perf_counter_ns()
                            x = rt.prepare(r, arm, b)
                            w1 = time.perf_counter_ns()
                            c1 = time.process_time_ns()
                            region, coord = rt.predict(r, arm, x)
                            w2 = time.perf_counter_ns()
                            c2 = time.process_time_ns()
                            target = (
                                ret[(*key(r), arm)]
                                if family == "retrieval"
                                else gru[(*key(r), arm, CFG["timing_seed"])][0]
                            )
                            assert region == target, (
                                "timed-prediction-mismatch",
                                family,
                                key(r),
                                arm,
                                region,
                                target,
                            )
                            np.testing.assert_array_equal(
                                coord, rt.medoids[r.user_id][region]
                            )
                            if repeat >= 0:
                                rows.append(
                                    dict(
                                        user_id=r.user_id,
                                        trip_id=r.trip_id,
                                        stage=stage,
                                        family=family,
                                        arm=arm,
                                        repeat=repeat,
                                        order=order,
                                        prepare_wall_ns=w1 - w0,
                                        predict_wall_ns=w2 - w1,
                                        total_wall_ns=w2 - w0,
                                        prepare_cpu_ns=c1 - c0,
                                        predict_cpu_ns=c2 - c1,
                                        total_cpu_ns=c2 - c0,
                                        emitted_region=region,
                                    )
                                )
                    pass_status.append(
                        dict(
                            family=family,
                            stage=stage,
                            repeat=repeat,
                            queries=len(stagecases),
                            start_unix=wall_start,
                            elapsed_seconds=time.time() - wall_start,
                            load_before=load_before,
                            load_after=list(os.getloadavg()),
                        )
                    )
                    print("timed", family, stage, repeat, len(stagecases), flush=True)
            del rt
            gc.collect()
    pd.DataFrame(rows).to_csv(out / "timings.csv", index=False)
    pd.DataFrame(static).to_csv(out / "static_storage.csv", index=False)
    save(out / "pass_status.json", pass_status)


def time_ingestion(cases, out):
    """Same accepted fixes replayed; no parsing/I/O/GPS duty-cycle claim."""
    rows = []
    rng = np.random.default_rng(CFG["order_seed"] + 1)
    for stage in CFG["minutes"]:
        cs = [r for r in cases if r.stage == stage]
        for repeat in range(-1, CFG["measured_passes"]):
            for order, j in enumerate(rng.permutation(len(cs))):
                r = cs[j]
                raw = blob(r, "full")
                view = memoryview(raw)
                for arm in (
                    CFG["arms"] if (order + repeat) % 2 == 0 else CFG["arms"][::-1]
                ):
                    b = StreamBuffer(arm)
                    c0 = time.process_time_ns()
                    w0 = time.perf_counter_ns()
                    for offset in range(0, len(raw), 24):
                        b.accept(view[offset : offset + 24])
                    w1 = time.perf_counter_ns()
                    c1 = time.process_time_ns()
                    assert b.data == blob(r, arm)
                    if repeat >= 0:
                        rows.append(
                            dict(
                                user_id=r.user_id,
                                trip_id=r.trip_id,
                                stage=stage,
                                arm=arm,
                                repeat=repeat,
                                fixes=len(raw) // 24,
                                wall_ns=w1 - w0,
                                cpu_ns=c1 - c0,
                                payload_bytes=len(b.data),
                                bytearray_heap_bytes=sys.getsizeof(b.data),
                            )
                        )
        print("ingestion", stage, "complete", flush=True)
    pd.DataFrame(rows).to_csv(out / "ingestion.csv", index=False)


def memory_worker(family, arm, stage, out, limit):
    configure(neural=family == "gru")
    if family == "gru":
        import torch
    cases = list(table("queries.csv").query("stage==@stage").itertuples(index=False))
    if limit:
        cases = cases[:limit]
    process = psutil.Process()
    gc.collect()
    base = process.memory_info().rss
    before = time.perf_counter()
    rt = Runtime(family, [arm], stage)
    setup_seconds = time.perf_counter() - before
    loaded = process.memory_info().rss
    # Actual streamed bytearray, not the other arm or a complete dataset cache.
    peak = [loaded]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], process.memory_info().rss)
            stop.wait(CFG["memory_sampler_seconds"])

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    with torch.no_grad() if family == "gru" else nullcontext():
        for r in cases:
            b = bytearray(blob(r, arm))
            x = rt.prepare(r, arm, b)
            rt.predict(r, arm, x)
            peak[0] = max(peak[0], process.memory_info().rss)
            del b, x
    stop.set()
    sampler.join()
    # Linux ru_maxrss is KiB; macOS is bytes. Includes imports, loading, warmup.
    high = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    save(
        out / f"memory_{family}_{arm}_{stage}.json",
        dict(
            family=family,
            arm=arm,
            stage=stage,
            queries=len(cases),
            runtime_baseline_rss_bytes=base,
            loaded_rss_bytes=loaded,
            inference_sampled_peak_rss_bytes=peak[0],
            process_lifetime_high_water_rss_bytes=high,
            setup_seconds=setup_seconds,
            sampling_interval_seconds=CFG["memory_sampler_seconds"],
            static=rt.static,
            notes="Isolated process; one query buffer; all personal indices at this cutoff or one selected GRU fit; shared catalogue. Sampled RSS is not an exact allocator peak.",
        ),
    )


def main(out, limit):
    assert (
        not out.exists()
    ), "Use a new output directory; validated runs cannot be overwritten"
    out.mkdir(parents=True)
    checks = json.loads((IN / "checksums.json").read_text())
    for rel, digest in checks.items():
        assert sha(IN / rel) == digest, rel
    save(out / "environment_start.json", configure())
    save(
        out / "code_sha256.json",
        {
            str(p.relative_to(ROOT)): sha(p)
            for p in list(HERE.glob("*.py")) + [HERE / "config.json"]
        },
    )
    cases = list(table("queries.csv").itertuples(index=False))
    if limit:
        selected = set(
            list(dict.fromkeys((r.user_id, r.trip_id) for r in cases))[:limit]
        )
        cases = [r for r in cases if (r.user_id, r.trip_id) in selected]
    else:
        assert len(cases) == 3632 and len({key(r)[:2] for r in cases}) == 908
    verify_weights(cases, out)
    time_cases(cases, out)
    time_ingestion(cases, out)
    for family in CFG["models"]:
        for arm in CFG["arms"]:
            for stage in CFG["minutes"]:
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--memory-worker",
                        family,
                        arm,
                        str(stage),
                        "--output",
                        str(out),
                        "--limit",
                        str(limit),
                    ],
                    check=True,
                )
    save(
        out / "RUN_COMPLETE.json",
        dict(
            status="passed",
            mode="smoke" if limit else "full",
            queries=len(cases) // 4,
            all_frozen_predictions_matched=True,
            finished_unix=time.time(),
            load_average=list(os.getloadavg()),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--memory-worker", nargs=3)
    a = p.parse_args()
    if a.memory_worker:
        memory_worker(
            a.memory_worker[0],
            a.memory_worker[1],
            int(a.memory_worker[2]),
            a.output,
            a.limit,
        )
    else:
        main(a.output, a.limit)
