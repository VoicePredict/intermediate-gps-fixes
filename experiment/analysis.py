"""Compute new estimates using the same paired draws, never stored estimates."""

import sys
import numpy as np
import pandas as pd
from prepare import ROOT, CFG

sys.path.insert(0, str(ROOT))
from saved_results.scripts.reproduce import (
    METRICS,
    assets,
    contrast_vector,
    macro,
    paired_weights,
    pivot_scores,
)


def scores(folder, epochs):
    frames = []
    for protocol in CFG["protocols"]:
        for arm in CFG["arms"]:
            for direction in CFG["directions"]:
                for seed in CFG["seeds"]:
                    p = (
                        folder
                        / "fits"
                        / f"{protocol}_{direction}_{seed}_{arm}"
                        / f"{epochs}.csv"
                    )
                    frame = pd.read_csv(p, dtype={"trip_id": str})
                    frames.append(
                        frame.assign(
                            protocol=protocol, method=direction + "_" + arm, seed=seed
                        )
                    )
            if folder.name == "evaluation":
                frame = pd.read_csv(
                    folder / f"{protocol}_retrieval_{arm}.csv", dtype={"trip_id": str}
                )
                frames.append(
                    frame.assign(protocol=protocol, method="retrieval_" + arm, seed=0)
                )
    return pd.concat(frames, ignore_index=True)


def summarize(folder, cohort):
    if cohort == "discovery":
        validation = {}
        for e in [30, 60, 90]:
            df = scores(folder, e)
            validation[e] = (
                df.groupby(["protocol", "method", "stage", "seed", "user_id"])
                .hit_r90_all.mean()
                .groupby(level=[0, 1, 2, 3])
                .mean()
                .mean()
            )
        chosen = 90 if validation[90] > validation[60] + 1e-12 else 60
        pd.Series(validation, name="score").to_csv(folder / "validation.csv")
        print("Discovery:", validation, "selected:", chosen, "published budget: 60")
        return
    for e in (30, 60):
        out = folder / str(e)
        out.mkdir(exist_ok=True)
        df = scores(folder, e)
        keys = sorted(set(zip(df.user_id, df.trip_id)))
        assert len(keys) == 1475
        index = {k: i + 1 for i, k in enumerate(keys)}
        df["case_id"] = [index[k] for k in zip(df.user_id, df.trip_id)]
        df["user_id"] = df.user_id.map(
            {u: i + 1 for i, u in enumerate(CFG["evaluation"])}
        )
        rates, contrasts = [], []
        saved = ROOT / "saved_results"
        for protocol, g in df.groupby("protocol"):
            pivot = pivot_scores(g)
            order = pd.read_csv(saved / "data" / f"{protocol}_case_index.csv")
            pivot = pivot.reindex(
                pd.MultiIndex.from_frame(order[["user_id", "case_id"]])
            )
            assert not pivot.isna().any().any()
            values = pivot.to_numpy(float)
            obs = macro(values, order.user_id.to_numpy())
            weights = paired_weights(
                dict(np.load(saved / "data" / f"{protocol}_plan.npz"))
            )
            draws = weights @ values
            assert np.isfinite(draws).all()
            cols = list(pivot.columns)
            for metric, method, stage in cols:
                i = cols.index((metric, method, stage))
                rates.append(
                    (
                        protocol,
                        metric,
                        method,
                        stage,
                        100 * obs[i],
                        *np.quantile(100 * draws[:, i], [0.025, 0.975]),
                    )
                )
            # Use only contrast names and stage definitions, never reference values.
            spec = pd.read_csv(
                saved / "reference/contrasts.csv",
                usecols=["protocol", "metric", "contrast", "stage"],
            )
            for r in spec[spec.protocol == protocol].itertuples():
                v = contrast_vector(cols, (r.metric, r.contrast), r.stage)
                contrasts.append(
                    (
                        protocol,
                        r.metric,
                        r.contrast,
                        r.stage,
                        obs @ v,
                        *np.quantile(draws @ v, [0.025, 0.975]),
                    )
                )
        columns = [
            "protocol",
            "metric",
            "contrast",
            "stage",
            "estimate_pp",
            "ci_low_pp",
            "ci_high_pp",
        ]
        rates = pd.DataFrame(rates, columns=columns)
        contrasts = pd.DataFrame(contrasts, columns=columns)
        rates.to_csv(out / "rates.csv", index=False)
        contrasts.to_csv(out / "contrasts.csv", index=False)
        assets(rates, contrasts, out, frozen=False)
