"""Fresh sensitivity and cost tables; the published replay remains separate."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cutoff_checks.reproduce import bootstrap
from table3 import table

EVAL = ROOT / "private" / "evaluation"


def sensitivity():
    out = EVAL / "tables"
    cutoff = out / "cutoff_checks" / "outputs"
    budget = out / "budget" / "data"
    for folder in (cutoff, budget):
        folder.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(EVAL / "60" / "contrasts.csv")
    data = data[
        data.contrast.isin(["uni_full_minus_first_last", "bi_full_minus_first_last"])
        & data.metric.eq("hit_r90_all")
        & pd.to_numeric(data.stage, errors="coerce").notna()
    ].copy()
    data["direction"] = data.contrast.str.split("_").str[0]
    data["contrast"] = "e60_full_minus_first_last"
    data["stage"] = data.stage.astype(float)
    data.to_csv(budget / "contrasts.csv", index=False)
    hashes = json.loads((ROOT / "cutoff_checks/data/plan_hashes.json").read_text())
    dynamic, fresh = [], []
    for protocol in ["dynamic", "fixed_minutes"]:
        frames = [
            pd.read_csv(
                EVAL / f"{protocol}_retrieval_{arm}.csv", dtype={"trip_id": str}
            ).assign(arm=arm)
            for arm in ("full", "first_last")
        ]
        for minute, group in pd.concat(frames).groupby("stage"):
            minute = int(minute)
            if protocol == "fixed_minutes":
                group = group[group.age <= 60]
            x = group.pivot(
                index=["user_id", "trip_id"], columns="arm", values="hit_r90_all"
            ).sort_index()
            diff = (x.full - x.first_last).to_frame("gain")
            users = group.user_id.nunique()
            if protocol == "dynamic":
                obs, draws = bootstrap(diff, minute, hashes[str(minute)])
                lo, hi = np.quantile(100 * draws[:, 0], [0.025, 0.975])
                dynamic.append(
                    dict(
                        minute=minute,
                        records=len(x),
                        users=users,
                        metric="hit_r90_all",
                        quantity="full_minus_first_last",
                        estimate=100 * obs[0],
                        lower=lo,
                        upper=hi,
                    )
                )
            else:
                gain = 100 * diff.groupby(level=0).mean().gain.mean()
                fresh.append(
                    dict(minute=minute, n=len(x), users=users, full_minus_ends=gain)
                )
    pd.DataFrame(dynamic).to_csv(cutoff / "dynamic_results.csv", index=False)
    pd.DataFrame(fresh).to_csv(cutoff / "freshness.csv", index=False)
    (out / "table3.tex").write_text(table(out))


def cost(out):
    timed = pd.read_csv(out / "timings.csv")
    summary = (
        timed.groupby(["family", "stage", "arm"])
        .total_wall_ns.median()
        .div(1e6)
        .reset_index(name="total_wall_ms_median")
    )
    data = pd.read_csv(EVAL / "30" / "contrasts.csv")
    data = data[
        data.protocol.eq("fixed_minutes")
        & data.metric.eq("hit_r90_all")
        & pd.to_numeric(data.stage, errors="coerce").notna()
    ].copy()
    data["stage"] = data.stage.astype(float)
    acc = data.set_index(["contrast", "stage"])
    lines = [
        r"\begin{tabular}{@{}rrrr@{}}",
        r"\toprule",
        r"Min & Gain [95\% CI] (pp) & Full & Ends\\",
    ]
    for family, key, label in [
        ("retrieval", "retrieval", "Retrieval"),
        ("gru", "uni", "GRU"),
    ]:
        lines += [r"\midrule", r"\multicolumn{4}{@{}l}{\textit{" + label + r"}}\\"]
        for stage in [5, 10, 20, 40]:
            a = acc.loc[(key + "_full_minus_first_last", stage)]
            g = summary[summary.stage.eq(stage) & summary.family.eq(family)].set_index(
                "arm"
            )
            v = g.loc[["full", "first_last"], "total_wall_ms_median"]
            gain = f"${a.estimate_pp:.2f}$ [${a.ci_low_pp:.2f}$, ${a.ci_high_pp:.2f}$]"
            lines.append(
                f"{stage} & {gain} & {v.full:.2f} & {v.first_last:.2f}" + r"\\"
            )
    (out / "resource_table.tex").write_text(
        "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"
    )
    memory = [json.loads(p.read_text()) for p in out.glob("memory_*.json")]
    assert len(memory) == 16
    pd.DataFrame(memory).drop(columns=["static"]).to_csv(
        out / "memory.csv", index=False
    )
    storage = pd.read_csv(ROOT / "private/snapshots/storage.csv")
    storage.groupby(["arm", "stage"]).buffer_payload_bytes.median().to_csv(
        out / "storage_summary.csv"
    )


if __name__ == "__main__":
    sensitivity()
    cost(ROOT / "private" / "measurements")
