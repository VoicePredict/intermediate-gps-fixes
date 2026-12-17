"""Recreate Table 3 from frozen budget and cutoff summaries (standard library)."""
import csv
from pathlib import Path


def table(root):
    def read(name):
        with (root / name).open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def cell(row, keys):
        x, lo, hi = [float(row[k]) for k in keys]
        assert lo <= x <= hi
        return f"${x:.2f}"+r"\;["+f"{lo:.2f},"+r"\,"+f"{hi:.2f}]$"

    def row(title, cells):
        assert len(cells) == 4
        lines.append(" & ".join([title, *cells]) + r"\\")

    budget = read("budget/data/contrasts.csv")
    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule"]
    for protocol, stages, unit in [
        ("point_fraction", [25, 50, 66, 75], r"\%"),
        ("fixed_minutes", [5, 10, 20, 40], " min"),
    ]:
        if unit == " min":
            lines.append(r"\midrule")
        row("60 epochs", [str(s)+unit for s in stages])
        lines.append(r"\midrule")
        for direction, label in [("uni", "GRU"), ("bi", "BiGRU")]:
            cells = []
            for s in stages:
                key = str(float(s) if unit == " min" else s/100)
                rec, = [r for r in budget if r["protocol"] == protocol and
                        r["metric"] == "hit_r90_all" and r["direction"] == direction and
                        r["contrast"] == "e60_full_minus_first_last" and r["stage"] == key]
                cells.append(cell(rec, ("estimate_pp", "ci_low_pp", "ci_high_pp")))
            row(label, cells)
    dynamic = [r for r in read("cutoff_checks/outputs/dynamic_results.csv")
               if r["metric"] == "hit_r90_all" and r["quantity"] == "full_minus_first_last"]
    fresh = read("cutoff_checks/outputs/freshness.csv")
    for group in (dynamic, fresh):
        group.sort(key=lambda r: float(r["minute"]))
        assert [float(r["minute"]) for r in group] == [5, 10, 20, 40]
    lines.append(r"\midrule")
    row("All eligible", [cell(r, ("estimate", "lower", "upper")) for r in dynamic])
    row("N / users", [f"{int(r['records']):,} / {r['users']}" for r in dynamic])
    row("Fresh fixes", [f"${float(r['full_minus_ends']):.2f}$" for r in fresh])
    row("N / users", [f"{r['n']} / {r['users']}" for r in fresh])
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


if __name__ == "__main__":
    print(table(Path(__file__).resolve().parent), end="")
