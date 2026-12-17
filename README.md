# Do Intermediate GPS Fixes Improve Destination Prediction?

**A Matched Multi-Stage Evaluation** · Saved-results reproducibility artifact

Compare the full GPS prefix, its first and latest fixes, and the latest fix alone.
The [paired effects](saved_results/outputs/figure1.png) cover two protocols:
fractions of recorded points (1,475 records, 37 users) and fixed minutes
(908 of those records, 36 users). These are not independent samples.

## Run from the repository root

Use Python 3.9–3.12. No GeoLife download, GPU or LaTeX installation is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r saved_results/requirements.txt
python3 replay.py
```

The replay checks the frozen files, runs unit tests and regenerates Figure 1
and Tables 1–3 in a new directory under `runs/`. Allow a few minutes.
Use `python3 replay.py --verify` for checksums alone (no dependencies).
The replay starts from derived scores and measurements, not raw GPS.

## Reviewer path

See `budget/technical_notes.md` for the data audit, implementation settings,
numerical rules, resource measurements and secondary contrasts. From the
archive root, run `python3 table3.py` to print the LaTeX in `table3.tex`
from the budget and cutoff CSVs. The main figure and Tables 1–2 use 30 epochs.

1. Read the paper and its integrated appendix first. They contain the necessary
   supporting checks, discovery budget selection and implementation details.
   This archive is a saved-results artifact, not a second submission PDF.
2. Inspect `budget/data/` for all aggregate results and training/validation
   curves. From `budget/`, run `python3 reproduce.py` to verify data checksums
   and regenerate the six detailed tables (standard library only).
   `budget/supplement.tex` can optionally compile these tables into a detailed
   analysis report; the paper does not require that report to be read separately.
3. Use `saved_results/README.md` to reproduce the main **30-epoch** figure and
   table from pseudonymized saved scores and the original resampling plans.
   The upper panels show full prefix minus two fixes; the lower panels show
   two fixes minus the latest fix. All three comparisons, including full
   prefix minus latest fix, are retained in `saved_results/outputs/contrasts.csv`.
   This also includes user/seed diagnostics and unit tests.
4. Run `python3 resources/reproduce.py` for the CPU resource table and detailed
   latency, memory and storage summaries from saved, pseudonymized measurements.
   `resources/README.md` specifies what was and was not timed. No new hardware
   measurement or model fitting is performed by that replay.
5. Run `python3 cutoff_checks/reproduce.py` from the archive root for the
   dynamic retrieval comparison in Table 3, the freshness restriction and the
   four-stage interval sensitivities. Dependencies: see `saved_results/requirements.txt`.

The directories have distinct scopes. The budget package rebuilds tables
from frozen aggregates; the saved-results companion recomputes the original
paired statistics from case-level scores; resources pairs measured costs
with accuracy; cutoff_checks scores changing populations separately.
None retrains models from raw GPS.
The main figure and table have not been replaced by the 60-epoch sensitivity.
No raw GeoLife records, coordinates, author identifiers, repository links,
model checkpoints or server logs are bundled. Derived case outcomes in the
saved-results companion have consistent pseudonyms, not guaranteed unlinkability.

`SHA256SUMS` covers the distributed files except itself and Git configuration.
