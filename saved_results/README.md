# Saved-results companion

This package reproduces the main paired-effect figure, absolute-accuracy table,
and additional user/seed/training-log diagnostics from saved, scored predictions.
It does **not** retrain models or independently recompute geometric scores from
raw GPS. No raw GeoLife records, coordinates, personal destination catalogue,
original user IDs, trip filenames, model weights, author names or server logs
are included. Integer user/case labels are consistent pseudonyms, not a promise
that derived research outcomes are impossible to link to another release.

## Reviewer path

Use Python 3.9-3.12 and install the small analysis environment (the local replay
was verified with Python 3.9.6):

```bash
python3 -m pip install -r requirements.txt
python3 scripts/reproduce.py verify
python3 -m unittest discover -s tests -v
python3 scripts/reproduce.py results
```

The last command rebuilds all estimates and 10,000 paired hierarchical draws
using the **original saved resampling indices**, checks every draw and reported
interval against frozen references, and creates `outputs/figure1.pdf`,
`outputs/table1.tex` and CSV diagnostics. Paths are relative to the script, not
the working directory. Allow a few minutes and approximately 1 GB of RAM.

## Contents and interpretation

- `data/case_scores.csv.gz`: binary R90/200-m/1-km outcomes for each case,
  method, stage and training seed. `uni` is GRU, `bi` the BiGRU sensitivity,
  `retrieval` the continuous-coordinate matched retrieval. These are **two
  method families**, not three independent families. Arms are `full`,
  `first_last`, and `last`. Retrieval's seed 0 denotes no stochastic training.
- `data/*_plan.npz`, `*_case_index.csv`: original user/within-user sampling
  positions, with user and case identities pseudonymized. All methods and four
  stages use the same draw. Repeated user selections have separate record draws.
- `data/training_history.csv`: all 30 logged training losses for all 60 fits.
  Loss is an unweighted mean of online training-mode minibatch losses, not a
  validation loss or an end-of-epoch evaluation loss.
- `reference/`: frozen numerical anchors, paired draws and Table 1. The source
  audit summary is an export-time check; original checkpoints/logs are excluded.
- `scripts/reproduce.py`: aggregation, resampling, contrasts, diagnostics and
  figure/table rendering; no downloads, network requests or training.
- `tests/`: small tests of macro aggregation, paired resampling and contrasts.

The point-fraction cohort contains 1,475 records/37 users at 25/50/66/75%.
The common fixed-minute cohort contains 908 records/36 users at 5/10/20/40 min.
The latter is a retrospectively selected cohort of longer recordings, not an
online population available at departure. The cohorts must not be pooled.
Neural correctness is averaged across five seeds **before** trajectory and
user aggregation; this is not an ensemble and seeds are not additional users.
The primary intervals condition on these five runs; no new seed-level inference
is introduced. R90 unsupported endpoints remain errors in the denominator.
The score export alone does not establish correct original catalogue geometry.

`user_robustness.csv` reports signs, distribution and leave-one-user-out mean
ranges. `seed_robustness.csv` reports the range over the five paired seed runs
and leave-one-seed-out averages. `training_curves.pdf` shows their mean and range.
`training_diagnostics.csv` describes late training-loss changes without imposing
a post-hoc convergence threshold. There are no per-epoch validation curves;
this package cannot establish equal convergence or select an epoch budget.
All these diagnostics are post-hoc; they do not upgrade the design to
confirmatory inference, establish equivalence, or remove serial dependence.
No result is used to change model settings or select a favourable seed.

Figure values are numerically checked; PDF bytes can vary by rendering library.
Table 1 is checked byte-for-byte. `SHA256SUMS` covers the inputs and scripts,
not newly generated `outputs/`. Use the root replay for a separate output directory.
