# Fixed-time populations and supporting checks

From the archive root: `python3 cutoff_checks/reproduce.py`. Use the NumPy and
pandas versions in `saved_results/requirements.txt`. No raw trajectories or
trained models are needed. Do not separate this folder from saved_results.

- `data/dynamic.csv.gz` contains 4,832 query-checkpoint pairs, each scored
  three ways by continuous retrieval. Anonymous case and user numbers match
  the main point-fraction cohort. The same record can qualify more than once.
  A candidate must belong to the same user. The total eligible history count
  includes users with no query; see `data/history_counts.csv`.
- At each minute, records on both sides extend beyond that cutoff and have at
  least two available fixes. This is retrospective eligibility, not a sensor
  detecting whether a journey has ended. Only already observed fixes enter the
  prefix. Classifiers and timings use the original common population only.
- Each of four independent 10,000-draw plans is regenerated and checked against
  the original index digests in `data/plan_hashes.json` before scoring.
  Cases are ordered by user and case ID. The same draw is used across inputs
  and metrics within each minute. A cross-minute change is not estimated here.
- `outputs/dynamic_results.csv` verifies 72 rates (%) and paired differences
  (percentage points) with 95% percentile intervals against `data/reference.csv`.
  `outputs/dynamic_intervals.csv` and `outputs/four_stage_intervals.csv` give
  Bonferroni percentile sensitivity intervals (98.75% across four stages for
  one method, protocol, metric and contrast), not study-wide error control.
- `outputs/freshness.csv` joins elapsed fix ages from the common population
  with the original retrieval scores. The descriptive analysis restricts
  only queries, not candidates, to age at most 60 seconds. User means are
  recomputed within each subset. It does not estimate an effect of fix age.

This is a post-hoc check, not an equivalence or non-inferiority test.
No coordinates, calendar dates or original identifiers are included.
