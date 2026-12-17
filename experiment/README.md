# Full experiment

Run from the repository root with Python 3.11 in an activated virtual environment.

Install the additional dependencies in the same environment. Review the [Microsoft GeoLife 1.3 terms](https://www.microsoft.com/en-us/download/details.aspx?id=52367) before downloading. Only use the download command if you accept those terms.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s experiment
python experiment/download.py --accept-terms
python experiment/run.py prepare
python experiment/run.py retrieval
python experiment/run.py smoke
```

Already have GeoLife? Skip the download and pass `--root "Geolife Trajectories 1.3"` with the path containing `Data/` to **prepare**, **all** and **snapshots.py**. Preparation reads the original PLT files. Retrieval checks case-level scores against the archive. The smoke test runs one epoch on small batches for all 12 recurrent configurations.

For the full experiment, run the following instead of the three commands starting with `prepare`. Use a fresh checkout for each full run. CPU is the default; append `--device cuda` to **all** for a compatible GPU.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python experiment/run.py all
python experiment/snapshots.py
python experiment/benchmark.py --output private/measurements
python experiment/tables.py
```

- [Settings](settings.json) fix the cohorts, inputs and seeds. Discovery uses 30 users. Evaluation covers 1,475 records from 37 other users at 25/50/66/75% of recorded points. The common 5/10/20/40-minute subset contains 908 of those records from 36 users. Each raw record is cut before thinning for timed queries.
- Five seeds × twelve configurations per cohort require 120 fits. Discovery checks 30/60/90 epochs. Evaluation retains the original 30-epoch analysis and fixed 60-epoch sensitivity, regardless of new validation scores.
- [Analysis](analysis.py) uses the archived paired resampling plans with new predictions. Find rates, contrasts, Figure 1 and Table 1 under `private/evaluation/{30,60}/`; cost and sensitivity tables go to `private/evaluation/tables/`. Training and CPU timings can vary by platform. The separate historical grid-weight diagnostic is replayed from aggregates only.

The [MIT license](../LICENSE) covers software, not GeoLife. Raw records, trained weights and local measurements stay under ignored paths. The replay includes pseudonymized case scores, not GPS coordinates.
