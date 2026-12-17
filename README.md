# Do Intermediate GPS Fixes Improve Destination Prediction?

Compare three inputs to historical retrieval, GRU and BiGRU: the full observed path, its first and latest positions, and the latest position alone. Each comparison uses the same test records, personal training history and destination catalogue.

![Paired differences in destination accuracy at four point fractions and four elapsed times](saved_results/outputs/figure1.png)

**Explore the results:** open [docs/index.html](docs/index.html) locally after cloning. The interactive chart works offline. Positive values favour the richer input; intervals represent paired resampling, not a test of equivalence.

## Replay the reported results

Use Python 3.11 from the repository root. No GPS data, GPU or LaTeX required.

```bash
git clone https://github.com/VoicePredict/intermediate-gps-fixes.git
cd intermediate-gps-fixes
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r saved_results/requirements.txt
python replay.py
```

Expect checksum and statistical checks, then Figure 1 and Tables 1–3 under a new `runs/` directory. For checksums alone, run `python replay.py --verify`. See [paired scores](saved_results/README.md), [training budgets](budget/README.md), [changing cohorts](cutoff_checks/README.md) and [CPU measurements](resources/README.md).

## Run from GeoLife GPS files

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

- [Settings](experiment/settings.json) fix the cohorts, inputs and seeds. Discovery uses 30 users. Evaluation covers 1,475 records from 37 other users at 25/50/66/75% of recorded points. The common 5/10/20/40-minute subset contains 908 of those records from 36 users. Each raw record is cut before thinning for timed queries.
- Five seeds × twelve configurations per cohort require 120 fits. Discovery checks 30/60/90 epochs. Evaluation retains the original 30-epoch analysis and fixed 60-epoch sensitivity, regardless of new validation scores.
- [Analysis](experiment/analysis.py) uses the archived paired resampling plans with new predictions. Find rates, contrasts, Figure 1 and Table 1 under `private/evaluation/{30,60}/`; cost and sensitivity tables go to `private/evaluation/tables/`. Training and CPU timings can vary by platform. The separate historical grid-weight diagnostic is replayed from aggregates only.

The [MIT license](LICENSE) covers software, not GeoLife. Raw records, trained weights and local measurements stay under ignored paths. The replay includes pseudonymized case scores, not GPS coordinates.
