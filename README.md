# Do Intermediate GPS Fixes Improve Destination Prediction?

Compare the full GPS path observed so far, the first and latest fixes, and the latest fix alone using trajectory retrieval, GRU and BiGRU.

![Accuracy differences by observation stage](saved_results/outputs/figure1.png)

Run either option from the repository root in a Python 3.11 virtual environment.

## 1. Reproduce Figure 1 and Tables 1–3 without GeoLife

```bash
python -m pip install -r saved_results/requirements.txt
python replay.py
```

Results are saved in `runs/`.

## 2. Quick test with GeoLife

Review the [Microsoft dataset terms](https://www.microsoft.com/en-us/download/details.aspx?id=52367) before accepting. The commands download and extract GeoLife, prepare GPS records and run one training epoch on a small sample per configuration.

```bash
python -m pip install -r requirements.txt
python experiment/download.py --accept-terms
python experiment/run.py prepare
python experiment/run.py smoke
```

## 3. Full experiment

```bash
python experiment/run.py all
```

[Full experiment instructions](experiment/README.md)
