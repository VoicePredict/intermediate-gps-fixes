# Anonymous supplementary analyses and implementation details

The necessary checks and implementation details are now integrated into the
paper's appendix, in one PDF using the conference template. This directory
retains detailed numerical exports and an optional analysis-report source;
its separately compiled PDF is not part of the submission package.

`supplement.tex` contains the protocol, discovery selection and full Hit@R90
contrast tables, plus the separate grid/point-fraction weight check in S5.
S6 retains additional fixed-time and retrieval sensitivities previously reported
in the main text. S7 specifies rounding, numerical ties, neural output/optimizer
settings and implementation checks. These are relocated explanations and
existing results, not new experiments. The table script regenerates Tables S1-S6;
the narrative sections are maintained in `supplement.tex`.
`data/` contains all aggregate results, including the other
metrics and seed-specific estimates. No raw GPS, user IDs, trip identifiers,
server addresses, author names or identifying repository links are included.

Rebuild with Python 3 (standard library only) and a LaTeX installation:

```bash
python3 reproduce.py
latexmk -pdf -interaction=nonstopmode -halt-on-error supplement.tex
```

Run the LaTeX command from this directory. The Python script checks the exported
data hashes and regenerates tables; it does not train models, recompute geometric
scores, or independently rerun bootstrap sampling. The CSVs are frozen aggregate
outputs, not raw predictions. Full private verification against saved predictions
and bootstrap arrays was performed before export.

Contents:

- `selection_scores.csv`: absolute discovery-validation objective at 30/60/90.
- `validation_rates.csv`: complete discovery curves, by stage, input and seed.
- `training_histories.csv`: discovery/evaluation online minibatch loss histories;
  these are training-mode losses, not end-of-epoch validation losses.
- `rates.csv`: absolute accuracy and paired-plan intervals at both budgets.
- `contrasts.csv`: input contrasts, absolute budget gains and budget-by-input
  contrasts, including four-stage means and stage changes for R90/D200/D1km.
- `per_seed_macro.csv`: seed-specific user-macro accuracy, not ensemble accuracy.
- `grid_weight_selection.csv`: eight original discovery-validation scores for
  last-state weighting in the 800-m grid at four GPS-point fractions; proportions.
- `grid_weight_contrasts.csv`: original paired held-out grid contrasts, in
  percentage points. The selected weight is exactly the uniform anchor (1/32),
  so their zero difference is an identity, not independent equivalence evidence.
  This check does not apply to continuous retrieval, fixed minutes, neural models
  or first-and-last input. Its aggregates are preserved without new experiments.

Method tokens: `uni` = GRU; `bi` = BiGRU sensitivity. `first_last` retains the
two observed endpoints; `last` retains only the latest point. `e30`/`e60` denote
epoch budgets. `budget_change_*` is the 60-minus-30 difference in the named
quantity. All estimates/intervals in rates and contrasts are percentage points;
per-seed and validation rates use proportions. Validation `nll` uses the nearest
fit-medoid class, including unsupported endpoints, and is not the selection
objective. Discovery fixed minutes have 29 validation users; evaluation fixed
minutes have 36. These populations must not be interchanged.

The main paper's figure/table retain 30 epochs. This supplement is a post-hoc
sensitivity, not new independent confirmation or an equivalence analysis.
