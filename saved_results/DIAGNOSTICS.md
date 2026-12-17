# Saved-results robustness checks

These are post-hoc descriptions of the existing fits, not new experiments or
confirmatory tests. All differences below are user-macro Hit@R90 percentage
points. Seed ranges are observed ranges, **not confidence intervals**.

## Early point-fraction result

At 25% of recorded points (1,475 records, 37 users):

| Model | Full minus last | Users positive / negative / tied | Mean after dropping any one user | Five-seed range |
|---|---:|---:|---:|---:|
| Retrieval | +6.02 | 22 / 4 / 11 | +4.89 to +6.35 | Not stochastic |
| GRU | +5.89 | 19 / 16 / 2 | +4.63 to +6.31 | +4.20 to +7.79 |
| BiGRU sensitivity | +7.00 | 23 / 11 / 3 | +5.81 to +7.50 | +4.11 to +9.20 |

The positive macro effect is not due to one user or one fitted seed. It is not
a universal personal benefit: 16 of 37 users have a negative GRU difference.
User signs use seed-averaged correctness, not a significance test per person.

At this stage, GRU full minus first+last ranges from -4.50 to -1.95 across
seeds; BiGRU ranges from -3.35 to -0.52. Their early point estimates favour
the two-point input in all five runs. This does not establish an information
limit or equivalence, and the original BiGRU paired interval includes zero.
The full-minus-last 75%-minus-25% change is negative in all five runs of each
recurrent direction. Later individual-stage effects are less seed-stable.

## Fixed minutes

The common population remains 908 records/36 users. In retrieval, deleting one
user can reverse the full-minus-last mean at 5 or 40 minutes, and its 40-minus-5
change. Consequently, no stable negative temporal trend should be inferred.
For both recurrent directions, the full-minus-last stage-change estimate is
positive in all five seeds, unlike the retrospective point-fraction decline.
Original stage-specific intervals still include zero. Neither sign stability
nor lack of an interval excluding zero establishes equivalence or online utility.

## Training logs

All 60 fits have 30 finite-loss epochs. Checkpoint, history and prediction
hashes passed the private export audit; all 1,800 rounded stdout losses matched
the history files. Initial weights and epoch order matched within all 20
protocol/direction/seed groups, each containing three input arms.

The minimum logged loss occurs in the final five epochs in all 60 fits;
57/60 have a negative linear slope over those epochs. Comparing mean losses
in epochs 16-20 and 26-30, full-input runs decrease by 1.71-4.73% for GRU and
0.47-2.09% for BiGRU on point fractions; the corresponding fixed-minute ranges
are 4.20-5.04% and 4.06-4.74%. Compact arms also continue improving.

There are no per-epoch validation curves or intermediate test predictions.
Training loss alone cannot determine whether longer fitting would improve
held-out accuracy or close the full/two-point gap. Equal budgets are verified;
equal convergence is **not** established. The current evidence supports a
comparison of these fixed-budget fitted predictors only.

## Reproducibility scope

The replay checks 366 stored contrast rows, 216 rate rows and all 2,160,000
scalar paired-draw values (108 columns x 10,000 draws x two protocols).
Table 1 is reproduced byte-for-byte; Figure 1 uses the checked contrasts.
Diagnostics for all three metrics, every stage and every input comparison
are retained in `outputs/`, including results not highlighted above.
This companion starts at scored predictions and does not replace a raw-data
or model-training artifact. No additional fitting was performed.
