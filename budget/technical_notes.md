# Technical notes and secondary contrasts

Differences are in percentage points with paired 95% intervals unless specified. Full = full prefix; Ends = first and latest fixes; Last = latest fix only. See saved_results/outputs/contrasts.csv for all full versus latest contrasts. The main comparison uses 30 epochs.

## Training budget
Only the epoch budget was varied. Discovery used 2,712 fit and 682 validation records/30 users; common minutes retained 1,696 fit records/30 users and 411 validation records/29 users. Catalogues and normalization were derived from fit records only. Preprocessing remained cut-before-thinning for minutes and cap-before-cut for fractions.

Sixty discovery fits covered two protocols, two directions, three inputs and five seeds, with validation every five epochs through 90. The budget was selected from 60/90; 30 was an anchor. Absolute user-macro Hit@R90 was averaged equally across stages, seeds, inputs, directions and protocols, not optimized for a contrast. Ties within $10^{-12}$ favoured 60. Scores at 30/60/90 were 38.812/38.926/38.768%, selecting 60 before evaluation; these differences are not significance tests.

The same budget was applied to all 60 evaluation fits with the original seeds and training orders, without input-specific or test-based stopping.

Original paired bootstrap plans retained four-stage vectors and seed-averaged correctness across budgets. At 60 epochs, point-fraction full-minus-last stage changes were $-5.57$ [$-9.66$, $-1.82$] for GRU and $-9.08$ [$-13.48$, $-5.08$] for BiGRU. GRU full minus first-and-last remained negative at 50%, $-1.97$ [$-3.89$, $-0.08$]. All per-stage budget changes in full-minus-last and full-minus-ends included zero; BiGRU's ends-minus-last gain decreased at 66 and 75%.

From five to 40 minutes, the full-prefix gain over the latest fix alone changed by 3.53 [$-0.11$, 8.19] points for GRU and 3.65 [0.02, 8.15] for BiGRU at 30 epochs. At 60 epochs the corresponding changes were 2.87 [$-0.79$, 7.53] and 2.71 [$-0.98$, 7.38]. The BiGRU interval excluded zero only at 30 epochs. Complete rates and contrasts, including D200/D1km and paired budget changes, are retained in the artifact.

## Matched Input Checks
For each method and contrast, the four point fractions were treated as one family in a Bonferroni sensitivity check. For GRU full minus two points, the 98.75% intervals were [$-6.38$, $-0.09$] at 25% and [$-4.69$, 0.45] at 50%. For retrieval full minus last they were [1.77, 11.23] and [$-0.61$, 11.13], respectively.

## Last-position control.
At each stage, the two differences in Figure 1 sum to the full-prefix gain over the latest fix in saved_results/outputs/contrasts.csv, before rounding. Its interval is computed from paired draws, not by adding interval endpoints.

For continuous retrieval, this gain changed by $-7.36$ [$-11.65$, $-3.58$] points from 25 to 75%. With two fixes, the gain was 5.53 [1.58, 9.65] points at 50% and changed by $-6.89$ [$-10.87$, $-3.51$] from 25 to 75%. The decline was thus observed without grid quantization or intermediate positions.

The corresponding change for the full prefix was $-5.99$ [$-10.31$, $-2.12$] for GRU and $-7.08$ [$-11.32$, $-3.27$] for BiGRU. For both, the full-prefix gain was positive in every seed at 25%, but its intervals included zero at 50, 66 and 75%. BiGRU's two-point gain over the latest fix was 8.89 [4.42, 13.91] at 25%.

## Shared test records.
On the 908 common recordings (36 users), paired 95% intervals used 10,000 draws (seed 20261206). At 25% and 50% of points, full minus last for retrieval was 6.56 [0.85, 13.76] and 1.06 [$-6.94$, 7.81] points. For the 30-epoch GRU at 25%, full minus last was 3.81 [$-0.66$, 9.24]; Section 4.5 gives the two-point contrast. Observation times, preprocessing and eligible histories still differ by protocol.

## Fixed-minute details.
At 20 minutes, full minus two points was $-1.48$ [$-3.05$, $-0.07$] for BiGRU Hit@R90 and $-2.14$ [$-4.35$, $-0.45$] for retrieval D1km on the common records.

For retrieval, the full-prefix gain over the latest fix changed by $-1.54$ [$-9.52$, 4.63] points from five to 40 minutes. Neither D200 nor D1km showed a consistent gain over the latest fix.

## Dynamic membership and fix age.
The dynamic results file distinguishes all eligible histories from those of users with queries. Eighteen histories belonged to a user with no common query and no dynamic query at 40 minutes. In dynamic retrieval, two points improved on the last fix by 2.10 [0.04, 4.59] and 3.46 [0.21, 6.84] points at five and 20 minutes. Neither interval excluded zero after adjustment across four cutoffs.

See cutoff_checks/outputs for population counts, all dynamic estimates and the fresh-fix subset.

## Representation and current-state weight.
For grid retrieval, the full-prefix gain over the last state changed by $-7.23$ [$-12.52$, $-2.52$] points from 25 to 75%. With alignment held fixed, the gain in continuous coordinates minus that on the grid averaged $-0.40$ [$-1.92$, 1.08] points across fractions. At fixed minutes this difference was negative, with intervals excluding zero at 20 and 40 minutes. Its change from five to 40 minutes was $-1.42$ [$-4.97$, 1.57] points.

In a separate check, the last squared grid-state distance was weighted by $\alpha$ and each earlier state by $(1-\alpha)/31$; other grid settings were fixed. Values of 0, $1/64$, $1/32$, 0.1, 0.25, 0.5, 0.75 and 1 were compared on discovery. Mean user-macro Hit@R90 across four fractions was uniquely highest at $1/32$ (44.403%), locked before evaluation on 1,475 records/37 users. This is uniform weighting, not independent equivalence evidence. Only grid retrieval and point fractions were tested, not continuous, fixed-minute, recurrent or first-and-last comparisons. Selection scores are retained in the artifact.

## Resource Replay
Frozen continuous retrieval and 30-epoch GRU were replayed without fitting on an Intel Core i5-8259U (PyTorch 2.12.1, one CPU thread, batch size one). Timing used seed 20260723; predictions were verified against saved outputs. The capped full prefix was reprocessed at each query; streaming GRU hidden-state updates were not evaluated.

One warmup preceded three measured passes, with the budget fixed before measurement. Queries were shuffled (seed 20261209) and arm order alternated. Wall and process-CPU clocks separated preparation from prediction, excluding file reads, model loading and assertions.

Per-query medians were aggregated over records, with linear P95 interpolation; costs are query-weighted, not user-macro. Speedups are medians of within-query Full/Ends ratios.

Two raw fixes used 48 bytes (three float64 values each), excluding container overhead; the full-buffer median reached 11,400 bytes at minute 40. Full buffering preserved exact cutoff-local recapping, not a memory lower bound. Prepared retrieval inputs used 512/32 bytes and GRU inputs at most 4,000/40 bytes (full/ends). Per-cutoff retrieval index files occupied 1.43/0.26 MB; GRU checkpoints remained 381,410 bytes, with shared catalogues.

Resident memory was sampled every millisecond in separate single-arm processes and checked against Linux peak memory. At minute 40, sampled peaks were 387.2/384.3 MiB for GRU and 69.3/68.0 MiB for retrieval. Two-point buffer updates were slightly slower: median cumulative times 0.229 versus 0.187 ms through that cutoff. All-stage measurements are in the artifact. Shared-machine contention, warm caches and unchanged GPS acquisition preclude mobile-energy or end-to-end speed claims.

## Implementation Details

Discovery users were sampled without reference to outcomes (seed 20260723), ten per record-count tertile. Both ground-mode and unlabelled records were retained. Whole files were excluded for overlap with labelled airplane, boat, ferry, ship or helicopter intervals.

The equirectangular projection uses an Earth radius of 6,371,008.8 m and scales longitude by the cosine of the origin latitude. Coordinate-wise training medians define the origins: retained points for retrieval and endpoints for the catalogue. The same Earth radius applies to haversine errors. Medoid ties follow trajectory identifier; each component's smallest identifier sets catalogue order. Support radii are interpolated at sorted index 0.9(n−1) before reassignment to nearest medoids. The Gaussian kernel is normalized over the personal candidate pool before top-ten voting.

GRU discovery compared 32 and 64 hidden units, both encoding directions and 10, 20 and 30 epochs. Normalization uses training coordinates with standard deviations floored at one metre. Full prefixes contain at most 200 retained observations. Relative progress runs from zero to one over the observed input; latest-only uses one and zero displacement. Two-point displacement is recomputed from the retained coordinates. Model inputs and labels never use other users' output classes.
File counts refer to the full archive, mode labels to the evaluation users.

## Data audit.
Version 1.3 contained 18,670 PLT files for 182 users, versus 17,621 documented trajectories. Checksums cover scores, measurements and scripts, not raw GPS files.

Sequential exclusions for point count (306), duration (993) and non-ground overlap (19) left 17,352 files before user filtering.

Of the 5,845 evaluation-cohort records, 3,998 had no dominant point-level label. Known dominant labels were bus (609), walking (515), bicycle (507), subway (105), car (75), taxi (25) and train (11).

## Retrieval settings.
Grid sizes 200/400/800 m, kernel widths 1/1.5/2.5 cells and top-5/10/20 were compared on discovery; 800 m, 2.5 cells and top-10 were selected. The 32-state alignment was fixed at the midpoint of the geometric resolution search (16/32/64). The equivalent 2-km bandwidth is retained for continuous retrieval; division by 800 only converts units. Catalogue neighbourhood, sample cap and support definition are retained without retuning.

## Cutoff and numerical rules.
For queries and candidates, evenly spaced indices are rounded to the nearest integer, with ties to even. Both endpoints are retained. In a reduced sequence of $n$ fixes, the prefix ends at the zero-based index obtained by rounding the fraction times $(n-1)$ as above, with a minimum index of one.

Before Gaussian exponentiation, the minimum squared candidate distance is subtracted for stability.

At point fractions, candidates are ordered by squared distance and then by identifier.

At fixed minutes, squared distances in units of $(800 \mathrm{m})^2$ are grouped within $10^{-12}$ of each group's minimum and ordered by identifier. Ties in total region weight are resolved by catalogue order. Exact ties are used for point fractions. At fixed minutes, weights within $10^{-12}$ of the maximum are treated as tied. This tolerance is numerical, not spatial.

## Fitting and paired resampling.
The recurrent output uses an eight-dimensional user embedding, a 64-unit rectified-linear layer and dropout 0.15. Adam uses learning rate 0.003, weight decay 0.0005, batch size 64 and gradient-norm clipping at one. Training seeds are 20260723--20260727. Bootstrap seeds are 20260729 for fractions and 20261115 for common minutes; each dynamic plan uses seed 20261206 paired with the cutoff in minutes.

The artifact replays the paired comparisons from saved scores. It includes training losses and numerical checks but does not reconstruct the raw training inputs.
