# Fixed-minute resource replay

Run `python3 reproduce.py` with NumPy and pandas to verify every data checksum
and rebuild the paper's resource table and the detailed summaries in `outputs/`.
This reaggregates saved measurements; it does not retrain models or remeasure
hardware costs. The archive's `saved_results/` supplies the paired accuracy
analysis. Case and user pseudonyms match that companion; they do not guarantee
unlinkability. No GPS coordinates, dates of recordings, checkpoints, hostnames,
private paths or original user/trajectory identifiers are included here.

## Reading the evidence

- `data/timings.csv.gz`: every measured call, with paired case, arm, cutoff,
  repeat, randomized order, separate preparation/prediction wall and CPU times.
- `data/storage.csv.gz`: received/stored point counts, numerical payload,
  streaming bytearray allocation, and prepared-model input sizes for each case.
- `data/ingestion.csv.gz`: separate cumulative buffer-update replays.
- `data/memory.csv`: baseline, loaded and sampled inference RSS, plus Linux
  VmHWM from fresh single-arm processes. The inherited launcher high-water
  counter initially observed with `getrusage` is not used.
- `data/static_storage.csv`: per-cutoff retrieval index and single-model bytes.
- `data/passes.csv`: pass duration and background machine load, without timestamps.
- `data/protocol.json`: hardware, software, budgets and completed integrity gates.
- `data/accuracy_context.csv`: unchanged full-minus-two-point accuracy differences
  and paired 95% intervals. GRU accuracy averages five fits; runtime uses the
  first inherited fit, selected before measurement.

## Measurement protocol

The common population contains 908 records from 36 users, each extending beyond
40 minutes with at least two fixes by minute five. Historical candidates are the
same 2,438 records at every cutoff, truncated relative to their own starts.
Raw PLT is truncated before capping at 200 observations. Continuous retrieval
uses 32 path-length-aligned positions for full and two observed ends for Ends;
its shared kernel is 2 km, with unchanged top-10, candidates, ties and catalogue.
GRU uses the already fitted, separate full and two-point 30-epoch models.
Neither training nor tuning is part of this resource check.

Each arm sees its own buffer. Ends retains first and latest fixes only, with
recomputed two-point displacement; it never processes the full query before
discarding intermediate points. The full buffer retains all received fixes to
reproduce exact cutoff-local recapping. This is not a theoretical minimum-memory
full-prefix implementation. The recurrent hidden state is not carried between
calls: full capped inputs are replayed as in the fitted predictor. Incremental
hidden-state deployment is a different, unmeasured implementation.

One CPU thread and batch one are used. One complete warmup is followed by three
measured passes with shuffled query order and alternating arm order. Buffers
and static model/index state are in memory before timing. The measured bracket is:

```python
cpu0 = process_time_ns(); wall0 = perf_counter_ns()
prepared = prepare(own_buffer)
wall1 = perf_counter_ns(); cpu1 = process_time_ns()
prediction = predict(prepared)  # includes the destination-coordinate readout
wall2 = perf_counter_ns(); cpu2 = process_time_ns()
```

Disk reads, model loading, correctness assertions and logging are excluded;
timer overhead is not subtracted. Median/P95 summaries first take each query's
median over three repeats, then aggregate across 908 queries. P95 is linearly
interpolated. The paired speedup is the median of each query's full/Ends ratio,
not the ratio of two independently rounded aggregate medians. A mean of
user-level median latency is also reported. Hardware noise is not treated as
independent scientific replication and is not given accuracy-style intervals.

Memory is measured separately from timing in fresh single-arm processes, with
one query buffer and the models/indices for one cutoff resident. Sampling RSS
every millisecond is not an exact allocator peak. Query snapshots are exact-sized;
actual streaming bytearray growth capacity is supplied in the storage file.
Libraries and allocator pages dominate process RAM. Model parameter bytes and
query payload bytes must not be substituted for total RAM.

The stream replay feeds every already parsed fix to both buffer implementations;
full appends while Ends overwrites its latest fix. Cumulative update cost is
reported separately, not silently added to each checkpoint query. Updates were
slightly slower for the two-fix bytearray in this implementation.

Raw payload is 24 bytes per fix (elapsed seconds, longitude, latitude, float64).
File sizes exclude filesystem block allocation and use no compression. Model
and index files, catalogue, identifiers and labels are separate from current-query
storage. Four precomputed retrieval cutoff indices require four times the
per-cutoff stored bytes; one GRU model serves all four cutoffs.

Shared-server CPU measurements do not establish phone latency, battery savings,
network costs, application throughput or an optimal implementation. GPS fixes
are still acquired. No performance guarantee or accuracy-loss margin was tested;
the recorded speed gains do not establish non-inferiority of compact input.
