# feedrank — a two-stage lock-screen feed recommender

A news-feed ranking system built end to end: a PySpark point-in-time feature
pipeline, FAISS retrieval, a LightGBM/DCNv2 ranker, and a FastAPI service that
scores a slate behind an HTTP endpoint — with an offline/online parity check,
verified model export, and drift/calibration monitoring wired in.

The dataset is [MIND](https://msnews.github.io/) (Microsoft News: ~160k
articles, 15M impressions, 1M users), released under the Microsoft Research
License Terms for non-commercial research. A synthetic generator produces
byte-compatible MIND-format files so the whole pipeline runs — and is tested —
without the download.

---

## What this is actually about

The modelling here is deliberately unexciting. The parts worth reading are the
three places where recommender systems usually break silently:

**1. One feature implementation, two callers.**
[`features/contract.py`](src/feedrank/features/contract.py) is the only code
that turns state into a model input vector. The Spark job calls it through
`mapInPandas`; the FastAPI handler calls it directly. Neither reimplements any
of the arithmetic, so the two paths cannot drift apart in the usual way — by
someone fixing a formula in one of them.

The trick that makes this possible online is storing decay **accumulators**
rather than decayed values. A recency-weighted counter normally can't be
cached, because its value depends on "now". But exponential decay separates:

```
w(t) = 0.5 ** ((t - t_j) / halflife)
     = exp(-lam * (t - t_ref))  *  exp(lam * (t_j - t_ref))
       \___ depends on t ____/     \___ depends only on the event ___/
```

So the batch job persists `A = Σ exp(lam * (t_j - t_ref))` — time-independent —
and the `exp(-lam * (t - t_ref))` factor is applied at scoring time, by the
shared module, on both paths. Because `t_j ≤ t_ref`, every term is in `(0, 1]`
and the accumulator can't overflow no matter how long the history is.

**2. Point-in-time correctness, enforced two different ways.**
Item statistics use a bucketed cumulative window: events are folded into hourly
buckets, then each bucket reads `rowsBetween(unboundedPreceding, -1)` over
*earlier* buckets only. Bucketing before the window is what removes
same-timestamp leakage — with a raw `rangeBetween` on seconds, a click and its
own impression sharing a timestamp can see each other, which is exactly the
leak that inflates offline CTR features.

User state is replayed chronologically per user
([`features/user_state.py`](src/feedrank/features/user_state.py)): snapshot the
state, *then* fold in the impression. That ordering is the whole guarantee, and
it is forty lines of sequential code rather than a window-frame boundary where
an off-by-one is invisible.

**3. The checks are allowed to fail, and two of them did.**
The ONNX export gate rejected the LightGBM model (below). The PSI monitor
exposed a bug in its own binning. Both are documented rather than tidied away.

---

## Results

All numbers below were produced by the pipeline on this machine and are in
[`reports/`](reports/). **They are measured on the synthetic dataset** (1,500
users / 900 items / 6,735 impressions), not on real MIND — see
[Honest limitations](#honest-limitations). The synthetic data comes from a
learnable generative process, so the AUC is much higher than MIND would give;
treat it as evidence the pipeline works, not as a modelling result.

### Ranking (dev split — the last day, untouched during training)

| Scorer | grouped AUC | nDCG@10 | MRR |
|---|---|---|---|
| **LightGBM** | **0.9820** | **0.9164** | **0.8909** |
| DCNv2 | 0.9289 | 0.7316 | 0.6431 |
| Popularity (smoothed item CTR) | 0.5191 | 0.2504 | 0.2074 |
| Random | 0.4949 | 0.2284 | 0.1876 |

Grouped AUC is per-impression and averaged, as the MIND leaderboard computes
it — not pooled AUC over all rows, which reads several points higher because it
gets credit for separating an easy impression from a hard one, a comparison the
feed never has to make. Both are reported in `reports/metrics.json` (pooled:
0.9937). Impressions with no positive are skipped rather than scored as 0 or 1,
which is why 201 of 939 dev impressions are scoreable.

The split is three-way and temporal — `fit` (98,520 rows) / `valid` (17,400) /
`dev` (18,780). Early stopping and calibration fit on `valid`; `dev` is scored
once at the end. The two-way split most projects use tunes the model on the set
it reports.

### Serving latency

Single uvicorn worker, 200 candidates per request, client-side wall clock,
first 200 requests discarded as warmup.

| Config | p50 | p99 | throughput |
|---|---|---|---|
| 1 worker, concurrency 1, FAISS retrieval in the loop | 20.4 ms | **22.1 ms** | 50 rps |
| 1 worker, concurrency 1, client-supplied 200-slate | 19.9 ms | 21.7 ms | 50 rps |
| 4 workers, concurrency 4 | 28.6 ms | 50.6 ms | 126 rps |
| 4 workers, concurrency 8 | 55.2 ms | 141.4 ms | 139 rps |

Repeated runs of the top config gave p99 = 22.1 / 22.8 / 22.8 / 23.8 ms, so
treat it as ~22–24 ms rather than a single figure. One earlier sample read
36.9 ms while another benchmark was still tearing down — worth stating, since a
p99 measured on a busy laptop is not a clean number.

Server-side breakdown of the canonical config (mean ms): features 9.7,
item-state fetch 1.6, FAISS retrieval 0.6, scoring 0.7, sort 0.07.

Two things that measurement showed and assumption would not have:

- **Retrieval is not the bottleneck; feature assembly is.** FAISS HNSW over 900
  items answers in 0.6 ms. Feature assembly is 10 ms, and getting it there took
  a profiler: the first version ran at 246 ms because the handler assigned
  ~20 DataFrame columns one at a time (each reallocating the block manager) and
  because `isinstance(x, typing.Mapping)` routes through
  `typing.__instancecheck__`. Building the frame in one constructor call,
  memoising the per-user accumulator total on object identity, and replacing a
  per-row type scan with an attempted `np.stack` cut the shared feature
  function 10.1 ms → 2.3 ms and the in-process request path 15.2 ms → 9.3 ms.
- **In-process concurrency buys nothing here.** Going from concurrency 1 to 8 on
  one worker moved throughput 51 → 68 rps while p99 went 21 → 169 ms: CPU-bound
  scoring under the GIL just queues. Four processes got 139 rps. The scaling
  lever is process count, not threads.

After that 4× refactor of shared code, the parity check still reported
bit-exact agreement — which is what it's for.

### Offline/online parity

```
PASS: 640 rows x 24 features compared, 0 violations (atol=1e-05, rtol=0.0001)
max |offline - online| = 0
```

Rows are restricted to the cutoff bucket, and within it each user's first
impression. That is the only window where the offline row and the online
snapshot describe the same instant: the snapshot holds state as of the cutoff,
so a row from Tuesday legitimately disagrees with it and comparing them would
report a failure that is really correct behaviour. Getting this right required
making the snapshot an explicit "state as of `cut_ts`" materialization rather
than the terminal state — the terminal state includes the user's own last
impression, while the training row for that impression was built from the state
*before* it.

The comparator has negative controls in
[`tests/test_parity.py`](tests/test_parity.py): a single perturbed cell, two
swapped feature columns, and one row served with another row's state are each
asserted to be caught and named. A parity check that cannot fail is worse than
none, because it buys false confidence.

### ONNX export — rejected for LightGBM, verified for DCNv2

`export_onnx` converts, then re-scores 4,096 held-out rows through both paths
and refuses the artifact if they disagree. For LightGBM they do:

| percentile of \|ONNX − native\| | value |
|---|---|
| p50 | 1.9e-08 |
| p90 | 3.2e-08 |
| p99 | 7.8e-08 |
| p99.9 | **0.123** |
| max | **0.150** (12 of 4096 rows, 0.29%) |

Not a converter bug — precision. ONNX's `TreeEnsemble` stores split thresholds
as float32 while LightGBM keeps float64. Several features here are exact ratios
that pile up on discrete values (`cat_affinity` is exactly 0 or exactly 1 for a
large share of rows), and LightGBM places thresholds at midpoints that round, in
float32, to the data value itself — so `x <= threshold` flips and the row lands
in an unrelated leaf. A max-only gate would read as a rounding nit; the
percentile breakdown is what shows it's bimodal "mostly exact, occasionally a
different leaf". The service runs the native booster and `/healthz` says so.

DCNv2 is dense float arithmetic with no branch decisions and exports cleanly at
max\|Δ\| = 1.3e-07, so it serves through ONNX.

### Calibration

AUC is invariant to any monotone transform of the score, so it cannot detect
miscalibration at all — which matters as soon as the score is used for anything
but a single sort. DCNv2 trains with `pos_weight` against a 1.2% base rate,
which ranks well and produces badly inflated probabilities. Platt scaling
fitted on `valid`:

| | Brier | Brier skill vs base rate | ECE |
|---|---|---|---|
| DCNv2 raw | 0.05492 | −3.559 | 0.0679 |
| DCNv2 calibrated | 0.01096 | **+0.090** | 0.0065 |
| LightGBM (calibrated) | 0.00608 | +0.495 | 0.0012 |

Calibration is monotone, so no rank metric moves — `tests/test_serving.py`
asserts the ordering is preserved.

### Drift

PSI, reference = train window, current = dev, bin edges from the reference only.
Two findings worth more than the numbers:

- `dow_sin` / `dow_cos` show PSI ≈ 12 — the largest in the report and
  **not a data problem**. Dev is a single day, so day-of-week is near-constant
  in it. The monitor is correctly describing the geometry of the evaluation
  split. In production, reference and current windows should both span whole
  weeks, or cyclical time features should be excluded from the sweep.
- `is_cold_item` moved 0.37 → 0.21 and the first implementation reported
  **PSI 0.0000**. Quantile edges on a 0/1 flag collapse to one bin, and a
  one-bin PSI is identically zero however far the rate moves — a blind monitor,
  not a stable feature. `_bin_edges` now splits low-cardinality features between
  their observed values; it reports 0.1165. There's a regression test.

Score PSI train → dev is 0.0005 (stable), and dev mean predicted 0.0119 vs
observed 0.0122.

### Retrieval

MiniLM-L6-v2 (384-d, L2-normalised) over title + abstract; FAISS `IndexHNSWFlat`
with inner product, M=32, efConstruction=200, efSearch=128. **recall@200 ≈ 0.91
against exact search** (0.904 and 0.907 on two builds — HNSW graph construction
is randomised, so this moves a little run to run), measured rather than assumed.
That figure is pessimistic here: with only 900 items, k=200 is 22% of the
catalogue, which is the regime HNSW is worst in. The same measurement runs on
any catalogue size — `reports/retrieval.json`.

---

## Running it

```bash
python -m venv .venv && .venv/Scripts/activate     # or source .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e .

python scripts/run_all.py --variant synthetic       # everything, ~5 min
python scripts/run_all.py --variant small           # real MIND-small
```

Or stage by stage:

```bash
python scripts/prepare_data.py   --variant synthetic
python scripts/build_embeddings.py --variant synthetic
python scripts/build_features.py --variant synthetic   # Spark
python scripts/train.py --model lightgbm               # or dcnv2
python scripts/serve.py                                # :8000
python scripts/check_parity.py --rows 1000             # exit 1 on violation
python scripts/loadtest.py --requests 1500 --concurrency 1
python scripts/check_drift.py
pytest -q                                              # 79 tests
```

Redis is optional — `scripts/load_redis.py` populates it and the service uses it
when reachable, falling back to an in-process snapshot of the identical payloads.

```bash
curl -s localhost:8000/rank -H 'content-type: application/json' \
  -d '{"user_id": "U42", "k": 5}'
```

---

## Layout

```
src/feedrank/
  features/contract.py       ← the shared feature implementation
  features/user_state.py     ← point-in-time replay (offline + snapshot)
  features/spark_pipeline.py ← PySpark job
  retrieval/{embed,index}.py ← MiniLM embeddings, FAISS HNSW, recall probe
  ranking/{model,metrics,dataset}.py
  serving/{app,feature_store,runtime}.py
  monitoring/{drift,calibration,latency}.py
  parity/check.py
scripts/                     ← one entry point per stage, plus run_all.py
tests/                       ← 79 tests
reports/                     ← every number in this README
```

---

## Honest limitations

- **The reported numbers are synthetic, not MIND.** The pipeline runs on real
  MIND via `--variant small`, but the metrics above come from the synthetic
  generator. Synthetic click probability is an explicit function of features the
  model gets, so 0.98 AUC reflects a learnable process, not modelling skill. On
  real MIND expect grouped AUC in the 0.65–0.70 range, and the published
  NRMS/LSTUR comparison this project is set up for is not yet run.
- **Redis was never exercised under load.** No Redis or Docker on the build
  machine, so the latency figures use the in-process store — `item_state` at
  1.8 ms excludes network RTT. The Redis backend is tested against `fakeredis`,
  which covers serialisation and MGET batching but not timeouts or partitions.
- **Spark ran in `local[*]` on one machine**, and on Windows the native parquet
  writer needs a Hadoop `winutils.exe`, so the job falls back to streaming
  partitions out through `toLocalIterator` + pyarrow. That fallback dominates
  the job's wall time (it pulls every row through the driver) and would not be
  used on a cluster, where the native writer path is taken instead. The whole
  feature stage is ~95 s at this data size.
- **Latency was measured on a developer laptop under closed-loop load.** A
  closed loop under-reports queueing delay near saturation; the throughput
  column is what indicates how close each configuration was.
- **MIND has no true position labels for retrieved candidates.** The retrieval
  stage can be measured for recall against exact search, but not for end-to-end
  recommendation quality, because the logs only contain the slate the
  production system actually showed.
- **`user_item_cos` and `subcat_affinity` dominate feature importance**, which
  is partly an artifact of the synthetic generator building clicks out of
  category affinity. That ordering should not be expected to hold on MIND.

## License

Code MIT. MIND is governed by the Microsoft Research License Terms and is not
redistributed here.
