# Benchmarking GPAP — the measurement protocol

> **Reader:** anyone measuring GPAP — the rules that keep a number honest on this class of hardware.

Every rule below was once a wrong number in this project. The measurements that established them are
in [`findings/INSIGHTS.md`](findings/INSIGHTS.md) ("Measurement methodology") and in the findings
files each section links. Comparing GPAP with other tools is a paper's work, and the rules for it
live with the paper ([papers/](papers/README.md)); a section number missing here is one that moved
there. §1 to §3 hold for every measurement, §4 to §10 are about the sampler, and §11 is about
checks, probes, mining and vivification.

## 1. Check the power state first

`gpap info` reports the device and warns about a power cap. Laptop GPUs run under power caps and
battery clock profiles that lower every rate alike. Read SM clocks during a run, not idle. Ratios
measured in one power state are valid; absolute numbers across states or GPUs are not.

### 1b. Clocks move during a run

The clock moves within a run, and the instances before a row change the clock that row runs at. So a
few-percent difference between runs on different days is not resolvable, and neither is one between
sweeps with different work in them. Valid: interleaved A/Bs in one session with the arm order
alternated (`scripts/perf_ab_trees.py` does this for the sampler, across two checkouts); model
counts, which are clock-independent (§3); ratios within one sweep.

## 2. Under WSL2 the GPU spills, it does not run out of memory

There an oversized batch migrates to host memory over PCIe and throughput collapses silently. On
CUDA half the memory reserve is kept at every allocation ([ENGINE.md](ENGINE.md) §7), so a pinned
batch past the card fails with `MemoryError` instead; `--mem-reserve none` keeps only the refusal of
a buffer past free memory, and OpenCL has none. Never probe for the largest K that "works". Validate
every change to batch sizing, and any run with the reserve lowered, while watching `nvidia-smi`, and
stop the run when less than half the default reserve (512 MiB) is left free, or, with the reserve
lowered, when almost nothing is: if it gets there, the sizing is wrong.

## 3. The no-change gate, and what counts as a verdict

The sampler is seeded, so same-seed repeats replay identical trajectories and measure timing noise
only. Any change to portfolio membership or chunk count shifts RNG consumption, and on low-success
instances the rates then swing widely either way: a consistent loss can be pure draw luck.

**A change that should not move an answer is gated by `gpap gate`**, not by rates:

```bash
gpap gate --fetch     # once: the formulas, by hash from a public database
gpap gate             # this checkout against where it left main; --set wide for engine changes
```

It builds both versions and compares what the engine's contract fixes about each call in
`gpap/gate/worker.py`; random formulas are also held to a pure-Python propagator, and the new
version to itself under the settings that may change only speed. It passes (status 0) only where
every formula, and every kind of call this backend has, was compared. The sampler runs unmined at a
pinned batch, configuration, seed and count, since any of them left free changes the models by
itself. Put the last line in the pull request: it names both versions, what part of a gate was
asked for, and the calls that were not made, such as the sampler's on OpenCL.

**A throughput verdict** needs an interleaved same-session A/B (§1b) at pinned config,
best-of-N per arm, or a multi-seed (5+) fixed-config shootout comparing medians
(`gpap bench --seeds 5 6 7`). Never compare two builds on one free-bandit run: the arms may simply
have chosen different configs. `implications_per_s` is bandit-independent engine work and the right
cross-build number when pinning is impossible.

## 4. Throughput is measured with nothing leaving the GPU

The timed run is `collect=False`: models stay on the device, and inside the window a chunk reads
back only counts: its complete rows and the decision rounds each row used. Everything that delivers
samples — the bit projection `--out` writes, `distinct_projections`, the coverage pass and the
soundness self-test — runs off the timing path and is billed separately (`out_project_s`,
`phases_diag`), and so is `unique_sps_est = raw × distinct_frac`. `distinct_frac ≈ 1.0` on every
non-tiny space; on tiny circuit spaces the count is the honest number.

### 4b. Charge both samplers for the same deliverable

`gpap bench --cmsgen` runs CMSGen, a CPU sampler, beside GPAP. Stock CMSGen writes every sample,
which on wide formulas costs more than sampling them. `scripts/build_cmsgen.sh` builds it with
`--nowrite` (emit nothing), `--statsevery` (its own work counters) and `--maxtime` (stop at the
budget with an exact count). `gpap bench` uses them, and marks a stock binary's row
`cms_mode="write"`. CMSGen runs on one CPU core, so quote a ratio with the `cpu` recorded in the
results.

## 6. `--n-time` is a delivery target — quote the delivered count

The batch is the unit of work, so a run overshoots to the end of a chunk (a small formula at the
batch cap returns far more than `-n 100`) and can fall short when `--time-limit` or the
zero-progress stop fires (marked `<` after the count, `chunk_capped` in the JSON).
`samples_per_s` is the best config's steady-state rate; `sps_e2e_total` includes setup. `--out`
never extends the run — the file holds `min(-n, --max-samples, delivered)` rows
([`findings/CLI_DELIVERY_FINDINGS.md`](findings/CLI_DELIVERY_FINDINGS.md)).

## 7. Across GPUs

Pin `--k-cap N` and the config on every arm, and give the run several chunks (`--n-time 2000000
--time-limit 20`; a run that ends in one chunk measures first-chunk overhead). Read `engine.batch`,
`engine.k_cap` and `succ` back from every row: success is a property of the formula and the config,
so a success rate that differs across machines is a confound, not a result. The miner is
wall-budgeted, so a faster GPU also learns a different clause set. Expect roughly the ratio of the
cards' SM counts; a bigger batch buys little
([`findings/CROSS_GPU_FINDINGS.md`](findings/CROSS_GPU_FINDINGS.md)).

## 8. Which number to quote

- **Steady-state vs end-to-end.** `samples_per_s` excludes parse, construction, ELS, warmup and
  mining. Print both; quote the `e2e` column for a delivered-samples claim.
- **Rare targets.** At random output pins CPU rejection sampling beats every CNF sampler, so a
  win there is not a sampling result. Quote `--target rare` and report `p_acc` / `amp` beside it.
- **Screen degenerate cells first, then bucket**: vacuous pins (the pinned outputs are constant,
  so every input sequence hits them) and zero-search cells (models emitted with zero decisions and
  zero implications). Vacuity belongs to an instance at a depth and a pin, so measure it per
  row (the rejection baseline's acceptance rate); a list of instance names is only a fallback
  for rows recorded without that measurement.
- **No best-of-encoders**: one row per (family, encoder).
- **A uniformity claim names its config and carries its controls**
  ([`findings/UNIFORMITY_FINDINGS.md`](findings/UNIFORMITY_FINDINGS.md) §4b).

## 9. Result JSON is versioned

`gpap bench` writes `"schema": 4`. Readers take columns with `.get()`, so old and new rows can
sit in one file; the version tells a reader which columns a row could possibly have. A field
that changes meaning is a version bump, never a silent rename. Schema 4 dropped the `uniformity`
column.

## 10. Running the suite: `gpap bench`

`gpap bench 'path/*.cnf'` samples every instance the glob matches and writes one JSON row per
instance to `--output` (the schema is §9). Circuits are unrolled the way `gpap sample` does it
(`--cycles`, `--target`, `--pin-outputs`; [SAMPLING.md](SAMPLING.md)).

- `--cmsgen BIN` adds a CMSGen arm on the very CNF GPAP sampled, with the same request and
  budget (§4b).
- `--encoders tseitin abc:fast` runs each circuit through each encoder in one process: one row
  per (instance, encoder), and never the better of the two (§8).
- `--time-limit` is also the CMSGen arm's timeout, so `0` (no limit) is refused here.
- A failing instance becomes an `error` or `skipped` row instead of stopping the suite. Rows are
  written after each instance, and `--resume` skips the ones already in `--output`; it refuses to
  append rows whose CMSGen arm differs from the file's, because a missing count would read as a
  zero.
- Every row records the engine it ran on (`engine`: the packed layout, the kernel, the batch and
  its cap), so a run on another machine can be checked against it (§7).
- `--seeds` repeats each instance under several seeds; `--twise` adds 2-wise coverage, a spread
  metric and not a uniformity test; `--sim-baseline` adds the rejection-sampling baseline.

## 11. Checks, probes, mining and vivification

- **Time a loaded engine, after one untimed call**, which allocates the rows. A fixpoint moves the
  engine's starting point, and `vivify` with `replace` changes its clauses, so a second one on the
  same engine is a different, smaller job: time each once per new engine, and before a fixpoint make
  the untimed call a plain sweep (`LiteralProbe.probe()`). The time `gpap mine` reports includes
  building its engine. Elsewhere report parsing and building apart.
- **Fix the work, not the time.** Under a `seconds` budget two builds do different work. Run without
  one (`gpap mine --seconds 0`, with the same `--max-tuples`), and check that both arms return the
  same answers and report the same work (`probed`, `VivifyStats.tests`). A fixpoint's `marked` and
  `launches` may differ between runs.
- **State the size of the call:** how many sets or clauses, and how long. A launch has a fixed cost,
  so small calls are slower per set.
- **State what is read back.** Flags and counts run on the queue; assignments and satisfied-clause
  counts run in chunks ([ENGINE.md](ENGINE.md) §6b). `gpap_engine_queue_stats` says which path ran,
  and `GPAP_QUEUE=0` is the chunked control (vivification has none).
- **Alternate the arms in one session** (§1b), one engine alive at a time.
