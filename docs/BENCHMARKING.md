# Benchmarking GPAP — the measurement protocol

> **Reader:** anyone measuring GPAP or comparing it with another sampler — the rules that keep a number honest on this class of hardware.

Every rule below was once a wrong number in this project. The measurements that established
them are in [`findings/INSIGHTS.md`](findings/INSIGHTS.md) ("Measurement methodology") and in
the findings files each section links.

## 1. Check the power state first

`gpap info` reports the device and warns about a power cap. Laptop GPUs run under power caps and
battery clock profiles that uniformly halve every rate (the reference box has been measured at
40 W against an 80 W default). Read SM clocks during a run, not idle. Ratios measured in one
power state are valid; absolute numbers across states or GPUs are not.

### 1b. Clocks move during a run

Sampled every 3 s through a full sweep on the reference laptop, the SM clock while >90% busy
ranged 615–1710 MHz on mains power, and not monotonically with draw: the instance mix ahead of a
row changes the clock that row is measured at. A few-percent difference between runs on
different days is not resolvable, and a GPAP-only sweep is not comparable to a GPAP+CMSGen sweep
(CMSGen's CPU stretch is a GPU idle stretch). Valid: interleaved A/Bs in one session with the arm
order alternated (`scripts/perf_ab_trees.py` does this across two checkouts); model counts,
which are clock-independent (§3); ratios within one sweep.

## 2. The box spills, it does not OOM

On WSL2/WDDM an oversized batch migrates to host RAM over PCIe and throughput collapses silently.
On CUDA half the memory reserve is kept at every allocation ([ENGINE.md](ENGINE.md) §7), so a pinned
batch past the card fails with `MemoryError` instead; `--mem-reserve none` keeps only the refusal of a buffer past free memory,
and OpenCL has none. Never probe for the largest K that "works"; validate every change to batch
sizing, and any run with the reserve lowered, under an `nvidia-smi` kill-switch
(`used > ~11 GB of 12 → pkill`). If it trips, the sizing is wrong: revert.

## 3. The no-change gate, and what counts as a verdict

The sampler is seeded, so same-seed repeats replay identical trajectories and measure timing
noise only. Any change to portfolio membership or chunk count shifts RNG consumption, and on
low-success instances per-instance rates then swing ±20–40% either way; a "consistent 0.81×" can
be pure draw luck.

**Seed era boundary, 2026-09-01**: the sampling RNG moved into the core sampler, one stream for
both faces (tests/sampling/test_face_parity.py). Same-seed counts never compare across it.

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
(`gpap bench --seeds 5 6 7`). Never compare two builds on one free-bandit run: at a 30 s budget
the config bandit is a coin flip (1–2 mis-picks in 8 seeds), so the arms may simply have chosen
different configs. `implications_per_s` is bandit-independent engine work and the right
cross-build number when pinning is impossible.

## 4. Throughput is measured with nothing leaving the GPU

The timed run is `collect=False`: models stay on the device, and the per-chunk soundness check
is the only readout inside the window. Everything that delivers samples — the bit projection
`--out` writes, `distinct_projections`, the coverage pass and the soundness self-test — runs off
the timing path and is billed separately (`out_project_s`, `phases_diag`). Rivals report unique
solutions/s; `unique_sps_est = raw × distinct_frac` is computed the same way, off the path.
`distinct_frac ≈ 1.0` on every non-tiny space; on tiny circuit spaces the count is the honest
number (b06-c5 has 64 solutions in total).

### 4b. Charge both samplers for the same deliverable

Stock CMSGen writes every sample as a full N-variable assignment, and on wide formulas that costs
more than the sampling (27.sk_3_32, 50k samples: 0.42 s of generation becomes 3.6 s with the
file). Comparing GPAP-without-emission against CMSGen-with-emission measures file I/O. Build
CMSGen with `scripts/build_cmsgen.sh`, which applies `scripts/cmsgen_gpap_eval.patch`:

| flag | why it exists |
|---|---|
| `--nowrite` | generate, emit nothing — the timed run |
| `--statsevery N` | CMSGen's own propagation/decision counters, flushed (the `Cdec/s` / `Cimpl/s` columns) |
| `--maxtime N` | CMSGen stops itself at the budget and prints an exact `final=1` count. Without it a killed run reports the last `--statsevery` multiple: 81 cells of one campaign read a floored `0` that scored as our win |

`gpap bench` detects the flags, times the `--nowrite` run, records `cms_count_exact`, and marks
a stock binary's row `cms_mode="write"` rather than hiding the handicap. The rate columns pair
like with like: `cms_sps` (per CMSGen's own sampling wall) against GPAP's steady-state rate,
`cms_sps_e2e` (per subprocess wall) against `wall_total`. The GPU rivals are held to the same
rule, re-derived rather than assumed: `eval/rivals/check_emission_symmetry.py` AST-scans what
each rival's own timer wraps. One rival, Recurrent-CircuitSAT, copies its candidates to the host
inside its timed loop; a patch times that copy on its own and the harness deducts it, as GPAP's
own delivery is deducted. Left in, it would lower the rival's rate and flatter us. Evidence:
[`findings/RIVAL_FAIRNESS_FINDINGS.md`](findings/RIVAL_FAIRNESS_FINDINGS.md) §1, §7, §17c.

### 4c. Grant a rival the same share of the machine you take

A GPU rival's batch is the knob K is for us, and its unique/s is near-proportional to it (HTS
295× from batch 100 to 100,000; DEMOTIC 564× from 1k to 1M). The rule: the largest batch it runs
to completion, found by walking down a ladder of batch sizes from 30,000,000
(`eval/rivals/rival_common.run_at_batch`); a size is rejected only when the tool cannot finish on
it, never because it was slow. Their argparse defaults
(`--batch_size 10`) would hand a rival 1/300–1/500 of what it reaches. `num_steps` is taken from
the rival's own artifacts (`RIVAL_STEPS`: DEMOTIC 1, Recurrent 1, HTS 10), tie-broken in the
rival's favour and never swept. RIVAL_FAIRNESS_FINDINGS.md §2, §6.

## 5. Compare against the competitor's own optimized operation

CMSGen's C++ sampler, a solver's in-C `process()` — never a naive pysat re-implementation, which
once inflated a GPU "speedup" 50–100×. Against a paper, quote both the paper's CMSGen number
(footnoted: their CNFs, their CPU) and local CMSGen on our CNFs (ours run ~2–3× faster, because
our unrolls share flip-flop variables).

## 6. `--n-time` is a delivery target — quote the delivered count

The batch is the unit of work, so a run overshoots to the end of a chunk (a small formula at the
batch cap returns ~10⁶ models for `-n 100`) and can fall short when `--time-limit` or the
zero-progress stop fires (marked `<` after the count, `chunk_capped` in the JSON).
`samples_per_s` is the best config's steady-state rate; `sps_e2e_total` includes setup. `--out`
never extends the run — the file holds `min(-n, --max-samples, delivered)` rows
([`findings/CLI_DELIVERY_FINDINGS.md`](findings/CLI_DELIVERY_FINDINGS.md)).

## 7. Across GPUs

Pin `--k-cap N` and the config on every arm, and give the run several chunks
(`--n-time 2000000 --time-limit 20`; a run that ends in one chunk measures first-chunk overhead,
~30% off). Read `engine.batch`, `engine.k_cap` and `succ` back from every row: success is a
property of the formula and the config, so a success rate that differs across machines is a
confound, not a result. The miner is wall-budgeted, so a faster GPU also learns a different
clause set. Expect roughly the SM-count ratio (A100 ~1.8×, L4 ~0.85× of the reference laptop);
K is hygiene, not a lever — 4× the batch bought +2.8%.
[`findings/CROSS_GPU_FINDINGS.md`](findings/CROSS_GPU_FINDINGS.md).

## 8. Which number to quote

These rules apply to any comparison. The TACAS 2027 submission's evaluation enforces them in one
place, `eval/artifact/paper_tables.py`, which every table and figure imports
([`papers/tacas-27/README.md`](papers/tacas-27/README.md)).

- **Steady-state vs end-to-end.** `samples_per_s` excludes parse, construction, ELS, warmup and
  mining (a median 21% of GPAP's wall); CMSGen's rate carries its setup. Print both; quote the
  `e2e` column for a delivered-samples claim.
- **Against another GPU sampler, one clock — its own.** Compare unique solutions per second on
  the rival's own timer, less anything inside it that is not sampling (such as copying samples to
  the host), against GPAP's steady-state unique/s. Report the rival's whole published benchmark
  set, not a subset. The TACAS 2027 submission's protocol applies this rule
  ([`PROTOCOL.md`](papers/tacas-27/PROTOCOL.md)).
- **Rare targets.** At random output pins CPU rejection sampling beats every CNF sampler, so a
  win there is not a sampling result. Quote `--target rare` and report `p_acc` / `amp` beside it.
- **Screen degenerate cells first, then bucket**: vacuous pins (the pinned outputs are constant,
  so every input sequence hits them) and zero-search cells (models emitted with zero decisions and
  zero implications). Vacuity belongs to an instance at a depth and a pin, so measure it per
  row (the rejection baseline's acceptance rate); a list of instance names is only a fallback
  for rows recorded without that measurement.
- **The zero ledger is symmetric**: `CMSGen=0`, `GPAP=0` and `both=0` are columns that sum, with
  the geomean's instances, to the instance count. A geomean over fewer than three instances is
  flagged, not quoted.
- **No best-of-encoders**: one row per (family, encoder). Selecting on the published ratio lets
  the rival's number choose which of our runs is shown.
- **A CMSGen ratio travels with its CPU** (`cpu` is in every row): the same suite reads 46× on
  one host and 99× on a host whose CPU is 0.41× as fast.
- **Uniformity claims name a config and carry their control** — an exactly uniform sampler that
  must pass on the same instances; a known-biased one that must fail shows the test can Reject
  at all, and is cited from where it was measured rather than re-run per campaign — and an
  Accept is "not caught", never "uniform" ([`findings/UNIFORMITY_FINDINGS.md`](findings/UNIFORMITY_FINDINGS.md) §4b).

## 9. Result JSON is versioned

`gpap bench` writes `"schema": 4`. Readers take columns with `.get()`, so old and new rows can
sit in one file; the version tells a reader which columns a row could possibly have. A field
that changes meaning is a version bump, never a silent rename. Schema 4 dropped the `uniformity`
column: the readout moved out of the library into `eval/uniformity/`.

## 10. Running the suite: `gpap bench`

`gpap bench 'path/*.cnf'` samples every instance the glob matches and writes one JSON row per
instance to `--output` (the schema is §9). Circuits are unrolled the way `gpap sample` does it
(`--cycles`, `--target`, `--pin-outputs`; [SAMPLING.md](SAMPLING.md)).

- `--cmsgen BIN` adds a CMSGen arm on the very CNF GPAP sampled, with the same request and
  budget. Build the binary with `scripts/build_cmsgen.sh`, whose patch lets it be timed without
  writing samples (§4b).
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
