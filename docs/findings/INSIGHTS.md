# INSIGHTS — settled results index

> **Reader:** contributors and researchers — every settled result in a line or two, with the file that holds its evidence.

One entry per settled result, newest first within a section, each pointing to its evidence. A
direction that was measured and lost is listed so it is not re-tried without new evidence; its
code may be deleted, the entry stays. A new measurement adds an entry here. Each findings file's
status block says when and on which card it was measured; read it before quoting a number.

**↻ re-evaluate:** measured on an engine many times slower than today's (the pure-PyTorch engine
of June, or the kernels before the 2026-08 gains: binary clauses as edges, the shuffle schedule,
CLEAN mode), where speed decided the outcome. The current engine is reason enough to measure it
again before relying on it, or before calling the direction closed.

**Current evidence** — the rule is live and the numbers are the engine's:

| topic | file |
|---|---|
| what `gpap gate` catches: thirteen planted mistakes, and which call or setting saw each (2026-12-29) | [GATE_FINDINGS.md](GATE_FINDINGS.md) |
| the packed word's layout: a split passed at launch, and an int64 word (2026-12-14, 2026-12-18) | [PACKED_WORD_FINDINGS.md](PACKED_WORD_FINDINGS.md) |
| vivification on the GPU: where its time goes, which rule and formula to choose, its speed against one core and CaDiCaL, on OpenCL (2026-12-08); short clauses in rounds (2026-12-23), dropping the unused ones and what a change of the clauses costs (2026-12-24) | [VIVIFY_FINDINGS.md](VIVIFY_FINDINGS.md) |
| the width-1 failed-literal fixpoint in the core: folds, the chase, marks and kept states (2026-11-27) | [FIXPOINT_FINDINGS.md](FIXPOINT_FINDINGS.md) |
| the WAVE kernel's relaxed atomics, and the dispatch threshold re-measured (2026-11-26) | [KERNEL_AB_FINDINGS.md](KERNEL_AB_FINDINGS.md) |
| what the default batch takes of a GPU (2026-11-25) | [MEMORY_FINDINGS.md](MEMORY_FINDINGS.md) |
| the job queue: many sets on few rows (2026-11-20), and its launch sizes (2026-12-02) | [PROBE_QUEUE_FINDINGS.md](PROBE_QUEUE_FINDINGS.md) |
| the OpenCL backend and the GPU socket (2026-11-13) | [OPENCL_FINDINGS.md](OPENCL_FINDINGS.md) |
| binary clauses as edges (2026-08-27) | [BINARY_OCC_FINDINGS.md](BINARY_OCC_FINDINGS.md) |
| the WAVE shuffle lane schedule (2026-08-27) | [WAVE_SHUFFLE_FINDINGS.md](WAVE_SHUFFLE_FINDINGS.md) |
| CLEAN mode: design and lemmas | [CLEAN_MODE_FINDINGS.md](CLEAN_MODE_FINDINGS.md) |
| the C++ core, AOT kernel build | [CPP_BACKEND_FINDINGS.md](CPP_BACKEND_FINDINGS.md) |
| what a bigger GPU buys | [CROSS_GPU_FINDINGS.md](CROSS_GPU_FINDINGS.md) |
| entailed-clause mining and redundancy | [MINING_FINDINGS.md](MINING_FINDINGS.md) |
| uniformity: Barbarik, TV, the B knob | [UNIFORMITY_FINDINGS.md](UNIFORMITY_FINDINGS.md) |
| rival-comparison fairness, protocol v1.0, and main's changes since (§17g 2026-11-25, §17h 2026-12-07, §17i 2026-12-09) | [RIVAL_FAIRNESS_FINDINGS.md](RIVAL_FAIRNESS_FINDINGS.md) |
| what `--out` cost, and what the console says | [CLI_DELIVERY_FINDINGS.md](CLI_DELIVERY_FINDINGS.md) |
| reproducing the campaign, and the Docker images | [ARTIFACT_FINDINGS.md](ARTIFACT_FINDINGS.md) |

**Historical record** — kept so a settled question is not re-opened. **Quote no rate from these.**

| topic | file | why it is here |
|---|---|---|
| the 2026-08 L4 campaign | [L4_EVAL_FINDINGS.md](L4_EVAL_FINDINGS.md) | superseded by protocol v1.0; its screens survive in `paper_tables.py` |
| the sampler's development log | [GPU_SAMPLING_FINDINGS.md](GPU_SAMPLING_FINDINGS.md) | the only record of seven retired configurations, judged on the June engine ↻ |
| GPU inprocessing for CDCL, retired | [ELS_INPROCESSING_FINDINGS.md](ELS_INPROCESSING_FINDINGS.md) | the only record of a deleted subsystem, measured on the pure-PyTorch engine ↻ |
| porting to AMD / Intel / Apple | [PORTABILITY.md](PORTABILITY.md) | an analysis; only the interface of its §6 is implemented (2026-11-13) |

## Engine & memory model

- **After review, the int64 word runs at 0.72–0.86 of the int32 word's implications a second
  (2026-12-18).** Geometric means on SAT Competition formulas, circuits and formulas 0.5.0
  refused; single formulas down to 0.52. The kernels that copy rows of any width cost the
  sampler 2.6–4.4% on small formulas at 442,368 rows on either kernel, or on the WAVE kernel
  (0.3–1.5% on the scalar kernel at 32,768 rows), kept. Checks that read assignments back swing
  with the host's free memory, not the engine (issue 130).
  [PACKED_WORD](PACKED_WORD_FINDINGS.md) §7
- **The packed word's split is a kernel argument, and an int64 word takes what no split holds
  (2026-12-14).** Passing the split at launch costs nothing against compiling it in, so one
  binary serves every split and the sum field is as wide as the variable count needs. An int64
  word loses about a fifth of the rate, and rows where memory sets the batch, so only a formula
  with a clause too long for the int32 count field takes it; only a plug without the int64
  kernels refuses one. Compiling the split into the OpenCL program recovered nothing
  (2026-12-16): some OpenCL processes of the branch run width-1 probes of the fastest formulas
  10–16% slow either way, for a reason not yet known (issue 125).
  [PACKED_WORD](PACKED_WORD_FINDINGS.md)
- **A queued call with no time budget launches full blocks (2026-12-01).** A launch waits once
  for its slowest set, so without a budget or a kernel watchdog every launch takes the cap
  (`kQueueMaxJobs`) and the clock decides nothing: 1.06–1.41× main on an A100 by group, up to
  17× on `spg_200_316`. Sizing launches from counted work (ticks) to meet a time budget was
  measured and lost: a launch's length does not follow from the work it holds. Budgeted calls
  keep the 50 ms rule until a stop inside the kernel (2026-12-06: below).
  [PROBE_QUEUE_FINDINGS.md](PROBE_QUEUE_FINDINGS.md) §13
- **A queued launch stops itself at its deadline (2026-12-06).** Rows read the device clock
  before each set and take none past the launch's deadline, so budgeted calls and watchdog GPUs
  take full launches too: budgeted sweeps 1.05× main on CUDA and 1.07× on OpenCL (A100),
  up to 2.2× and 2.6× on deep formulas; a watchdog's 0.25 s slices 1.05×; identical answers.
  A budget timed from each row's start fails (rows start in waves). The fastest formulas' short
  calls lost up to 6% until a launch with no deadline got a build without the check, main's
  machine code (2026-12-06). The fixpoint's kept states need slices of 1 s, not 0.25 s: 1.19×
  the clock's rule on a laptop's watchdog GPU against 1.02×.
  [PROBE_QUEUE_FINDINGS.md](PROBE_QUEUE_FINDINGS.md) §14
- **OpenCL holds the row state in pieces (2026-11-26, again on the full-block queue
  2026-12-02).** A device caps one buffer (NVIDIA: a quarter of the card), which set OpenCL's
  batch on big formulas; the packed words and the trail now span up to 16 buffers of whole
  rows, so memory sets it. Probing on the queue runs 1.52× main on 16 SAT Competition formulas
  past the limit without a time budget (0.99–2.22) and 1.53× under one, where spg_200_316 stays
  at 0.54–0.63 until a budgeted launch can stop inside the kernel (issue 94, since 2026-12-06:
  PROBE_QUEUE_FINDINGS.md §14; spg_200_316 itself not re-measured); chunked sweeps
  1.10×; probes and checks of 5 to 50 literals 1.37×; identical answers. A queued call copies
  the bitmap into every row it has, so more rows make a call of a few milliseconds slower (down
  to 0.74× on large bitmaps). The one-piece kernels, which run wherever nothing is split,
  compile to main's code. [OPENCL](OPENCL_FINDINGS.md) §17, §18
- **A WAVE row's atomics are relaxed (2026-11-26).** Triton's default fenced each one GPU-wide
  and flushed the L1; a row belongs to one program, so two barriers per propagate order its
  threads instead. The sampler runs 1.42–1.52× faster on an A100 and 1.17–1.24× on a T4 with
  WAVE forced, the queue 1.10× on the A100, and no cell below 0.97; the answers are identical to
  main's on every gate. [KERNEL_AB](KERNEL_AB_FINDINGS.md), "Relaxed atomics"
- **The dispatch threshold stays at M ≥ 2048 (2026-11-26).** On the relaxed engine WAVE wins
  below it at `b8` but loses on some cells at `b1` (down to 0.58×), and no clause count or simple
  formula feature separates them; issue 52 stays open for one that does. [KERNEL_AB](KERNEL_AB_FINDINGS.md), "The threshold on the
  relaxed engine"
- **More rows than the default batch buy no rate (2026-11-25).** 1.23 times the default batch,
  what fits in free memory less 1 GiB, ran at 0.92–1.10 of its rate on a T4 and an A100, and the
  rate plateaus by about 32 times the resident warps. The driver takes a few MiB beyond GPAP's
  count, and a card that fails loudly runs with a few hundred MB free. The default is being
  changed to a cap per card and all free memory less a reserve (issue 59). *Changed: see the
  next entry.*
  [MEMORY](MEMORY_FINDINGS.md) §2–§5
- **The batch cap is 64 rows per resident warp; the default budget is all free memory less a 1
  GiB reserve (2026-11-25).** Rate against batch has no knee on a T4, an A100 or a WSL2 laptop:
  64R is within 3–4% of the best on average, and each doubling past 32R buys 1–2%. A native card
  ran at full rate with 1–21 MiB free; under WSL2 the rate held with 60–80 MiB free and fell to
  0.81, with no error, at none. The reserve covers what GPAP cannot see; the sizing keeps all of
  it, and on CUDA every allocation keeps half of it. [MEMORY](MEMORY_FINDINGS.md) §8–§9
- **Probe sweeps and flags-only checks run on a queue (2026-11-20; host side 2026-11-24).** A
  row takes set after set and restores what it touched, so no row waits for a launch's deepest
  set: 2.5 / 2.2 / 1.8 times the chunked sweep at widths 1 / 2 / 3 on an L4 and 3.7 / 3.1 / 2.8
  on 36 SAT Competition 2024 formulas, never slower, with the same results, clauses and models;
  the shipped host side is 1.15 times as fast again. It runs WAVE on every formula, since its
  rows are counted in warps. [PROBE_QUEUE](PROBE_QUEUE_FINDINGS.md) §4, §6, §10, §11, §12
- **Assignment checks take the CLEAN kernel (2026-11-16).** The bitmap keeps the fixpoint, so
  only sat counts need the plain kernel: 1.41× on a clause-heavy formula, nothing where the
  assignment readout dominates. [CLEAN_MODE](CLEAN_MODE_FINDINGS.md)
- **A later call on one engine sizes the same batch as the first (2026-11-16).** Free VRAM
  had not counted the rows the engine already held, so on a 1.2M-clause formula the second
  probe sweep ran 428 rows instead of 2,362, at half the rate. [CPP_BACKEND](CPP_BACKEND_FINDINGS.md) §7
- **The GPU socket costs the CUDA path nothing (2026-11-16):** probing at 1.00 of the base's
  rate, sampling within noise, the same results. [OPENCL](OPENCL_FINDINGS.md) §14
- **OpenCL on a CPU probes at a quarter of a laptop GPU, with SCALAR (2026-11-15).** The
  automatic choice takes WAVE there, at half that; the guide says to pin SCALAR.
  [OPENCL](OPENCL_FINDINGS.md) §13
- **Past 100k clauses the OpenCL kernel is at 0.95 of CUDA's; the batch is the gap
  (2026-11-15).** One buffer's size limit caps the trail, so OpenCL gets 0.59 of CUDA's rows and
  0.83 to 0.86 of its rate. Kept as is. [OPENCL](OPENCL_FINDINGS.md) §12 *Lifted 2026-11-26:
  the row state is split, see above (§17).*
- **A probe chunk waits for its deepest row (2026-11-14).** Sorting tuples by depth gains up to
  5.5 on OpenCL and 2.4 on CUDA; a per-row probe queue measured 2 to 9 times CUDA in chunks.
  Built on both backends on 2026-11-19 (the entry above). [OPENCL](OPENCL_FINDINGS.md) §10
- **The engine names no GPU library; OpenCL is a second plug (2026-11-13).** Every device
  operation goes through `cpp/include/gpap/gpu_api.hpp`; libgpap opens libcuda at run time, so it
  builds and runs without the NVIDIA driver; the OpenCL backend mines byte-identical clauses.
  [OPENCL](OPENCL_FINDINGS.md) §1, §11
- **Three path roots, one owner each (2026-09-13).** `.gpap/` holds machinery and all scratch
  (`gpap/paths.py`), `.experiments/` a run's output and `$GPAP_RESULTS` the record
  (`eval/paths.py`); nothing else names them, and shell asks Python instead of re-deriving them
  (`tests/repo/test_suite_hygiene.py`).
- **A printed number means one thing (2026-09-12).** The CLI prints each phase as it happens,
  and a rate renders once (`gpap/verdict.py::fmt_pct`). [CLI_DELIVERY](CLI_DELIVERY_FINDINGS.md)
- **The sampling loop lives in the core (2026-09-01).** `cpp/src/sample.cpp` owns chunks, the
  bandit and the accounting; both faces marshal over it (`tests/sampling/test_face_parity.py`).
- **A zeroed options struct means every default (2026-08-31).** A field whose useful default is
  on is named for its opt-out; `mode` defaulting to scalar had cost raw-ABI callers up to 2.20×.
- **A soundness verdict needs evidence (2026-08-31).** `sound_check` is `off` unless rows were
  checked, and its wall is billed apart. [CLI_DELIVERY](CLI_DELIVERY_FINDINGS.md)
- **Key a cache on `gpap_build_id()`, never `gpap_version()` (2026-08-31).** The version stayed
  0.1.0 while the engine got 1.8× faster.
- **No two shipped kernel binaries alike (2026-08-31).** 6 of 33 cubins were duplicates; compare
  executable sections, not bytes (`tests/engine/test_kernel_table.py`).
- **WAVE's lane schedule is warp-shuffle based: 1.80× at the same K (2026-08-27).**
  [WAVE_SHUFFLE](WAVE_SHUFFLE_FINDINGS.md)
- **Binary clauses are implication edges (2026-08-27).** Only clauses of length 3 or more carry
  per-row state: 1.42× at the same K, and twice the K. [BINARY_OCC](BINARY_OCC_FINDINGS.md)
- **CLEAN mode (2026-08-21).** A probe launch restores what it touched instead of re-broadcasting
  every chunk: 4.4× per chunk on `b12-c50`. [CLEAN_MODE](CLEAN_MODE_FINDINGS.md)
- **A default belongs at the ABI, not in a wrapper (2026-08-19).** `GPAP_MODE_AUTO` resolves
  inside `gpap_engine_reset`.
- **The wave/scalar dispatch keys off M, not the batch (2026-08-18).** Wave when `M >= 2048`
  or the batch is under the resident warps. *Re-measured 2026-11-26: see above.*
  [KERNEL_AB](KERNEL_AB_FINDINGS.md)
- **Wave and scalar may differ on the counters of conflicted rows, never on models
  (2026-08-18).** Gate on models.
- **The engine is libgpap, one library for Python and C++ (2026-07-28):** a performance tie with
  the JIT path. [CPP_BACKEND](CPP_BACKEND_FINDINGS.md)
- **Portability (2026-07-29):** AMD is a small port, Apple a kernel rewrite.
  [PORTABILITY](PORTABILITY.md)
- **The assignment bitmap (2026-07-14):** one `atomic_or` per push is dedup and contradiction
  detection, +40–50%.
- **The SUM-packed clause word (2026-07-13):** one `atomic_add` is the whole clause update, and
  its return value detects unit and conflict race-free.
- **The engine is packed-kernel-only (2026-07-13).** The PyTorch path is deleted; the oracle is
  `tests/reference/bcp.py`. The WIDE 8|24 word covers N ≤ 8.4M (2026-12-14: the split is
  derived per formula, above).
- **The batch comes from the memory model, never a runtime probe (2026-07-01).** Allocator
  fragmentation, not tensor size, had set the old small K.
- **This WSL2 box spills to host RAM instead of failing (2026-05-31).** An oversized K collapses
  throughput silently; validate K changes under a kill-switch.
- **An entry point that applies literals must skip those already TRUE (2026-07-03),** or
  `occ[lit]` is decremented twice. Gated by a regression test.

## Sampler, mining and uniformity

- **Changing a live engine's clauses on the device (2026-12-24):** 4,000 clauses added earlier out
  and 4,000 in take an A100 2 to 30 ms on formulas of 32,000 to 19 million clauses, where
  rebuilding on the host took 3 ms to 6.4 s. What is left is mostly the rows, which the next call
  fills again, and, where clauses the engine was created with go, a pass over the host's lists.
  [VIVIFY](VIVIFY_FINDINGS.md), §12

- **Dropping learned clauses the walk stopped using (2026-12-24, intermediate):** on 24 recorded
  runs an A100 vivifies 2.6 times as fast, changes of the formula included, and finds 104% as many
  new clauses, when after each call its clauses go in as shortened and those unused for three
  calls leave; 0.7x and 1.0x on a formula of 1.2 million clauses. The runs are a mildly favourable
  part of the recordings the rule was tuned on. [VIVIFY](VIVIFY_FINDINGS.md), §11

- **Vivification of short clauses in rounds, on a growing formula (2026-12-23,
  intermediate):** on 98 recorded runs an A100 does the walk's exact work 5.2 times as fast as
  one EPYC 7742 core (3.8 at about 1,000 clauses a call, 7.2 at 3,800). Kissat's own
  vivification on that core takes about the A100's time and finds 77% and 52% of the new clauses
  in all (60% and 49% as means over runs).
  Keeping clauses as shortened instead of as shared makes the walk 1.4 times as fast.
  [VIVIFY](VIVIFY_FINDINGS.md), §10

- **Vivification, which rule and formula (2026-12-08):** at 8,000 clauses a call the prefix rule
  takes 1.7 microseconds a clause (51 times CaDiCaL's speed on one core) and leaves 76% of the
  literals, the walk 15.4 (5.7 times) and 57%, CaDiCaL 54%. The round's own clauses of at most 8
  literals in the formula take the walk to 51% for 7% more time; learned clauses over 8 literals
  there cost up to 4 times the time for under 2 points. [VIVIFY](VIVIFY_FINDINGS.md), §9

- **Vivification against CaDiCaL's own (2026-12-08):** CaDiCaL 3.0.1 on one core takes 12.6 times
  the A100 walk's time at 32,000 clauses a call, 6.9 at 8,000 and 4.6 later in a run, and 2.0
  with the 32,000 clauses in the walk's formula too. CaDiCaL deletes 31% of the clauses, gpap
  none; on the clauses CaDiCaL keeps the walk leaves fewer literals. [VIVIFY](VIVIFY_FINDINGS.md), §7, §8

- **Vivification on OpenCL (2026-12-08):** NVIDIA's OpenCL gives Triton's clauses on all 33
  formulas in 1.14 times its time at 32,000 clauses a call (1.07 at 2,000), and its builds that
  stop at a deadline pass. [VIVIFY](VIVIFY_FINDINGS.md), §6

- **Vivification on an A100 against one core (2026-12-07):** the walk gives the one-core tool's
  clauses on 33 formulas, 24.5 times as fast at 32,000 clauses a call (4.4 to 94; 7.8 at 2,000),
  and removes a median 24% of the literals; the prefix rule, 32 times as fast, removes a third
  of what the walk does in an eighth of its time. Long clauses are the cheapest per literal
  removed. The core runs our own tool, twice as slow as CaDiCaL's (§7). [VIVIFY](VIVIFY_FINDINGS.md), §5

- **Vivification: the prefix rule before the walk buys nothing (2026-12-07):** it removes the
  literals whose tests conflict at once, which cost the walk little; the walk's time is in the
  tests that keep their literal. Same literals removed, 5% slower than the walk alone.
  [VIVIFY](VIVIFY_FINDINGS.md), §4

- **The width-1 fixpoint chases its folds (2026-11-26):** probing a fold's neighbourhood first
  (ring 0, then back along binary implications) follows chains of failed literals in two or
  three passes instead of a round per link: `rook-42` 372 rounds to 2 passes, 23 times faster;
  folding between launches alone barely helps. Blocks are fixed counts, so the failed list is
  the formula's. [FIXPOINT](FIXPOINT_FINDINGS.md), §2 to §4

- **Where CaDiCaL's probing is slow, the fixpoint wins most on the slower GPU (2026-11-27):** on
  41 large formulas that take one CaDiCaL core 10 s or more, the fixpoint beats one core on
  every formula it finished, on a T4 and on an A100. Against the rounds it is ahead on both,
  but further on the T4 than on the A100, where it loses on 15. A fold and a launch each wait
  for the device, and a faster GPU shortens only the probes. [FIXPOINT](FIXPOINT_FINDINGS.md),
  §6

- **A probe that passes answers for every literal it implied, and a row can keep its state
  (2026-11-27):** a literal that is true in a state which did not conflict cannot fail, so the
  fixpoint marks it and does not probe it again at that root; and a row sets the next literal
  on the state it already has, where what probes share is propagated once. Neither changes a
  verdict. Marks help a little almost everywhere; kept states help several times over on
  formulas whose probes repeat each other and cost elsewhere, so each call measures them on a
  test launch. [FIXPOINT](FIXPOINT_FINDINGS.md), §7

- **On OpenCL the fixpoint marks and keeps states too (2026-12-05):** with the probe kernel
  ported, OpenCL gives CUDA's failed lists and gains 1.4 times from them on a laptop GPU and
  1.2 on an A100 (geometric means; 3 to 6 on `bvsub`), which brings it to 1.15 times CUDA's
  time on the laptop and 1.02 on the A100. Its marks are atomics, which cost nothing measurable
  and keep the Oclgrind race check clean. [FIXPOINT](FIXPOINT_FINDINGS.md), §10

- **On OpenCL the fixpoint folds on the queue too (2026-12-04):** with the `rebase` kernel
  ported, it runs 3.1 times as fast as in chunks on a laptop GPU, with CUDA's failed lists, and
  at about CUDA's speed without marks or kept states, which need the probe kernel (ported the
  next day, §10). [FIXPOINT](FIXPOINT_FINDINGS.md), §9

- **On a GPU with a kernel watchdog the fixpoint's kept states lose most of their gain
  (2026-12-04):** since main's block rule, such a device runs a block in short launches, and a
  launch keeps states only where a row takes enough of its probes. Same results; on an A100,
  which has no watchdog, nothing changed. [FIXPOINT](FIXPOINT_FINDINGS.md), §8

- **Measured and lost for the fixpoint (2026-11-27):** a static deepest-first probe order;
  following, in the chase's walk back, the long clauses that are binary at the current root;
  merging ring 0 with the walk after ring 0 keeps missing; deciding whether to keep states by
  the share of failed probes, by the share of clashes, or by timing two launches.
  [FIXPOINT](FIXPOINT_FINDINGS.md), §7

- **Mining keeps one probe engine (2026-11-26):** a width's clauses added to it in place mine
  what a rebuilt engine mined (clause sets and implications, 29 CNFs, three cards) in the same
  total time. [MINING](MINING_FINDINGS.md), "One probe engine, clauses added in place"
- **Mining keeps units, binaries and ties (2026-11-17).** Rebuilt samplers had been sized beside
  the old one, and the one-order trial read noise as a loss: 9 of 60 instances flip to keep, the
  rest are unchanged. [MINING](MINING_FINDINGS.md), "Keep-or-revert, measured fairly"
- **Barbarik: the shipped portfolio Accepts 65/65 with zero Rejects (2026-10-13),** as do pinned
  `b8` and CMSGen; `soft` is Rejected on 64/65 and opt-in.
  [UNIFORMITY_FINDINGS.md](UNIFORMITY_FINDINGS.md) §4b
- **Uniformity claims live in `eval/uniformity/`, never in the library (2026-09-01):** exact
  where the solution set is enumerable, Barbarik for certificates.
- **`B >= |support|` is exactly uniform (2026-07-30):** rejection sampling, yield = `p_accept`.
  [UNIFORMITY_FINDINGS.md](UNIFORMITY_FINDINGS.md) §3
- **The bandit is the default's TV cost (2026-07-30, 2026-08-28):** it picks B=1 for throughput;
  `--portfolio b8` holds the floor for ~10%. A TV claim must name a config. §4c
- **Uniformity vs CMSGen splits by regime (2026-07-30):** circuits favour GPAP, random k-CNF over
  all variables favours CMSGen; never quote an aggregate. §2
- **Skew is instance-dependent, and CMSGen shows it on the same CNF (2026-07-11):** a property of
  propagation-completion sampling, not a bug.
- **A K-parallel sampler needs forced randomness (2026-07-04):** risk-argmin polarity made all K
  rows one path; ε-greedy, ε = 1/8.
- **Bandit mechanics (2026-07-01/06):** cold-start every config once, report the best config's
  steady-state rate, decay ε-greedy.
- **A losing lever stays a bandit option:** `soft` lookahead is 0% success on `sk_` instances and
  10% → 88% on tight circuits.
- **Mining (2026-08-19/21):** entailed clauses are kept only if they pay (models per chunk =
  K × success; since 2026-11-17 only finds of width ≥ 3 can be reverted); `subsumed` is the
  default redundancy, and backbone units are the top lever.
  [MINING](MINING_FINDINGS.md)
- **Simplification (2026-06/07):** ↻ unit propagation is model-preserving and the big lever
  (about 4.5× over plain); ELS adds 1.48×, sound when reconstruction is class-consistent. On a
  faster engine preprocessing is a larger share of the wall, so re-measure what ELS buys.

## Circuit encoding and benchmarks

- **The ABC encoder (2026-07-10)** ↻ shrinks unrolled CNFs about 5×, but helps CMSGen almost
  as much; `fast` optimizes before the unroll. Mining helps more on ABC CNFs than on Tseitin ones
  (2026-08-19).
- **Rare targets (2026-07-11):** ↻ at random pins plain simulate-and-filter beat every CNF
  sampler, so comparisons use `--target rare`. `--sim-check` is the encoder-independent
  soundness gate.
- **Degenerate cells leave the geomean:** a vacuous pin (`p_accept` 1, decided by the row,
  RIVAL_FAIRNESS_FINDINGS.md §17d) or a zero-search cell (a free hypercube after propagation)
  measures the instance, not the sampler.
- **New circuit families (2026-07-12):** of 231 HWMCC'17 AIGs only 7 fire at T=25; EPFL splits
  into GPAP-only wins, hard-for-both arithmetic and rejection-easy cells.

## The comparison and the paper's campaign

- **The paper reports the 2026-10-12 re-run.** With Recurrent's host copy deducted, its Table 2
  ratio fell 21.5→18.7×, and GPAP loses four small circuits on its own table.
  [RIVAL_FAIRNESS_FINDINGS.md](RIVAL_FAIRNESS_FINDINGS.md) §17e
- **Protocol v1.0, frozen 2026-09-06:** publish only quantities each tool defines; a review fixes
  bugs and prose, never a metric, configuration, screen, budget or cell set. §17,
  [PROTOCOL.md](../papers/tacas-27/PROTOCOL.md)
- **Three tools on one constraint (2026-09-03):** Table 1 is read off Table 2's rows. §14
- **Every fairness audit had been flattering us (2026-08-24 → 09-06):** the rival's batch and
  steps, CMSGen's floored counts, the encoder argmax, the screen order, the probe cap. §2–§16e
- **Superseded, quote nothing:** `l4_protocol_20260903` and `l4_protocol_20260904` (the
  September tables), the August family sweeps, the first rival runs (2026-07-12/13), and every
  GPAP-vs-CMSGen ratio before 2026-08-26 (CMSGen was charged for writing its samples until
  2026-07-27 and its counts were floored until 2026-08-26).

## Measurement methodology (the traps that actually bit)

- **Python's collector moves per-instance times (2026-11-26):** two builds that allocate
  differently put its full passes on different instances, 0.5–3× swings that repeat within
  one script; compare totals, or A/B with it disabled. [MINING](MINING_FINDINGS.md), "One
  probe engine, clauses added in place"
- **The batch is not part of the seed:** pin the batch and one config before comparing counts
  across runs; same-seed repeats measure timing noise only.
- **A 30 s run cannot rank two builds (2026-08-18):** ↻ the bandit is a coin flip there;
  pin `--portfolio` or compare `implications_per_s`.
- **The SM clock moves within a run (2026-07-29):** cross-run rates cannot resolve a few
  percent; use interleaved A/Bs in one session ([BENCHMARKING.md §1b](../BENCHMARKING.md)).
- **Power state (2026-07-07):** the laptop 4080 can sit at a 40 W cap; check
  `nvidia-smi -q -d POWER` first.
- **Emission is not free (2026-07-27):** writing its samples cost CMSGen 5.3×; no tool is timed
  while delivering.
- **The distinct count stays off the timing path:** `unique_sps_est = raw × distinct_frac`.
- **Benchmark GPU work against the solver's own C operation,** never a pysat re-implementation,
  which inflated a speedup 50–100×.
- **`--n-time` is a delivery target:** quote the delivered count.
- **A missing instance is a bug, not a gap (2026-09-03):** a refusal is a row with its reason.
- **A bigger GPU is worth ~1.8×, tracking SM count; 4× the batch buys +2.8% (2026-08-03).** ↻
  [CROSS_GPU](CROSS_GPU_FINDINGS.md)

## The artifact

- **A reproduction is asked for verdicts, not rates (2026-09-09):** rates describe the card.
  [ARTIFACT_FINDINGS.md](ARTIFACT_FINDINGS.md) §6
- **Another card can only flatter us, and both directions are counted (2026-09-09):**
  `GPAP_VRAM_BUDGET_MIB`, and the walked-down grants. §1, §2
- **The rows do not time a per-cell constant (2026-09-09):** the cost model is constant + per
  gate + fraction. §3
- **A gate that cannot fail is not a gate (2026-09-10):** make silence fail. §8
- **A leak gate knows only the shapes it was given (2026-09-13):** generators print
  `display_path`, and `check_leaks.sh` holds every shape that shipped. §9
- **The image compiles the engine for the GPU it finds (2026-10-19):** one linked without a GPU
  would load CI's stub `libcuda`. §10
- **PID 1 drops the signals it has no handler for, and `grep -q` under `pipefail` can fail its
  own pipeline (2026-10-19).** §11

## Measured and lost — do not retry without new evidence

A ↻ entry lost on a much slower engine; today's engine is the new evidence to measure it again.

- Pure-PyTorch BCP: latency-bound by a launch and a sync per round; the fused kernel replaced it
  (2026-07-02).
- The XOR-packed clause word: the SUM word's single `atomic_add` beat its `atomic_cas` loop
  everywhere (2026-07-13).
- A 1-byte (MONO) clause state: 0.93× of WIDE (2026-07-08). ↻ Duplicate-literal padding:
  unsound.
- In-kernel retry on conflict: success ×3, wall ×3 (2026-07-03). ↻
- W = 64 as instruction-level parallelism: 0.918× (2026-08-27).
- Clause renumbering for occ locality: topological emission is already near-optimal
  (2026-07-13). ↻
- Shared-memory staging of the row state (2026-07-13). ↻
- A runtime memory probe to size K (2026-07-01).
- Freeing the old probe engine before building the next: the CUDA context is released and
  created again, mining 1.5-1.8× slower (2026-11-18, MINING_FINDINGS.md).
- Full-propagation lookahead: more success, less throughput (~3× propagations, half the K). ↻
- The `orac` config: 0 of 64 wins (2026-07-06). ↻
- UCB-style bandit bonuses: 0.52× on small budgets (2026-07). ↻
- `soft` in a default portfolio: Barbarik-Rejected (2026-07-30).
- Pinning GPAP to `b8` for the comparison: measured, not adopted
  (RIVAL_FAIRNESS_FINDINGS.md §12).
- Sizing queued launches from counted work (ticks) to meet a time budget: a launch's length does
  not follow from the work it holds (2026-12-01, PROBE_QUEUE_FINDINGS.md §13).

## Retired application directions

- **Preprocessing and inprocessing for solving (2026-06-29):** ↻ a CPU incremental prober was
  7–15× faster than GPU discovery, and the reduction helped CaDiCaL but not kissat. That was the
  pure-PyTorch engine, before the fused kernels and CLEAN-mode probing: the first retired
  direction to re-measure. Vivification alone was, 2026-12-08: [VIVIFY](VIVIFY_FINDINGS.md) §7 to
  §9. [ELS_INPROCESSING](ELS_INPROCESSING_FINDINGS.md)
- **Where GPAP wins (2026-06/07):** ↻ sampling, cube-and-conquer cubing, and one-shot UNSAT
  proving on high-k random near-threshold instances. The novelty is many independent assumption
  sets propagated incrementally in one fused kernel. Only sampling has been measured on the
  current engine.
