# The job queue — many sets on few rows

> **Reader:** contributors and researchers — why probe sweeps and flags-only checks run on a queue, and what was measured. A dated research log, not a user guide.
>
> **Status:** settled — probe sweeps and flags-only checks run on the queue, on both backends
> (issue 58).
> **Measured:** 2026-11-19 and 2026-11-20 on Colab L4s (24 GB), main 54aa441 with the queue
> (§3 to §6); 2026-11-20 on a laptop's RTX 4080 (12 GB), a sample of the SAT Competition 2024
> main track and the application gates (§10, §11); 2026-11-24 on the same laptop, the shipped
> host side against the first one (§12); 2026-11-30 to 2026-12-02 on Athena A100s (40 GB) and a
> Colab T4, the block rule of issue 89 (§13); 2026-12-04 to 2026-12-06 on Athena and Colab
> A100s (40 GB) and the laptop's RTX 4080, the stop inside the kernel of issue 94 (§14). §4 to §11 ran the first host side, which §12 shows
> the shipped one matches in every result and outruns. The OpenCL prototype of 2026-11-14 is in
> [OPENCL_FINDINGS.md](OPENCL_FINDINGS.md) §10.
> **Rule lives in:** `cpp/kernels/bcp.py` (`_bcp_queue_kernel`), `cpp/kernels/bcp.cl`,
> `cpp/src/gpap_internal.hpp` and `cpp/src/engine.cpp` (`QueuedCall`), `cpp/src/queue_blocks.cpp`
> (the block rule), `cpp/src/probe.cpp` (`sweep_on_queue`), `cpp/src/check.cpp`
> (`check_on_queue`), and each plug's `kernel_timeout` (`cpp/src/gpu_cuda.cpp`,
> `cpp/src/gpu_opencl.cpp`), the watchdog the rule reads; the stop: `_claim` in `bcp.py`,
> `gpap_claim` in `bcp.cl`, `QueuedCall::run_jobs`, and the clock check
> (`check_clock_hz` and `device_clock_hz`, `cpp/src/runtime.cpp`).
> **Gated by:** `tests/engine/test_queue.py`, `tests/engine/test_queue_blocks.py`,
> `tests/engine/test_kernel_table.py` (the two builds).
> **Record only:** §8, what was looked at and left; §13's first part, the ticks.

The design is in [ENGINE.md](../ENGINE.md) §6b. Data, drivers and logs:
`$GPAP_RESULTS/probe_queue_20261118/`.

## 1. What a chunked sweep pays for

A chunked sweep gives each assumption set its own row, and a launch ends with its slowest row.

- **Depth is very uneven.** At width 1 the median probe implies 2 to 14 literals and the
  deepest 155 to 50,854, on the eight formulas of §3 ([OPENCL_FINDINGS.md](OPENCL_FINDINGS.md)
  §10 has the distribution). A chunk waits for its deepest row.
- **Every chunk starts with a reset.** After a CLEAN launch the reset skips the packed words but
  still copies the bitmap to every row: 3.05 to 3.24 ms per chunk on the formulas past 300k
  clauses, against launches of 0.73 ms (`hyp`, width 1) to 13.9 ms (`s35932` at 30 cycles,
  width 3).

## 2. Why a row can be reused without a reset

A queued row runs set after set. After each one it restores the packed words it touched, as
CLEAN mode does ([CLEAN_MODE_FINDINGS.md](CLEAN_MODE_FINDINGS.md), lemmas L1 to L4), and the
bitmap words of the literals on its trail. The bitmap restore is complete:

- The baseline is a BCP fixpoint. A literal that is false there was taken out of every count and
  sum by the flush, so no long clause can force it; and a binary edge onto it made its other end
  false in the baseline too, so that end is never assigned. Hence no set can force a literal
  that is false in the baseline.
- So a bit that a set turns on belongs to a literal the row assigned, which is on its trail, or
  to a literal whose negation the row assigned: the WAVE lane that finds a contradiction sets
  its bit before it looks. A literal and its negation share a bitmap word, so the words of the
  trail's literals cover every bit.
- A seed that is already false conflicts the set before it sets anything.

## 3. Before the engine work: a throwaway kernel (2026-11-19)

A Triton JIT kernel built from the engine's own `_propagate`, `_wave_propagate` and
`_clean_packed`, against the engine as it was. Eight formulas from 1.5k to 1.75M clauses, widths
1 to 3, 262,144 random tuples each, best of 2.

- **Exact.** The flags equalled the engine's, the implied counts too on the tuples that do not
  conflict, and every row equalled the baseline afterwards.
- **Rate, queue over chunks:** 2.93 / 2.21 / 1.91 at widths 1 / 2 / 3 (geometric means), from
  1.10 to 15.63.
- **Rows.** However many rows are asked for, 1,392 get work on the L4 (58 SMs times 24 one-warp
  programs); the driver's resident-warp number there is 2,784. 1,024 rows are within a few
  percent of the plateau.
- **Launch size.** Launches of rows × 32 tuples cost 5% to 25% against one launch over all the
  tuples on the formulas past 300k clauses: a launch has a fixed cost.

## 4. The engine: queue against chunks (2026-11-20)

`GPAP_QUEUE=1` against `GPAP_QUEUE=0` on the same work, one engine alive at a time, arm order
alternated, best repetition kept (3 on CUDA, 2 on OpenCL and on the Hardware set). Per formula:
262,144 random tuples of 1, 2 and 3 literals (`gpap_probe_tuples`); 65,536 random cubes of 8, 16
and 32 literals (`gpap_check_sets`, flags only); and width 1 over every free literal to its
fixpoint, with the units folded in, which is what mining runs first. In every cell both arms
reported the same conflicts, implied counts and units.

**CUDA, seventeen formulas** of the repository's families, 961 to 1.75M clauses (twelve past
100k):

| queue over chunks | width 1 | width 2 | width 3 | cubes of 8 | 16 | 32 | width 1 to its fixpoint |
|---|---|---|---|---|---|---|---|
| geometric mean, 17 formulas | 2.53 | 2.16 | 1.80 | 1.61 | 1.39 | 1.34 | 2.37 |
| geometric mean, past 100k clauses | 2.57 | 2.06 | 1.73 | 1.61 | 1.39 | 1.33 | 2.94 |
| smallest | 1.20 | 1.15 | 1.05 | 1.08 | 1.08 | 1.08 | 1.00 |

The largest gains are on the two formulas at 1.7M clauses: `b14` at 40 cycles 7.0 / 5.4 / 4.2
by width and 8.9 to the fixpoint (4.07 s to 0.46 s), `s35932` at 30 cycles 4.1 / 2.6 / 2.0 and
4.8. The fixpoint's 1.00 is a formula whose rounds have no more literals than rows, so both arms
run them as chunks (§7).

**OpenCL, eight of them** (the NVIDIA driver's OpenCL on the same L4):

| queue over chunks | width 1 | width 2 | width 3 | cubes of 8 | 16 | 32 | width 1 to its fixpoint |
|---|---|---|---|---|---|---|---|
| geometric mean, 8 formulas | 2.79 | 2.46 | 2.07 | 1.68 | 1.55 | 1.46 | 3.11 |
| geometric mean, past 100k clauses (5) | 3.70 | 2.87 | 2.37 | 1.64 | 1.46 | 1.32 | 4.07 |

The one formula under 2,048 clauses, `registerlesSwap`, lost here (0.79 to 0.89), on the SCALAR
kernel; §6 is why.

**CUDA, the SatDiv Hardware BMC set.** Of its eighteen formulas (three circuits), the engine
refuses the six `cpipe` ones: a 301-literal clause and 850k literals fit neither packed word.
The other twelve, 8k to 798k clauses:

| queue over chunks | width 1 | width 2 | width 3 | cubes of 8 | 32 | width 1 to its fixpoint |
|---|---|---|---|---|---|---|
| geometric mean, 12 formulas | 3.76 | 3.31 | 2.62 | 2.25 | 1.36 | 3.15 |
| smallest | 3.19 | 2.50 | 2.15 | 1.70 | 1.17 | 1.19 |

The formulas of one circuit are close to one another, so this is two circuits more than twelve
samples.

## 5. Rows and launches

- **Rows:** as many as the device runs at once (the driver's resident-warp number on CUDA),
  within the memory budget. A row past what the device runs takes no set (§3).
- **Blocks:** the first launch takes a chunk's sets, the second eight times that, and later ones
  grow eightfold while launches take under 50 ms and fit the deadline, which hides the fixed cost
  of §3 (§12). The first host side sized each launch from the last one's rate instead; §12 is why
  that went.
  Since 2026-12-01 this holds only for a call with a time budget or on a device with a kernel
  watchdog; any other call gives every launch the cap (§13). Since 2026-12-06 it holds only
  where launches cannot stop themselves: on a device with a clock they take the cap too (§14).

## 6. The kernel on the queue (2026-11-20)

Above 2,048 clauses a chunk runs WAVE, and the queue first took the chunk's kernel, so SCALAR
below that. On the eleven formulas under 2,048 clauses of the repository's families (961 to
1,891 clauses), each kernel pinned, both backends, best of 3:

| geometric mean, 11 formulas | width 1 | width 2 | width 3 | cubes of 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| CUDA: WAVE over SCALAR, on the queue | 1.21 | 1.27 | 1.27 | 1.26 | 1.13 | 1.03 |
| CUDA: the queue on SCALAR over chunks | 1.17 | 1.10 | 1.05 | 1.04 | 1.08 | 1.12 |
| OpenCL: WAVE over SCALAR, on the queue | 1.86 | 1.94 | 1.90 | 1.78 | 1.46 | 1.14 |
| OpenCL: the queue on SCALAR over chunks | 0.80 | 0.84 | 0.88 | 0.91 | 0.95 | 1.09 |

On WAVE the queue beat chunks in every cell, by at least 1.08 on CUDA and 1.01 on OpenCL; on
SCALAR it fell to 0.93 and 0.56. The reason is the unit the rows are counted in: the queue takes
as many rows as the device runs warps at once, and a WAVE row is one warp on both backends,
while a SCALAR row is one working lane of a warp on CUDA and a single work item on OpenCL, where
4,096 rows fill 128 warps. A chunk does not have the problem: it runs the memory batch.

So the queue runs WAVE on every formula unless a kernel is pinned; the dispatch rule still
chooses for chunks. As shipped, the queue beat chunks on these eleven formulas by 1.20 to 1.44
on CUDA and 1.27 to 1.68 on OpenCL (geometric means by column), smallest cell 1.10 and 1.02.

## 7. The rules the measurements set

- **Rows and blocks:** §5.
- **Kernel:** WAVE, unless pinned (§6).
- **Small sweeps:** a sweep with no more sets than rows runs as a chunk. Every row would take
  one set, which is a chunk with more bookkeeping: a sweep of 430 tuples a round on a
  1.5k-clause formula took 1.6 ms queued against 1.2 ms in a chunk on 2026-11-19.

## 8. Looked at and left (record only)

- **Deepest first**, ordering the tuples by their literals' width-1 depths (§3): -10% to +13%.
  Not built.
- **The implied count per set** is returned by flags-only checks; the probe sweep does not use
  it yet (issue 45 would).
- **The resident count** on an L4 is twice the programs that run (§3). The extra rows cost
  memory and nothing else.
- **Memory below the resident count.** On the largest formulas the memory budget gives the
  queue fewer rows than the card could run (§10); the trail is the first thing to shrink there
  (issue 50).
- **Checks that read row state** (assignments, sat counts) stay in chunks: a queued row is back
  at the baseline when its set ends.
- **Follow-ups, each its own issue:** OpenCL's one-buffer limit (68), the sampler on a queue
  (69), probe tuples built on the device (70).

## 9. The checks

- The tests were written first: against the engine without the queue, 19 of 20 failed.
- Thirteen planted bugs, one line each, in the Triton kernel, the engine and the OpenCL kernels
  (a restore dropped, flags zeroed, the implied count off, the queue on a chunk's kernel, a pin
  that does not reach the queue, a clean claim kept past a plain launch, the queued work not
  counted): all thirteen fail the tests.
- The 27 kernels that existed before have the same machine code after (executable sections
  compared).
- The default suite passes on CUDA and OpenCL on the L4; on PoCL 7.2's CPU driver the CI
  selection passes, and on Oclgrind 21.10 every engine and mining test that needs no CUDA
  passes with no data race or out-of-bounds report.
- A test of a restore needs a formula larger than a few bitmap words: a job that assigns as many
  literals as its row has words rewrites the whole row, which heals a planted bug. The tests that
  run a sweep after a trajectory or a CLEAN launch use 640 variables for that reason.

## 10. A sample of the SAT Competition 2024 main track (2026-11-20, a laptop's RTX 4080)

A WSL2 laptop's RTX 4080 (12 GB; 58 SMs and the L4's resident-warp number, 2,784). Thirty-six of
the 363 main-track formulas the engine accepts, six from each clause-count band, picked with a
fixed seed. The work of §4, best of 2 with the arm order alternated; the four past 13M clauses
took 16,384 tuples and 4,096 cubes a width. Width 1 to its fixpoint ran on formulas with at most
2M free literals, for at most 20 rounds. In every cell both arms reported the same results.

| queue over chunks, geometric mean | formulas | width 1 | width 2 | width 3 | cubes of 8 | 16 | 32 | width 1 to its fixpoint |
|---|---|---|---|---|---|---|---|---|
| under 100k clauses | 6 | 8.54 | 6.49 | 5.20 | 3.97 | 3.56 | 3.62 | 5.93 (1) |
| 100k to 300k | 6 | 5.50 | 4.62 | 4.17 | 4.44 | 3.96 | 3.53 | 7.00 (5) |
| 300k to 1M | 6 | 1.90 | 1.80 | 1.71 | 1.63 | 1.53 | 1.39 | 2.17 (5) |
| 1M to 3M | 6 | 2.15 | 2.01 | 1.89 | 1.49 | 1.44 | 1.45 | 2.31 (4) |
| 3M to 10M | 6 | 2.70 | 2.00 | 1.71 | 1.25 | 1.17 | 1.13 | 4.78 (2) |
| past 10M | 6 | 5.19 | 4.41 | 3.93 | 2.25 | 1.94 | 1.72 | 2.89 (3) |
| all | 36 | 3.73 | 3.14 | 2.79 | 2.22 | 2.04 | 1.92 | 3.50 (20) |
| smallest cell | | 1.10 | 1.04 | 1.03 | 1.06 | 1.01 | 1.01 | 1.01 |

The fixpoint column counts the formulas whose rounds ran on the queue (§7).

- **The least gain is where the sets are alike:** probes that imply almost nothing (`EDP3`,
  `Nb44T6`, the `circuit_*` family), where no row waits for a deepest one, and probes that are
  heavy beside a launch's fixed cost (`oisc`, `sokoban`, `REGRandom`).
- **Memory sets the rows on the biggest.** From 1.1M clauses on, this card's memory gives the
  queue fewer than 2,784 rows, and from 1.6M fewer than the 1,392 programs it runs, down to 79.
  The queue still wins there, most on shallow probes: `g2-T93` 21.8 at width 1 with 197 rows,
  `T105` 12.6 with 222. With so few rows a chunked sweep is thousands of chunks, each with its
  reset and readback and each waiting for its deepest set.
- **OpenCL agrees.** 27 of the formulas, up to 4.4M clauses, through PoCL's CUDA driver (WSL2
  offers no NVIDIA OpenCL): 2.96 / 2.72 / 2.56 at widths 1 / 2 / 3, cubes 1.78 / 1.73 / 1.68,
  the fixpoint 2.98 (16 formulas); smallest cell 1.01, the same results in every cell.

Data: `$GPAP_RESULTS/probe_queue_20261118/local/`; the census of the track is in `census/`
beside it.

## 11. The applications on the queue (2026-11-20, the laptop's RTX 4080)

The command line with `GPAP_QUEUE=1` against `GPAP_QUEUE=0`, everything else the same.

- **`gpap mine` with no deadline** (widths 1 to 3, 200k tuples a width): byte-identical clause
  files on all 41 formulas (the 29 of `benchmarks/sampling` and the 12 of §10 under 300k
  clauses).
- **`gpap mine` at its defaults** (10 s) on the 15 of §10 from 300k to 4.4M clauses: the same
  clauses on all 15. Where the deadline binds (`REGRandom`), the queue probes 160k width-2
  tuples in it against 90k.
- **`gpap sample`, the no-change gate** of [BENCHMARKING.md](../BENCHMARKING.md) §3 (`b8`,
  `--k-cap 20000`, seed 5, mining on) on the 29 formulas of `benchmarks/sampling`: every run that
  ends on its model count delivers the same models in the same order (25 formulas, and a 26th
  has no model on either arm). Runs that stop on the time limit test nothing: two chunked runs
  of one formula under a 60 s limit disagree with each other too.

Data: `$GPAP_RESULTS/probe_queue_20261118/local/gates/`.

## 12. The host side, simplified (2026-11-24, the laptop's RTX 4080)

The kernels are those of §6; the host side around them changed ([ENGINE.md](../ENGINE.md) §6b
has the result). The bitmap has no clean claim of its own: a queued call copies it at its start,
so `packed_clean_rows` is the one claim. Blocks follow §5, with no rate (since 2026-12-01 only
where a budget or a watchdog bounds a call, §13). The launch buffers come
out of the memory budget, in bytes, before the rows are sized.

**The A/B.** The work of §10 on the same 36 formulas and pools of literals (the fixpoint two
rounds), on the queue only, against the first host side: one library per process (`GPAP_LIB`),
in the order first, new, new, first. Each design's time is the mean of its two runs; best-of-2
would favour the first slot, about 3% faster on the cells under 0.1 s.

| first design / new | width 1 | width 2 | width 3 | cubes of 8 | 16 | 32 | fixpoint (28) | all 244 cells |
|---|---|---|---|---|---|---|---|---|
| geometric mean, 36 formulas | 1.24 | 1.23 | 1.19 | 1.11 | 1.12 | 1.10 | 1.07 | 1.15 |

- **Identical results** in all four runs of every cell, and 1.22 times the first design past
  300k clauses (160 cells).
- **The largest gains are where sets are deep and rows few.** The first design's rate pacing
  kept blocks near one set a row once a set took 50 ms, so every launch waited for its deepest
  set. Width 1 on `oisc` (25M clauses, 81 rows) went from 110 s in 194 launches to 17.8 s in 29;
  a launch of eight sets a row still takes 0.61 s there, about one chunk. The fixpoint on
  `REGRandom-K4-L3` went from 46 s to 6.5 s.
- **The second block matters.** A version that grew blocks only while launches took under 50 ms
  left those formulas at one set a row (the fixpoint on `REGRandom-K4-L2` 0.49 s to 1.58 s) and
  was 1.02 times the first design overall.
- **The smallest cells** (under 0.1 s) are within run-to-run noise, up to 1.3 times either way.
- **`gpap mine` with no deadline** (§11) gives byte-identical clause files on all 41 formulas,
  the same as the first design's.
- **Planted bugs**, each failing `tests/engine/test_queue.py`: no bitmap copy at the start of a
  call, packed words trusted without the claim, a trajectory that keeps the claim, a first block
  of 16 chunks, flags read back in reverse order. Reserving the launch buffers as rows rather
  than bytes gave a formula of 8 variables one row (its batch is `gpap_default_k_cap`, not a
  memory figure); a test holds it.

Data: `$GPAP_RESULTS/probe_queue_20261118/design_ab_20261124/` (`design_ab2.jsonl` the shipped
version, `design_ab.jsonl` the one of the second-block bullet, the drivers, `gates/`).

## 13. Launch sizes without a clock (issue 89; 2026-11-30 to 2026-12-02, A100s and a T4)

**The problem.** §5's blocks stop growing once a launch takes 50 ms. A launch waits for its
slowest set, so where the slowest set takes about that long, launches stop growing at the
second block and each waits on it. Issue 89 found it on `spg_200_316` with NVIDIA's OpenCL on
an A100; CUDA shows it too. With the stop raised to 1 s, `spg_200_316` at width 1 ran 2.6 times
main on CUDA and 5.7 times on OpenCL (no budget, the runs measured below).

**What was tried first (record only): sizes from counted work.** The kernels counted each set's
work in ticks (a literal on its trail, an occurrence entry it walks), and the host grew a block
until every row held eight times the deepest set's ticks. Without a budget it held: the issue 89
cases ran at 0.93 or more of main with the 1 s stop, on both backends. Against a time budget the
rule must predict how long a launch runs, and three revisions each failed a new way:
- A tick's time varies about twentyfold between formulas (0.5M to 10M ticks a second a row), so
  no count of work bounds a launch's length.
- A deep launch's time hardly grows with its size. On `REGRandom-K4-L3` (OpenCL) 237 sets, one a
  row, took 0.22 s and main's 1,896 about 0.26 s. Over the traced runs, growing a launch that its
  deepest set led cost 1.5 to 1.7 times the time for 4.5 to 5.8 times the sets (medians); time
  in proportion to the sets overpredicted it 1.8 to 2.6 times, and the critical path in ticks
  underpredicted it 1.4 to 2.3 times.
- Set costs jump along an enumeration (fiftyfold on `g2-T93.2.1` at width 3).

A floor at the size where an average row holds the deepest set's work ran `oisc` at 4 to 7 times
main, but one call 14.7 s on an 8 s budget. Without it the budgeted cells fell to 0.16 of main
(`REGRandom-K4-L3`, width 3, 2 s, OpenCL) and 0.39 (`REGRandom-K4-L2`, width 3, 1 s, CUDA).

**The rule (2026-12-01).** Without a budget or a watchdog nothing needs the clock or a count:
each launch waits once for its slowest set, so every launch takes the cap, 2^20 sets, the first
included, and a call's launches follow from its sets alone. With a budget, or on a device whose
long kernels a watchdog kills, §5's rule stays, until a stop inside the kernel lets those
launches be full too (2026-12-06: it does, where the device has a clock, §14). The device is asked once, when the engine opens it: the attribute is a
driver call that is not cached, about 7 µs on CUDA and 13 µs on NVIDIA's OpenCL (A100), which,
asked on every queued call, cost the circuits' short calls 1% on CUDA and up to 10% on OpenCL
(`comb_c432`, 16,384 checks of 5 literals: 725 µs against 658 µs). An OpenCL GPU that cannot be
asked (no NVIDIA extension) is taken to have a watchdog; a device that is not a GPU has none.

**Measured (2026-12-01 and 2026-12-02, an A100 with CUDA and with NVIDIA's OpenCL).** Main is
b60717c; "main with the 1 s stop" is main with §5's stop raised to 1 s, the bar issue 89 set.
- The issue 89 cases without a budget (five formulas, 2^22 tuples, widths 1 and 2, three runs):
  1.00 or more of main with the 1 s stop on both backends. `spg_200_316` ran 3.7 times main at
  width 1 and 2.8 times at width 2 on CUDA, 8.2 and 17 times on OpenCL.
- Calls without a budget, on 39 of the relaxed-atomics campaign's circuits
  (`$GPAP_RESULTS/relaxed_20261126/cnf`) and 44 formulas of the SAT Competition 2024 main track
  in three size groups (probe sweeps at widths 1 to 3, flags-only checks of 5 to 100 literals,
  three runs): geometric means of 1.07 (circuits), 1.08, 1.14 and 1.39 (small to big) times
  main on CUDA, and 1.06, 1.09, 1.21 and 1.41 on OpenCL. Calls with a budget keep §5's rule and
  ran 1.00 to 1.12 times main by group; past the spread of their runs, single cells went down
  to 0.89.
- Per cell, 24 of the 1,604 calls without a budget ran slower than main by more than the spread
  of their runs, 19 of them by 3.1% or less. The other five (0.23 to 0.86) are calls of 2 to
  17 ms with one launch in both arms. Run again nine times on the reviewed code, none was
  slower: by each arm's fastest run the five ran 0.99 to 1.15 times main. Stalls of several
  milliseconds set the medians, and they hit both arms alike (50 and 51 of 252 runs on CUDA,
  34 and 27 on OpenCL).
- The same answers: every call that ends on its count found main's conflicts, and §11's
  application gates gave main's results: `gpap mine` with no deadline wrote main's clauses on
  all 41 formulas, and `gpap sample` gave main's models in main's order on all 11 runs that end
  on their count. At its defaults `gpap mine` took 1.00 of main's time.
- A budget is checked between launches, so a call a few milliseconds faster can start one more
  launch before the deadline and overrun it. On CUDA, `hw_6s215rb0_c10` at width 3 on an 8 s
  budget ran 39 launches instead of 38 and ended 0.75 s late: more tuples, at 0.94 of main's
  rate. The stop inside the kernel removes this (§14).
- The longest single launch took 45 s: 262,144 sets at width 3 on
  `hwmcc17miters-xits-iso-6s281b35` (OpenCL). A full launch of such sets, four times as many,
  would run for minutes.
- A Colab T4 (CUDA), before the host-side fill below: 1.07 times main without a budget, 1.00
  with one, the same answers.

**The host side.** The device waits while the host builds a launch's matrix, and a full launch
carries up to 2^20 sets, so on fast formulas that work shows. The first version drew a launch's
tuples whole into a 64-bit buffer grown by doubling and narrowed it after: probes at width 3 on
six fast formulas ran 0.91 of main on CUDA and 0.95 on OpenCL (medians of five runs), while on
`asconhashv12` one full launch took 2.84 ms, upload included, and §5's three launches 2.83 ms.
Filling the 32-bit matrix a slice of 2^16 literals at a time removed the loss (1.09 and 1.13).
Narrowing each slice by index into the sized matrix, a loop the compiler vectorises, instead of
a push_back per literal, added 2 to 5% at widths 1 to 3 on both backends (one binary choosing
its fill at run time, nine alternated runs; on CUDA, compared by each arm's fastest run, since
random stalls, most of 3 to 13 ms, hit 6 to 13 of every arm's 54 runs, main's included). The six
formulas then ran 1.13, 1.10 and 1.14 times main at widths 1 to 3 on CUDA and 1.14, 1.10 and
1.18 on OpenCL;
the lowest cell was `asconhashv12` at width 3 on CUDA, 0.99 (0.05 ms of 4.7). One campaign had
shown more stalls with the indexed fill on OpenCL (20 of 60 runs at widths 2 and 3, 8 with the
push_back); the nine alternated runs did not repeat it (4 of 108 against 5).

Data: `$GPAP_RESULTS/queue_ticks_20261130/` (`athena_a100/qt5_sweep2`, `qt6` and `qt7` the
ticks rule's A100 campaigns, `colab_t4/t7` the T4's, `athena_a100/qcost` the watchdog query's
cost; `scripts/tmodel.py` the launch-time models; `scripts/ticks_final.patch` the ticks version;
`athena_a100/qt8` to `qt13` the new rule's A100 campaigns, `qt11` the final code's, `qt13`
the reviewed code's suites and the slower cells run again (`scripts/athena_qt13.sh`), and
`colab_t4/t8` the T4's, evaluated by `scripts/eval_qt8.sh`, `eval_qt10.py` to `eval_qt12.py`;
`scripts/diag_patch_qt9.py` and `diag_patch_qt12.py` the experiments' switches).

## 14. A launch that stops itself (issue 94; 2026-12-04 to 2026-12-06, A100s and an RTX 4080)

**The problem.** Since §13 only a call with no deadline takes full launches. A call with a
`seconds` budget, and every call on a watchdog GPU, keeps §5's rule, so a launch's length is
again a guess, and on formulas with deep sets every short launch waits for its slowest set.

**The spike (2026-12-04, throwaway, `$GPAP_RESULTS/stop94_20261204`).** A queue-shaped kernel
whose rows check a stop before every claim, on an Athena A100 (CUDA and NVIDIA's OpenCL) and
PoCL's CPU driver (a laptop):
- An absolute deadline on the device clock stops a launch within one set, and the sets it
  finished are a prefix of the block: `%globaltimer` through inline PTX (Triton, and NVIDIA's
  OpenCL C) and `cl_khr_kernel_clock` (PoCL). The clock reads 40 s ahead of the host's, so the
  host maps its deadline from a stamp of the device clock; PoCL's counts about 2.92 ticks a
  nanosecond, so a KHR clock needs its rate too, measured on a warm kernel.
- A budget timed from each row's own start fails: rows start in waves (4,096 one-warp programs
  past the A100's 3,456 resident blocks; 40 rows on 20 CPU threads), and each wave restarts it.
- Flags the host writes while the kernel runs work only on some implementations.

**The cost of the check (2026-12-05, Athena A100, campaign stop94c).** The clock read and
compare before every claim, in the real queue kernels on main 5888426, over 21 formulas and five
workloads: quiet-cell geometric means 1.0015 (CUDA) and 1.0003 (NVIDIA OpenCL), identical answers
and ops; two more registers, no spills.

**The rule (2026-12-06).** The counter buffer is the launch's header: the next set, the launch's
first set and a deadline in device ticks. Before each set a row reads the clock, reduced over
the warp's lanes in Triton so the whole warp takes one branch; past the deadline it may take
only the launch's first set, by a compare-and-swap one row alone can win, so a launch finishes
at least one set. The host maps the deadline from one stamp per call (a stamp per launch since
the PR's second review: the device clock drifts from the host's), reads the counter back as the
finished prefix, ends the call at the caller's deadline and resumes a watchdog's slice (0.25 s;
1 s since the third review). Every launch of a call that can stop takes the cap. Each plug
checks its clock once per device and process, and a clock that does not count at its rate counts
as none; on OpenCL only NVIDIA's driver (PTX) and devices that are not GPUs (KHR) get one, so
another vendor's GPU keeps §5's rule. (Since issue 100, 2026-12-06, a decision with no new
measurement: the core checks the clock once per backend and device, and only a clock whose rate
is stated counts, so on OpenCL only NVIDIA's driver gets one. A KHR clock's rate had to be
measured, three 50 ms windows at the first open, and its error would carry into every deadline;
PoCL now keeps §5's rule under a budget.)

**Measured (2026-12-05 to 06, a Colab A100-SXM4-40GB, driver 580.82.07, Triton 3.8).** Main
21d7aa0 against the branch, over the cost campaign's 21 formulas (13 SAT Competition 2024 picks,
8 circuits), each call in a process of its own:
- Probe sweeps under a 1 s budget (2^23 tuples, widths 1 to 3; CUDA two runs in mirrored order,
  OpenCL one): geometric means 1.049 (CUDA, 0.954 to 2.22) and 1.066 (OpenCL, 0.923 to 2.65)
  times main's rate. The budget binds on the deep formulas, and there the launches fall from
  31 to 9 (`1-ZC-1024-K-117`: 2.22, 1.80, 1.58 times main at widths 1 to 3 on CUDA, 2.65, 1.98,
  1.73 on OpenCL), `hwmcc17miters-xits-iso-oski15a08b00s` 1.19 to 1.43 (OpenCL 1.29 to 1.80),
  `rook-42-0-1` 1.11 to 1.22.
- The same answers: equal conflict digests in every cell, and each of the 165 budgeted sweeps
  that stopped short found exactly the conflicts an unbudgeted sweep of its prefix finds.
- A watchdog emulated (`GPAP_QUEUE_WATCHDOG=1`, no budget, 2^20 tuples, widths 1 and 2, the 12
  smallest formulas): slices of 0.05, 0.25 and 1 s ran 1.010, 1.048 and 1.033 times main's
  clock rule (`rook-42-0-1` 1.36 at 0.25 s). The slice stays 0.25 s (raised to 1 s by the third
  review, for the fixpoint's kept states: below).
- Calls with no deadline launch as on main (the same launches, ops and answers in every cell):
  0.991 times main over 105 cells, 0.996 over the 56 calls of 0.1 s or more (0.970 at worst).
  Run again with both orders on the four fastest formulas (four rounds), the probes cost 2% on
  average and 6% at worst (`epfl_voter` at width 3, 28 ms calls); budgeted OpenCL sweeps there
  ran 0.978 (0.952 to 1.028). The claim's new code costs on the shortest calls of the fastest
  formulas, though it reads no clock without a deadline (the third review gives such calls a
  build without the check, main's machine code: below).
- `gpap mine` at its defaults (10 s, 200k tuples a width, widths 1 and 2; two seeds, CUDA):
  the same clauses on all 42 runs, since the tuple budget binds first. The clock check at
  device open cost a median 24 ms a run, with a 20 ms gap between its stamps then; the gap is
  now 5 ms. The two formulas near the 10 s budget took 1 to 4% longer.
- Registers: the queue kernels 45 to 49 (WAVE) and 47 to 49 (scalar), the probe kernels 60 to
  48 and 56 to 63, no spills: occupancy is set by the 32 one-warp blocks an SM holds.

**A real watchdog (2026-12-06, a laptop's RTX 4080 under WSL, driver 596.58, which reports
one).** Main 21d7aa0 against the branch, with no switch set:
- No budget, the 12 smallest formulas (2^20 tuples, widths 1 and 2, one run): 1.033 times
  main's rate (0.88 to 2.09) on a third to a half of main's launches (`rook-42-0-1` at width 2:
  45 to 15), the same answers. The branch on the clock's rule (`GPAP_QUEUE_CLOCK=0`) ran 0.990
  (0.74 to 1.79): calls of 10 to 70 ms spread that much on this laptop. On the calls of 0.2 s
  or more the clock ran 0.95 to 1.01 times main.
- A 1 s budget, the same formulas (2^23 tuples, two runs in mirrored order): 1.001 (0.87 to
  1.09), the same digests, and the ten sweeps that stopped at the deadline found the conflicts
  of their prefix.
- No budget on two deep formulas (2^20 tuples, one run each, the clock against
  `GPAP_QUEUE_CLOCK=0`): launches averaged 0.25 to 0.31 s, the slice and a set, and none was
  killed. `1-ZC-1024-K-117` took 1.23 against 1.29 s (5 launches against 10) at width 1 and
  2.49 against 3.29 s (9 against 46) at width 2; `hwmcc17miters-xits-iso-oski15a08b00s` 7.55
  against 7.68 s (26 launches each) and 15.7 against 17.6 s (51 against 177). The same answers.

**Seen on the way.** On the Colab VM, `test_a_deadline_that_does_not_cut_the_call_moves_no_fold`
fails after `test_queue.py` in one process, on main as on the branch: calls on its
300,000-variable formula slow from about 23 ms to 220 ms after a few engine cycles, and its
deadlines of 25 ms then pass before the first block. Alone, or after its own file, it passes;
on the laptop's 4080 it passes after `test_queue.py` too.

**The third review (2026-12-06, the laptop's RTX 4080 under WSL, driver 596.58, and the kernel
tables).**
- *Two builds of each queued kernel (issue 99).* A launch with no deadline runs a build without
  the check (`STOP` 0 in `_claim`), and a launch with one the build that stops. Compared with
  cuobjdump, the eight plain queue and probe kernels are main 21d7aa0's machine code,
  instruction for instruction, and the eight that stop are this branch's before the split
  (1b61a6e), for sm_80 and sm_89: calls with no deadline pay nothing for the stop, and calls
  with one pay what they paid above. On the 4080 with the watchdog off (`GPAP_QUEUE_WATCHDOG=0`),
  the 12 smallest formulas, 2^20 tuples, widths 1 and 2, six runs a cell in both orders: 1.002
  times main (medians; 0.94 to 1.12 a cell, the spread of 10 to 70 ms calls on this laptop),
  the same conflicts and the same launches a call.
- *The watchdog's slice, now 1 s.* The fixpoint's kept states need long launches
  ([FIXPOINT_FINDINGS.md](FIXPOINT_FINDINGS.md) §8: a launch keeps states only where a row takes
  32 of its probes). On that section's 16 formulas, with kept states, 0.25 s slices ran 1.02
  times the clock's rule and 1 s slices 1.19 (geometric means over the calls of a second or
  more; the same failed lists and roots). `Nb44T6` took 6.84 s in 0.25 s slices, 2.42 s in 1 s
  slices, 8.75 s on the clock's rule and 2.48 s a block a launch; `bvsub` 3.30, 2.43 and 3.56 s;
  `T105` 20.70, 20.44 and 28.16 s. `g2-ak128` needs 2 s slices (11.77 s, against 17.13 s at
  1 s). Without kept states the slice changes nothing (1.027 times the rule either way). The
  slice is half of Windows' 2 s TDR.
- *Probe sweeps on the 4080's watchdog in 1 s slices*, no budget, the 12 smallest formulas:
  1.002 (one run) and 1.019 (three runs) times main's clock rule, the same conflicts. On the two
  deep formulas launches averaged 0.42 to 0.98 s, none was killed, and the clock ran 1.09 and
  1.49 times its own clock rule on `1-ZC-1024-K-117` (widths 1 and 2), 1.05 and 1.13 on
  `hwmcc17miters-xits-iso-oski15a08b00s`.
- *Is this laptop's watchdog enforced?* The device reports one. Fixpoint runs with
  `GPAP_QUEUE_WATCHDOG=0` (FIXPOINT_FINDINGS.md §8) had launches of 2.4 to 5.5 s on average and
  none was killed; that proves nothing for other machines, so the default keeps the slice.

(`$GPAP_RESULTS/stop94_20261204`: `README.md` the spike, `cost/` the check's cost, `ab/` this
A/B: `analyze.py`, `out/` with the JSON lines, the suites' logs and the mining runs;
`local4080/` the 4080's runs: `run4080.sh`, `deep.sh`, `fixpoint.sh` and `review3.sh`.)

