# The packed word's layout: a split passed at launch, and an int64 word

> **Reader:** contributors and researchers — what the packed clause word's layout costs, and why
> the engine derives it per formula (GitHub issue 49). A dated research log, not a user guide.
>
> **Status:** settled 2026-12-14: an int32 word whose split is a kernel argument, and an int64
> word for the formulas no int32 split holds.
> **Measured:** 2026-12-14, CUDA and OpenCL, Triton 3.6.0: a Colab T4 (15 GB, sm_75, driver
> 580.82.07), §2 to §4, and an Athena A100-SXM4-40GB (driver 595.71.05), §5; 2026-12-16, OpenCL
> on both, §6; 2026-12-18 and 19, the reviewed branch on Athena's A100s, §7.
> **Rule lives in:** `cpp/src/formula.cpp` (`packed_shift`), `cpp/kernels/bcp.py` (`_fields`),
> `cpp/kernels/bcp.cl` ("the packed word"), `cpp/tools/build_kernels.py` (`WORDS`).
> **Gated by:** `tests/engine/test_formula.py`, `tests/engine/test_core.py`.

## 1. The question

The word held a count of a clause's literals not yet false and the sum of their indices in one
of two compiled-in splits, 16|16 or 8|24: 60 of the 69 kernel binaries existed once per split,
and a formula outside both was refused. Of 279 SAT Competition hardware formulas a probing study
tried, 61 were (`$GPAP_RESULTS/probe_value_20261127`). Two alternatives were built beside the
two splits and measured against them
(`$GPAP_RESULTS/packed_split_49_20261214/`, `prototype.patch`).

## 2. A split passed at launch is free; an int64 word is not

Rates over the compiled-in splits, best of the repetitions, arms back to back. Every
count-terminated cell gave the same model count on all three layouts, every probe and check the
same answers. With the split compiled in, the prototype's kernels were main's, byte for byte in
their executable sections.

| | split an argument | int64 word, 32\|32 |
|---|---|---|
| sampler, pinned batch, 23 cells | 0.998 (0.98 to 1.03) | 0.82 (0.69 to 0.98) |
| its scalar kernel, 8 cells | 0.99 | 0.87 |
| its WAVE kernel, 15 cells | 1.00 | 0.80 |
| probes, 4 circuits | 1.00 | 0.73 to 0.91 |
| flag checks, 2 circuits | 1.00 | 0.79 to 0.94 |
| rows where memory sets the batch | the same | 0.67 to 0.87 |

So the split is an argument: one binary serves every split, its sum field as wide as the
variable count needs. The int64 word serves only formulas that need it: it loses about a fifth
of the rate, and rows where memory bounds the batch.

## 3. What each layout accepts

A split derived from the variable count holds 31 of the 61 refused formulas in an int32 word;
the other 30 have a clause too long for the count field that leaves, and take the int64 word.
Five of them were run: three on the derived int32 split (a clause of 257 to 263 literals), all
five on the int64 word (two have a clause of about 10,000). Where both ran they found the same
failed literals; the int64 word probed at 0.75 to 0.89 of the int32 rate, with 2,531 to 2,983
rows against 4,096.

## 4. The shipped implementation against 0.5.0

The branch against v0.5.0 (21675e9), two trees built on one T4, arms back to back with the order
rotated, best of two processes per arm, each the best of five calls after 1.5 s of warm-up.
"int64" is the branch with every engine pinned to the int64 word (`GPAP_SHIFT=32`). On 26
formulas of the SAT Competition 2024 main track (a stratified sample, six per clause-count band
up to 5M clauses, fixed seed, 2026-11-20; a 27th was lost to a name clash), probes of random
literal tuples of widths 1 and 2 on the queue, and checks of 65,536 sets of 8 literals, flags
only and with the assignment read back. Every cell gave the same answers under all three arms.

| rate over 0.5.0's | branch: geometric mean, median (range) | int64 word: geometric mean, median (range) |
|---|---|---|
| probes, CUDA, w1 / w2 | 1.005, 1.002 (0.98–1.06) / 1.002, 1.001 (0.97–1.04) | 0.837, 0.855 (0.58–1.03) / 0.821, 0.857 (0.60–1.00) |
| probes, OpenCL, w1 / w2 | 1.003, 1.001 (0.97–1.04) / 1.002, 1.001 (0.96–1.06) | 0.833, 0.832 (0.62–1.13) / 0.809, 0.814 (0.62–1.07) |
| checks, CUDA, flags / assignments | 1.026, 1.001 (0.96–1.66) / 1.012, 0.999 (0.95–1.11) | 0.920, 0.939 / 0.936, 0.985 |
| checks, OpenCL, flags / assignments | 1.039, 1.000 (0.95–1.77) / 1.001, 0.996 (0.88–1.19) | 0.907, 0.913 / 0.916, 0.976 |

The checks' outliers above 1.1 are 0.5.0's slow runs: the int64 arm gains in the same cells.
A first pass, one warm-up call a check, read rates 1.9x apart on one build: a check of a small
formula lasts 0.2 s, shorter than the T4 takes to raise its clocks.

The sampler (CUDA) and the circuits of §2, three repetitions an arm: the branch at 0.999 of
0.5.0's rate over 12 sampler cells with a pinned batch (0.99 to 1.01), 0.997 over 12 with each
kernel forced, 1.001 where memory sets the batch, with the same rows, and 1.00 on probes and
checks (one assignment readout read 0.89, then 0.99 in four reruns). Every
count-terminated cell gave 0.5.0's model count. The int64 word there: 0.80 of the rate with a
pinned batch, 0.86 forced, 0.67 to 0.75 of the rows where memory sets the batch.

Not measured: mining and the bandit (off).

## 5. The same on an A100

The comparison of §4 on Athena: the branch (an uncommitted `dev` snapshot) against 0.5.0, one
A100 per worker, arms interleaved in each cell, on 33 formulas up to 13.3M clauses (one rep an
arm above 5M). Every cell gave the same answers. Probes of 65,536 tuples lasted 1 to 8 ms there,
and on a loaded node repeats of one build differed up to 3x, so each formula's sweep was sized
to about a quarter second (up to 2^23 tuples).

| rate over 0.5.0's | branch: geometric mean, median (range) | int64 word: geometric mean, median |
|---|---|---|
| probes, CUDA, w1 / w2 | 0.994, 0.996 (0.96–1.03) / 0.995, 0.998 (0.94–1.03) | 0.841, 0.872 / 0.831, 0.860 |
| probes, OpenCL, w1 / w2 | 0.984, 0.996 (0.92–1.00) / 0.992, 0.996 (0.96–1.02) | 0.813, 0.864 / 0.810, 0.850 |
| checks, CUDA, flags / assignments | 0.997, 0.997 (0.94–1.02) / 0.998, 0.994 (0.93–1.04) | 0.917, 0.974 / 0.960, 0.993 |
| checks, OpenCL, flags / assignments | 0.997, 0.999 (0.98–1.03) / 0.969, 0.997 (0.33–1.09) | 0.913, 0.973 / 0.909, 0.994 |

- OpenCL probes of the fastest formulas, 510 to 680,000 clauses at 60M to 200M tuples a second:
  the branch at 0.92 to 0.97 of 0.5.0's rate in both repeats (`ITC2021_Early_3`, width 1: 68.8
  and 68.7M against 66.8 and 66.7M); CUDA there 0.97 to 1.03, and the T4 0.96 to 1.06 on both
  backends. Not the split read at run time: §6.
- The checks' 0.33: one 0.5.0 run on `hwmcc17miters-...b00s` read the assignments back 3x
  faster than every other run of it and its twin: likely the host's first touch of fresh
  memory, §7.
- The int64 word where memory sets the batch: `REGRandom-K4-L3` (13.2M clauses, 11.2M long), at
  0.50 to 0.53 on every kind.
- The sampler (CUDA), three reps: the branch at 0.993 over 10 cells with a pinned batch (a
  10 ms cell left out), 0.998 forced, 0.996 where memory sets the batch, with the same rows.
  The int64 word: 0.84, 0.89, and 0.67 of the rows.
- The suites on the A100: CUDA 1228 passed and 1 failed (a 10 ms budget's test, which failed 4
  of 20 runs on 0.5.0 too: issue 122), OpenCL 1068 passed, the engine tests on the int64 word
  753, the evaluation layer's 216.

## 6. The split compiled into the OpenCL program does not help

Does §5's OpenCL loss come from reading the split at run time? A trial plug, since reverted,
compiled `bcp.cl` once more per split, the split a constant
(`$GPAP_RESULTS/packed_split_49_20261214/`, `split_trial.patch`, `split_a100/`, `split_t4/`).
Three arms on Athena's A100s, as in §5: 0.5.0, the branch, and the branch with a program per
split. OpenCL probes on the 26 formulas of §4, sweeps of about a quarter second (up to 2^25
tuples), three processes an arm on the 15 fastest; checks on those 15. Every cell gave the same
answers; the trial's tests failed with the constant one off: its program ran.

| rate over 0.5.0's, best process | the branch | with a program per split |
|---|---|---|
| probes, the 11 formulas at 60M to 200M tuples a second, width 1 / 2 | 0.990 / 0.997 | 0.970 / 0.996 |
| probes, the other 15, width 1 / 2 | 0.998 / 0.999 | 0.999 / 1.000 |
| checks, the 15 fastest, flags / assignments | 0.998 / 1.008 | 0.999 / 0.998 |

- The loss is a slow mode that some processes of the branch fall into, with or without the
  constant: 10 to 16% below 0.5.0's rate at width 1, all five calls of a process alike.
  On the 7 formulas above 95M tuples a second, 0.5.0 had no process below 0.95 of its best, the
  branch 12 of 21, a program per split 10 of 21 (`fixedbandwidth-eq-31`: 0.5.0 200 to 203M in
  all three; the branch 203, 203 and 174M; a program per split 175, 177 and 174M). At width 2,
  1, 1 and 2 of 21. §5's loss there is this mode, in both of its processes.
- What it is not, on one A100 of a debug node (2026-12-16; `slow_dbg/`, `split16_dbg/`,
  `trial_dbg/`): host load, which slows and spreads both versions; the split's value,
  since pinned to 0.5.0's, 16, the branch is as slow (`fixedbandwidth-eq-31`: 189.3M against
  200.1M); how the split reaches the kernels, since a program per split had as many processes
  slow, 7 of 10; slower code, since the branch's fast processes reach 0.5.0's best (204.4M
  against 203.9M); the clock, alike for both versions (OpenCL at the A100's 1095 MHz base clock
  there, CUDA 1230 to 1365 MHz). Next: issue 125.
- A split new to the device costs a compile at engine creation, about 5 s on the A100 and 6 to
  7 s on the T4, then 15 to 30 ms from NVIDIA's disk cache; the T4's OpenCL backend tests took
  155 s with it on a first run, 32 s without.

So the branch keeps one int32 program, which reads the split from each launch.

## 7. The reviewed branch, and implications a second on both words

After review, the branch (d34ad4f, a `final` snapshot) against 0.5.0 on Athena's A100s, as in
§5: the 33 formulas, the circuits and the sampler, 47 cells, arms interleaved
(`$GPAP_RESULTS/packed_split_49_20261214/perf_head/`). The sampler's rate here is implications a
second from the engine's own sampler, run directly: `gpap bench` reads a formula in Python and
cannot load 100M clauses. Every cell gave the same answers in every arm.

- Against 0.5.0: probes and flag checks at 0.99 to 1.00, the sampler at 0.98 to 0.99 (geometric
  means), lowest on small formulas at large batches: 0.955 to 0.976 (`x9-11094` at 442,368 rows
  0.955; the circuits' sampler CNFs at 32,768 rows 0.963 to 0.976), and two cells at 0.935 and
  0.936 not re-measured (`55.sk_3_46`, whose reps spread 17 to 18% in both arms; `s38584_c10`
  on the scalar kernel at 442,368 rows, two reps). Interleaved on a debug node with the branch
  before review round 5 (a6dc6e0), the low WAVE cells and those at 442,368 rows, on either
  kernel, read 0.988 to 0.999 there: they lost 2.6 to 4.4% to the column-tiled kernels' stride
  loop and int64 column offsets (`cpp/kernels/helpers.py`), which cover rows wider than CUDA's
  65,535 programs along y, up to 2^31 - 1 columns. The scalar kernel's cells at 32,768 rows read
  0.976 to 0.979 there already, and lost 0.3 to 1.5% more. Likely the reset of many short rows,
  where a program copies a few hundred words (not profiled). Kept.
- The int64 word against the int32 word on the same formula, implications a second: 0.72 (0.52
  to 0.93) on the 33 at each word's own batch, 0.86 on the circuits at one batch, 0.77 (0.68 to
  0.85) on 5 formulas of 10M to 118M clauses that 0.5.0 refused, at 0.59 to 0.70 of the rows.
- On 7 formulas only the int64 word holds (1.6M to 126M clauses), against an int32 word on the
  same formula with its 1 to 2,401 over-long clauses cut into chains of new variables (at most
  0.01% more variables, the same probe conflicts): 0.66 (0.56 to 0.79), at 0.53 to 0.69 of the
  rows; probes 0.94 and 0.93. Cutting instead: issue 129.
- Checks with assignments swung 2 to 4x between processes of one build, in every arm (the
  circuits' read 0.872 against 0.5.0). On one node (`perf_head/diag/`), 20 processes read
  `f9idw`'s assignments back at 46 to 5,330 sets a second, while page-locked copies ran 20 to 26
  GB/s in all 25 processes there. The readout writes into fresh host memory, and a page first
  touched on a NUMA node short of free memory stalls on failed compaction. Their rates in §4, §5
  and here measure the host as much as the engine: issue 130.
