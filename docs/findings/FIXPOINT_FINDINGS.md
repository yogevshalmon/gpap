# The width-1 failed-literal fixpoint in the core

> **Reader:** contributors and researchers — why `gpap_probe_fixpoint` folds between launches and chases each fold, why its probes mark and keep states, how its counts were chosen, and what was measured. A dated research log, not a user guide.
>
> **Status:** built on CUDA (issue 74); the counts were tuned on seven formulas on one GPU, and
> §5's and §6's losses (formulas with many small folds, mostly on the A100) are open, as are
> §7's (a few formulas of one to three seconds on the A100), and §8's (kept states on a GPU
> whose kernel watchdog keeps launches short). OpenCL folds on the queue's rows too (the
> `rebase` kernel, §9), and its probes mark and keep states (the probe kernel, §10).
> **Measured:** 2026-11-26 on a laptop's RTX 4080 (12 GB, WSL2), branch `fixpoint-74` on main
> `b60717c`: a schedule emulation on the engine (§2), the build (§3, §4) and the 47 formulas of
> the 2026-11-24 record (§5); 2026-11-26 to 27, 173 large formulas on a Colab T4 and an Athena
> A100 against CaDiCaL on a Zeus core, and the ring-0 fix (§6); 2026-11-27, marks and kept
> states on the RTX 4080, a Colab T4 (the prototype) and an Athena A100 (§7); 2026-12-04, the
> branch rebased onto main `5888426`, on the A100 and the RTX 4080 (§8); 2026-12-04, OpenCL's
> fold on the queue against its chunks on the RTX 4080 (§9); 2026-12-05, OpenCL's marks and kept
> states on the RTX 4080, an Athena A100 and the laptop's CPU through PoCL (§10). The rounds it
> replaces were measured on 2026-11-24 ([PROBE_QUEUE_FINDINGS.md](PROBE_QUEUE_FINDINGS.md)
> §12's formulas; data in `$GPAP_RESULTS/width1_vs_cadical_20261124/`).
> **Rule lives in:** `cpp/src/fixpoint.cpp` (the schedule, the chase, the counts, when a launch
> keeps states), `cpp/src/engine.cpp` (`QueuedCall::fold`, `QueuedCall::launch_probes`),
> `cpp/kernels/bcp.py` (`_bcp_rebase_kernel`, `_bcp_probe_kernel`), `cpp/kernels/bcp.cl`
> (`gpap_rebase`, `gpap_probe_*`).
> **Gated by:** `tests/engine/test_fixpoint.py`, `tests/engine/test_opencl_pieces.py` (the
> rebase and the probe kernel across row pieces).

The design is in [ENGINE.md](../ENGINE.md) §3 and §6b. Data, drivers and logs:
`$GPAP_RESULTS/fixpoint_20261126/`.

## 1. What the rounds paid for

Before, the fixpoint was mining's Python loop: probe every free literal from one root, fold the
failed ones at the round's end, repeat until a round finds none. On 2026-11-24, on a T4, one core
running CaDiCaL reached the same fixpoint 5.6 times faster than the queue on `rook-42-0-1`
(18.3 s against 103 s): 372 rounds and 53.7M probes. After the first, every round failed exactly
42 literals, each of which fails only once the last round's are folded: a chain. `1-ZC-1024-K-117` took 349 rounds,
`1-ZC-512-K-65` 193, the Hardware formulas 10 to 19.

## 2. Which schedule (an emulation, 2026-11-26)

`scripts/spike.py` emulated schedules on the engine as it was: every block is its own call, so its
times mean nothing, but its counts are what a core loop does. Every schedule reached the same root
on every formula. Probes in millions and passes, blocks of 8,192 jobs:

| formula | rounds | fold after every block | + chase: ring 0 | + chase: full backward closure | + deepening (≤ 8 rings) |
|---|---|---|---|---|---|
| `rook-42` | 53.7, 372 | 29.5, 369 | 0.31, 2 | 1.02, 2 | 0.31, 2 |
| `1-ZC-512` | 10.0, 193 | 9.7, 193 | 0.37, 2 | 1.33, 2 | 0.37, 2 |
| `cbpmas_prop_14` | 2.74, 19 | 2.05, 19 | 2.05, 19 | 0.41, 3 | 0.43, 3 |
| `mo_prop_4` | 5.87, 13 | 4.46, 12 | 4.49, 12 | 1.65, 2 | 2.33, 5 |
| `sokoban-p20` | 1.47, 7 | | 0.97, 4 | | 0.81, 2 |
| `preimage_80r` | 0.79, 8 | | 0.33, 5 | | 0.31, 4 |

- **Folding alone barely helps:** the chains do not follow the probe order.
- **The chase is what removes the rounds.** Ring 0 (the negations of the free literals of every
  long clause that lost a literal to the fold) follows `rook-42` and `1-ZC-512` in two passes. On
  the Hardware formulas the next failure lies further back: walking back along binary
  implications reaches it (`cbpmas` 19 passes to 3).
- **The full closure inflates the chase** where ring 0 already works (`rook-42` 3.3 times the
  probes); probing ring 0 first and walking back only when it finds nothing keeps both.
- **Safe marks** (every literal on a non-conflicting probe's trail is shown too) saved 2% on
  `rook-42`, 23% on `1-ZC-512`, and 60% of the one pass on `Break_triple_20_36`, which has no
  failed literal. Not built (stage 2 of issue 74).

## 3. The build: what a chase launch takes

Time to the fixpoint in seconds, single runs (`scripts/check_root.py`), against the rounds on the
same build; the same root on every formula and every variant. Chase blocks were then sized by the
queue's rows. A: ring 0, then each next ring back, in blocks of its own. B: A, each chase block
filled with the pass's next literals up to the rows. C: ring 0 and the walk back in one stream,
each block filled to the rows. D: ring 0 alone first, then C's walk (the rule kept).

| formula | rounds | A | B | C | D |
|---|---|---|---|---|---|
| `rook-42` | 25.7 | 1.06 | | 17.0 | 1.05 |
| `1-ZC-512` | 5.60 | 0.350 | 0.360 | 0.912 | 0.342 |
| `cbpmas_prop_14` | 0.323 | 0.229 | 0.215 | 0.156 | 0.203 |
| `mo_prop_4` | 1.01 | 1.69 | 1.51 | 1.25 | 1.10 |
| `f9idw` | 2.14 | 2.22 | 2.66 | 1.83 | 2.27 |
| `sokoban-p20` | 4.22 | 3.53 | 3.10 | 3.69 | 3.70 |
| `preimage_80r` | 0.120 | 0.089 | | 0.081 | 0.087 |

- **A launch's latency is its deepest probe.** On `mo_prop_4` under B, 553 launches took 1.40 s
  of the call's 1.56 s and 402 folds 0.10 s (median fold 0.19 ms): a launch of one job a row
  still waits about 1.3 ms.
- **A literal further back implies more.** C made `rook-42` 16 times slower than A: the walk's
  probes are the deep ones. D sends ring 0 alone first.

## 4. The counts

The schedule's blocks became fixed counts (not the rows) after a memory-limited sampling run
mined 438 units against 931 without the limit (same root): which literals fail depends on where
the folds fall. With counts, the failed list is a function of the formula. Seconds, best of 3:

| | `mo_prop_4` | `f9idw` | `cbpmas_14` | `sokoban` | `rook-42` | `1-ZC-512` | `preimage` | total |
|---|---|---|---|---|---|---|---|---|
| D, chase idle limit 1 | 1.529 | 2.490 | 0.286 | 3.038 | 1.036 | 0.326 | 0.080 | 8.786 |
| D, idle limit 2 | 1.143 | 2.239 | 0.206 | 2.015 | 1.079 | 0.312 | 0.082 | 7.075 |
| D, idle limit 4 | 1.063 | 2.240 | 0.199 | 3.838 | 1.037 | 0.336 | 0.082 | 8.794 |
| D, idle limit 8 | 1.088 | 2.211 | 0.198 | 4.245 | 1.061 | 0.344 | 0.083 | 9.230 |
| counts: first block 8,192, chase block 2,048 | 1.086 | 2.164 | 0.231 | 2.409 | 1.029 | 0.474 | 0.082 | 7.474 |
| first 32,768, chase 2,048 (kept) | 0.836 | 2.029 | 0.173 | 1.966 | 1.098 | 0.473 | 0.078 | 6.654 |
| first 131,072, chase 2,048 | 0.603 | 1.622 | 0.120 | 2.970 | 1.076 | 0.488 | 0.078 | 6.957 |
| first 32,768, chase 1,024 | 0.821 | 2.186 | 0.161 | 1.912 | 1.038 | 0.531 | 0.078 | 6.727 |
| first 32,768, chase 4,096 | 0.851 | 1.966 | 0.162 | 2.476 | 1.034 | 0.315 | 0.080 | 6.883 |
| first 32,768, chase 8,192 | 0.816 | 1.993 | 0.170 | 2.494 | 1.072 | 0.322 | 0.078 | 6.946 |

The idle rows ran D with rows-sized chase blocks; the rest, fixed counts with idle limit 2.
Kept: idle limit 2, first block 32,768, chase block 2,048, the lowest total. No setting is best
on every formula: `sokoban` wants short chases and small first blocks, `mo_prop_4` long first
blocks. Against the rounds' single runs of §3, it is faster on all seven (`mo_prop_4` 1.21 times,
`f9idw` 1.05, `sokoban` 2.15, `rook-42` 23).

## 5. The 47 formulas against the rounds and against CaDiCaL

The 47 formulas of the 2026-11-24 record (35 from the SAT Competition 2024 main track, 12
Hardware) on the laptop's RTX 4080 with the kept counts (`scripts/run47.sh`,
`scripts/w1_compare.py`). Per formula, in one process: the rounds once (folding with
`assume_units`, as mining did), then the fixpoint, best of 3; a 256-literal warm-up before each,
the parse and the engine build not timed. "best CPU" is the record's faster same-task CaDiCaL arm
on the same laptop's i7-13800H, one core (the record has none for the Hardware formulas).

| formula | clauses | rounds s | rounds | fixpoint s | passes | folds | rounds/fixpoint | best CPU s | CPU/fixpoint | root |
|---|---|---|---|---|---|---|---|---|---|---|
| `fixedbandwidth-eq-31_shuffled.cnf` | 510 | 0.000 | 1 | 0.000 | 1 | 0 | 0.98 | 6.8e-05 | 0.25 | same |
| `mdp-28-16-unsat.cnf` | 4,218 | 0.002 | 1 | 0.002 | 1 | 0 | 1.16 | 0.000377 | 0.22 | same |
| `x9-11094.sat.sanitized.cnf` | 4,952 | 0.005 | 1 | 0.001 | 1 | 0 | 3.72 | 0.00057 | 0.43 | same |
| `x9-11034.sat.sanitized.cnf` | 4,955 | 0.001 | 1 | 0.001 | 1 | 0 | 1.01 | 0.000558 | 0.43 | same |
| `cnf_mo_prop_2_1768_2.cnf_0.00000000.sa` | 8,367 | 0.005 | 2 | 0.005 | 2 | 1 | 0.97 | - | - | same |
| `cnf_mo_prop_9_12912_2.cnf_0.00000000.s` | 8,367 | 0.004 | 2 | 0.005 | 2 | 1 | 0.94 | - | - | same |
| `cnf_cbpmas_prop_25_20875_2.cnf_0.00000` | 16,144 | 0.006 | 2 | 0.007 | 2 | 1 | 0.98 | - | - | same |
| `stb_418_125.apx_1_DC-AD.cnf` | 16,917 | 0.001 | 1 | 0.001 | 1 | 0 | 1.18 | 0.0018 | 1.47 | same |
| `j3045_4_mdd_bm1.cnf` | 52,096 | 0.021 | 3 | 0.021 | 3 | 3 | 0.97 | 0.172 | 8.02 | same |
| `ER_500_30_3.apx_1_DC-ST.cnf` | 113,965 | 0.002 | 1 | 0.001 | 1 | 0 | 1.08 | 0.00884 | 6.18 | same |
| `ITC2021_Early_3.xml.cnf` | 125,980 | 0.022 | 4 | 0.019 | 2 | 4 | 1.19 | 0.243 | 13.01 | same |
| `Break_unsat_16_27.xml.cnf` | 127,845 | 0.017 | 1 | 0.016 | 1 | 0 | 1.08 | 0.07 | 4.40 | same |
| `preimage_80r_495m_160h_seed_379.cnf` | 224,206 | 0.143 | 8 | 0.082 | 5 | 12 | 1.75 | 0.131 | 1.61 | same |
| `Break_triple_20_36.xml.cnf` | 264,806 | 0.026 | 1 | 0.025 | 1 | 0 | 1.03 | 0.158 | 6.31 | same |
| `cnf_cbpmas_prop_14_17461_2.cnf_15.7600` | 276,106 | 0.333 | 19 | 0.168 | 3 | 105 | 1.98 | - | - | same |
| `cnf_cbpmas_prop_2_13116_2.cnf_9.980000` | 276,106 | 0.357 | 19 | 0.168 | 3 | 105 | 2.13 | - | - | same |
| `cnf_cbpmas_prop_6_14201_2.cnf_8.900000` | 276,106 | 0.346 | 19 | 0.168 | 3 | 105 | 2.06 | - | - | same |
| `cnf_cbpmas_prop_9_15343_2.cnf_12.07000` | 276,106 | 0.360 | 19 | 0.169 | 3 | 105 | 2.13 | - | - | same |
| `cnf_cbpmas_prop_35_24416_2.cnf_9.77000` | 276,108 | 0.361 | 19 | 0.168 | 3 | 105 | 2.15 | - | - | same |
| `rook-42-0-1.cnf` | 297,899 | 24.971 | 372 | 1.075 | 2 | 372 | 23.24 | 18.3 | 17.03 | same |
| `pcmax-scheduling-m37-28831-324346-SAT.` | 324,346 | 0.104 | 3 | 0.090 | 3 | 4 | 1.17 | - | - | same |
| `pcmax-scheduling-m35-32274-371389-SAT.` | 371,389 | 0.177 | 4 | 0.126 | 3 | 4 | 1.41 | - | - | same |
| `asconhashv12_opt64_H9_M2-MIC4kfhiA_m0_` | 373,459 | 0.188 | 2 | 0.153 | 2 | 1 | 1.23 | - | - | same |
| `cnf_mo_prop_10_14326_2.cnf_5.95000000.` | 506,581 | 0.496 | 11 | 0.589 | 6 | 229 | 0.84 | - | - | same |
| `cnf_mo_prop_11_15981_2.cnf_5.79000000.` | 506,780 | 0.472 | 10 | 0.510 | 5 | 161 | 0.93 | - | - | same |
| `cnf_mo_prop_7_9141_2.cnf_7.56000000.sa` | 507,004 | 0.442 | 10 | 0.496 | 5 | 172 | 0.89 | - | - | same |
| `circuit_64in64out_with_64gates_8in5out` | 507,968 | 0.039 | 1 | 0.043 | 1 | 0 | 0.90 | - | - | same |
| `g2-hwmcc15deep-bob12s02-k16.cnf` | 602,145 | 0.209 | 1 | 0.176 | 1 | 0 | 1.19 | 4.19 | 23.84 | same |
| `EDP3-11000.cnf` | 679,628 | 0.222 | 1 | 0.190 | 1 | 0 | 1.17 | 0.103 | 0.54 | same |
| `cnf_mo_prop_4_5236_2.cnf_43.96000000.s` | 797,663 | 1.002 | 13 | 0.784 | 4 | 240 | 1.28 | - | - | same |
| `1-ZC-512-K-65.sanitized.cnf` | 1,112,502 | 5.477 | 193 | 0.468 | 2 | 365 | 11.71 | 22.2 | 47.48 | same |
| `circuit_32in32out_with_70gates_7in7out` | 1,137,952 | 0.142 | 1 | 0.124 | 1 | 0 | 1.15 | - | - | same |
| `sokoban-p20.sas.cr.33.cnf` | 1,423,778 | 4.368 | 7 | 1.886 | 3 | 20 | 2.32 | 190.0 | 100.74 | same |
| `f9idw.cnf` | 1,570,021 | 1.858 | 7 | 2.017 | 4 | 176 | 0.92 | 33.8 | 16.76 | same |
| `circuit_32in32out_with_400gates_6in6ou` | 1,612,832 | 0.330 | 2 | 0.397 | 2 | 1 | 0.83 | - | - | same |
| `exam_flat_0.04_2018_3.cnf` | 1,994,905 | 1.862 | 5 | 1.524 | 4 | 15 | 1.22 | 9.59 | 6.29 | same |
| `REGRandom-K4-L2-Seed35.sanitized.cnf` | 3,306,240 | 0.487 | 1 | 0.394 | 1 | 0 | 1.24 | 0.228 | 0.58 | same |
| `hwmcc17miters-xits-iso-oski15a08b00s.s` | 4,368,063 | 27.483 | 3 | 19.029 | 2 | 4 | 1.44 | - | - | same |
| `hwmcc17miters-xits-iso-oski15a08b08s.s` | 4,369,241 | 27.242 | 3 | 18.668 | 2 | 4 | 1.46 | - | - | same |
| `Nb13T165.cnf` | 5,543,200 | 0.998 | 1 | 1.000 | 1 | 0 | 1.00 | 1.02 | 1.02 | same |
| `1-ZC-1024-K-117.sanitized.cnf` | 6,702,242 | 58.135 | 349 | 2.205 | 2 | 885 | 26.37 | 363.0 | 164.64 | same |
| `Nb44T6.cnf` | 6,737,280 | 8.425 | 1 | 8.620 | 1 | 0 | 0.98 | 1.41 | 0.16 | same |
| `T105.2.0.cnf` | 10,684,799 | 12.957 | 4 | 14.601 | 4 | 331 | 0.89 | 584.0 | 40.00 | same |
| `g2-T93.2.1.cnf` | 11,882,170 | 10.029 | 4 | 10.016 | 3 | 197 | 1.00 | 458.0 | 45.73 | same |
| `REGRandom-K4-L3-Seed40.sanitized.cnf` | 13,231,616 | 5.087 | 1 | 2.288 | 1 | 0 | 2.22 | 1.01 | 0.44 | same |
| `crafted_n12_d6_c4_num23.cnf` | 15,834,432 | 0.169 | 8 | 0.204 | 6 | 35 | 0.83 | 6.35 | 31.09 | same |
| `Kakuro-easy-097-ext.xml.hg_4.cnf` | 16,847,303 | 0.960 | 2 | 1.867 | 2 | 1 | 0.51 | 13.6 | 7.28 | same |

- **The same root on all 47.**
- **Against the rounds:** 1.45 times as fast (geometric mean; 1.18 under 100k clauses, 1.50 from
  100k to 1M, 1.55 above), from 0.51 to 26.4. The chains collapse: `1-ZC-1024` 349 rounds to 2
  passes (26.4 times), `rook-42` (23.2), `1-ZC-512` (11.7), `sokoban` (2.3), the five `cbpmas`
  (2.0 to 2.2), the `hwmcc17` miters (1.45).
- **Slower on 16,** most of them ties of a few milliseconds. The real losses keep the rounds' probe
  count, or halve it while folding many times: `Kakuro-easy` 0.51 (one fold, then two chase
  blocks of deep probes that found nothing; the rounds' engine had 143 rows), `circuit_32in32out_400gates` and
  `crafted` 0.83, the three `mo_prop` 0.84 to 0.93 (half the probes, 160 to 230 folds), `T105`
  0.89 (331 folds on 263 rows), `f9idw` 0.92. There each fold and chase launch costs more than
  the probes it saves.
- **Against one CaDiCaL core:** 4.31 times as fast over the 27 formulas with a CPU time. The core
  is faster on 8: four that take a few milliseconds, and `EDP3`, the two `REGRandom` and
  `Nb44T6`, each a single round, so the fixpoint has nothing to save there (`Nb44T6` and
  `REGRandom-K4-L3` leave few rows, issue 50). `rook-42`, where the core won 5.6 times against a
  T4 on 2026-11-24, now takes 1.08 s against its 18.3 s.

**In the sampler** (`gpap sample --mine on`, 10 `benchmarks/sampling` CNFs, `--portfolio b8`,
seed 5, against main `b60717c`; `$GPAP_RESULTS/fixpoint_20261126/gate/`): width 1 lists fewer
units, since a fold settles literals before they are probed (`70.sk_3_40` 3,014 against 2,453,
`56.sk_6_38` 1,236 against 913), the same root under them, and the same models on the eight runs
that stop at their target; `ProcessBean` and `UserServiceImpl` stop at their time limit on both.
With mining off the no-change gate is identical in 30 of 30 cells.

## 6. Where CaDiCaL's probing is slow: a T4 and an A100 (2026-11-26 to 27)

§5's formulas are mostly quick. Round 2 takes the large ones, where a CPU's propagation loop is
slow, and adds the Hardware set. 173 formulas (`scripts/r2/make_picks2.py`):

- the 146 SAT Competition 2024 main-track formulas of 100k clauses or more that the engine takes;
- the 27 distinct Hardware BMC formulas.

The 18 `cpipe` models are left out: a 301-literal clause over more than 32,767 variables is
past the packed word's envelope (`gpap_packed_envelope`, issue 49).

**The CPU arm** is §5's two CaDiCaL 3.0.1 same-task arms (`probe_all`, every free literal
probed with hyper-binary resolution off, and `bcp_api`) on one core of a Zeus Xeon Gold 6230,
capped at 900 s. "best CPU" is the faster arm. The nodes are shared (`dev` profile), so take the
ratios, not the seconds.

**The GPU arms** are §5's `w1_compare.py` (the rounds once, capped at 900 s; the fixpoint best
of 3), on:

- a Colab T4 (2 vCPUs; 1,280 rows);
- an Athena A100-SXM4-40GB (AMD EPYC 7742 host, shared `dev` nodes; 6,912 rows).

Both ran the branch before the ring-0 fix below. Data:
`$GPAP_RESULTS/fixpoint_20261126/r2_cpu/`, `r2_t4/`, `r2_a100/`; this table is
`scripts/r2_table.py 10`. "(hw)" marks a hardware model: the Hardware set and the competition's
`hwmcc` miters, BMC, multiplier, `goldcrest` and `post-cbmc` formulas. A `+` is a capped
rounds arm.

CaDiCaL's best arm takes 1 s or more on 84 formulas, 10 s on 41 and 100 s on 18; both arms
reach the cap on 7. The 41:

| formula | clauses | best CPU s | T4 rounds s | T4 fixpoint s | T4 rounds/fix | A100 rounds s | A100 fixpoint s | A100 rounds/fix | CPU/fix T4 | CPU/fix A100 |
|---|---|---|---|---|---|---|---|---|---|---|
| `grs-64-128.cnf` | 924,894 | >900 | timeout | - | - | 147.95 | 200.11 | 0.74 | - | >4 |
| `g2-ak128boothbg2msaig.cnf` (hw) | 1,715,262 | >900 | 43.62 | 43.26 | 1.01 | 5.09 | 4.88 | 1.04 | >21 | >184 |
| `hwmcc17miters-xits-iso-oski15a08b00s.s` (hw) | 4,368,063 | >900 | 109.26 | 71.85 | 1.52 | 12.56 | 8.65 | 1.45 | >13 | >104 |
| `hwmcc17miters-xits-iso-oski15a08b08s.s` (hw) | 4,369,241 | >900 | 109.42 | 71.85 | 1.52 | 13.68 | 8.56 | 1.60 | >13 | >105 |
| `1-ZC-1024-K-117.sanitized.cnf` | 6,702,242 | >900 | 143.21 | 2.93 | 48.87 | 40.10 | 2.44 | 16.42 | >307 | >369 |
| `hwmcc17miters-xits-iso-6s281b35.saniti` (hw) | 7,214,185 | >900 | 328.52 | 328.07 | 1.00 | 105.21 | 105.20 | 1.00 | >3 | >9 |
| `oisc-subrv-sll-nested-11.cnf` | 24,914,328 | >900 | timeout | - | - | timeout | - | - | - | - |
| `T105.2.0.cnf` | 10,684,799 | 848.4 | 42.56 | 44.15 | 0.96 | 7.45 | 10.36 | 0.72 | 19.2 | 81.9 |
| `grs-64-64.cnf` | 361,780 | 705.3 | 60.72 | 59.97 | 1.01 | 9.16 | 13.24 | 0.69 | 11.8 | 53.3 |
| `bvsub_19952.smt2.cnf` | 1,616,038 | 683.7 | 27.58 | 26.41 | 1.04 | 4.85 | 4.79 | 1.01 | 25.9 | 142.8 |
| `bmc_QICE_snp_vld_30.cnf` (hw) | 19,013,082 | 655.9 | 86.49 | 35.07 | 2.47 | 18.38 | 13.58 | 1.35 | 18.7 | 48.3 |
| `1-ZC-1024-K-116.sanitized.cnf` | 6,604,136 | 588.7 | 139.87 | 2.93 | 47.71 | 39.30 | 2.44 | 16.12 | 200.8 | 241.5 |
| `g2-T93.2.1.cnf` | 11,882,170 | 547.6 | 33.53 | 27.20 | 1.23 | 6.66 | 9.35 | 0.71 | 20.1 | 58.5 |
| `64_25.sanitized.cnf` | 13,064,746 | 468.0 | 52.78 | 26.71 | 1.98 | 10.89 | 5.58 | 1.95 | 17.5 | 83.8 |
| `sokoban-p20.sas.cr.33.cnf` | 1,423,778 | 349.8 | 29.48 | 12.98 | 2.27 | 2.37 | 1.34 | 1.76 | 26.9 | 261.0 |
| `hwmcc12miters-xits-iso-6s111.sanitized` (hw) | 2,102,486 | 260.2 | 12.34 | 10.60 | 1.16 | 2.26 | 2.90 | 0.78 | 24.6 | 89.6 |
| `sokoban-p20.sas.cr.25.cnf` | 1,088,738 | 182.6 | 16.36 | 7.84 | 2.09 | 1.38 | 0.93 | 1.48 | 23.3 | 196.9 |
| `rook-56-0-0.cnf` | 705,257 | 131.0 | 901.15+ | 7.36 | 122.38 | 116.00 | 4.44 | 26.10 | 17.8 | 29.5 |
| `goldcrest-and-9.cnf` (hw) | 1,133,240 | 99.5 | 8.67 | 2.52 | 3.44 | 1.83 | 0.71 | 2.58 | 39.5 | 140.5 |
| `1-ET-512-K-110.sanitized.cnf` | 2,547,402 | 98.2 | 7.34 | 1.10 | 6.70 | 4.99 | 0.96 | 5.18 | 89.7 | 102.1 |
| `1-ET-512-K-96.sanitized.cnf` | 2,068,700 | 60.0 | 7.72 | 0.86 | 8.95 | 3.85 | 0.76 | 5.08 | 69.5 | 79.2 |
| `1-ZC-512-K-61.sanitized.cnf` | 1,003,450 | 46.2 | 8.83 | 0.58 | 15.25 | 3.68 | 0.52 | 7.03 | 79.9 | 88.4 |
| `f9idw.cnf` | 1,570,021 | 44.3 | 5.00 | 4.12 | 1.21 | 1.06 | 2.10 | 0.50 | 10.8 | 21.1 |
| `cnf_mo_prop_5_6974_2.cnf_6.11000000.sa` (hw) | 506,780 | 43.1 | 1.27 | 1.00 | 1.27 | 0.34 | 0.53 | 0.65 | 43.1 | 82.1 |
| `post-cbmc-aes-ee-r3-noholes.cnf` (hw) | 2,928,183 | 41.9 | 3.56 | 1.22 | 2.92 | 0.88 | 0.84 | 1.05 | 34.5 | 50.1 |
| `cnf_mo_prop_4_5236_2.cnf_43.96000000.s` (hw) | 797,663 | 39.5 | 2.83 | 1.44 | 1.96 | 0.81 | 0.76 | 1.06 | 27.4 | 52.2 |
| `cnf_mo_prop_6_8441_2.cnf_39.93000000.s` (hw) | 700,072 | 38.2 | 2.20 | 1.31 | 1.68 | 0.60 | 0.62 | 0.97 | 29.2 | 62.0 |
| `openstacks-sequencedstrips-nonadl-nonn` | 483,561 | 33.0 | 0.62 | 0.55 | 1.13 | 0.18 | 0.20 | 0.94 | 60.3 | 169.0 |
| `1-ZC-512-K-67.sanitized.cnf` | 1,168,520 | 31.3 | 10.39 | 0.55 | 19.00 | 4.85 | 0.49 | 9.80 | 57.3 | 63.3 |
| `1-ZC-512-K-65.sanitized.cnf` | 1,112,502 | 29.2 | 9.90 | 0.55 | 18.14 | 4.56 | 0.49 | 9.23 | 53.6 | 59.2 |
| `1-ZC-512-K-63.sanitized.cnf` | 1,057,468 | 29.0 | 9.39 | 0.55 | 16.97 | 4.08 | 0.50 | 8.14 | 52.4 | 57.8 |
| `1-ZC-512-K-64.sanitized.cnf` | 1,084,860 | 28.9 | 9.67 | 0.55 | 17.66 | 4.33 | 0.50 | 8.73 | 52.8 | 58.3 |
| `1-ZC-512-K-60.sanitized.cnf` | 976,832 | 26.2 | 8.62 | 0.33 | 26.18 | 3.51 | 0.28 | 12.36 | 79.5 | 92.1 |
| `rook-42-0-1.cnf` | 297,899 | 25.1 | 94.28 | 1.89 | 49.81 | 17.53 | 1.21 | 14.52 | 13.3 | 20.8 |
| `Kakuro-easy-097-ext.xml.hg_4.cnf` | 16,847,303 | 19.8 | 3.96 | 5.87 | 0.67 | 1.10 | 2.04 | 0.54 | 3.4 | 9.7 |
| `cnf_mo_prop_10_14326_2.cnf_5.95000000.` (hw) | 506,581 | 19.3 | 1.32 | 1.05 | 1.26 | 0.37 | 0.58 | 0.64 | 18.5 | 33.2 |
| `cnf_mo_prop_7_9141_2.cnf_7.56000000.sa` (hw) | 507,004 | 16.0 | 1.22 | 0.90 | 1.36 | 0.33 | 0.46 | 0.71 | 17.9 | 34.8 |
| `cnf_mo_prop_11_15981_2.cnf_5.79000000.` (hw) | 506,780 | 15.5 | 1.27 | 0.91 | 1.40 | 0.33 | 0.48 | 0.68 | 16.9 | 32.2 |
| `test_v7_r17_vr5_c1_s25451.smt2-cvc4.cn` | 2,509,155 | 14.9 | 1.61 | 1.60 | 1.01 | 1.97 | 1.97 | 1.00 | 9.3 | 7.6 |
| `cnf_mo_prop_3_3311_2.cnf_9.30000000.sa` (hw) | 506,581 | 14.2 | 1.17 | 0.89 | 1.31 | 0.34 | 0.50 | 0.68 | 15.9 | 28.2 |
| `exam_flat_0.04_2018_3.cnf` | 1,994,905 | 12.9 | 7.63 | 6.07 | 1.26 | 1.44 | 1.66 | 0.86 | 2.1 | 7.8 |

- **The same root** wherever both arms finished; the rounds reached the cap on `rook-56` on the
  T4. `grs-64-128` passed the T4's 3,600 s per formula, and `oisc` (24.9M clauses) passed its
  cell's limit on both GPUs.
- **Against one CaDiCaL core:** faster on every formula the GPU finished (39 on the T4, 40 on
  the A100), by 26 times on the T4 and 56 times on the A100 (geometric means over the 34 with a
  CPU time). Where both CPU arms hit the cap, the fixpoint took 2.4 to 328 s.
- **Against the rounds, the T4:** 3.38 times as fast (geometric mean), and slower on 2:
  - `Kakuro-easy`, 0.67, as in §5;
  - `T105`, 0.96.

  The chains collapse as in §5:
  - `rook-56`: the rounds capped at 900 s, the fixpoint 7.4 s;
  - `1-ZC-1024`, 48 to 49 times; `rook-42`, 50; `1-ZC-512`, 15 to 26.

  All seven `mo_prop` win (1.26 to 1.96); three of them lost on the RTX 4080 in §5.
- **Against the rounds, the A100:** 1.95 times as fast, but slower on 15, 12 of them under 0.8:
  - five `mo_prop`, 0.64 to 0.71;
  - `f9idw`, 0.50; `Kakuro-easy`, 0.54;
  - `grs-64-64`, 0.69; `g2-T93`, 0.71; `T105`, 0.72; `grs-64-128`, 0.74;
  - `6s111`, 0.78.

  The other three are `exam_flat` (0.86), `openstacks` (0.94) and a sixth `mo_prop` (0.97).

  On the 15 hardware models the A100 ties the rounds (1.00) where the T4 wins 1.57 times and
  loses none.
- **Why the A100 loses:** a fold and a launch each wait for the device. A faster GPU shortens the
  probes, not those waits.
  - From the T4 to the A100, `mo_prop_3`'s rounds run 3.4 times as fast and its fixpoint 1.8
    times (205 folds, 326 launches); `f9idw`'s, 4.7 and 2.0.
  - A chase block's 2,048 literals fill all 1,280 rows of the T4 but 30% of the A100's 6,912.
  - §4 chose the counts on one laptop GPU. Open.
- **Wider cuts.** At 1 s or more of CPU (84 formulas):
  - the T4: 2.90 times the rounds, slower on 4;
  - the A100: 1.65 times, slower on 26;
  - against CaDiCaL: 15 times on the T4 and 28 on the A100. The core is faster on 3 formulas
    against the T4 and on none against the A100.

  On all 173:
  - the T4: 1.81 times the rounds, slower on 12;
  - the A100: 1.26 times, slower on 50;
  - against CaDiCaL: 6.8 times on the T4 and 12.5 on the A100. The core is faster on 12
    formulas against the T4 and on 8 against the A100:
    - the T4: five circuits and `ctl` formulas that take it 0.09 to 0.15 s, `constraints_25`
      (0.14 s), the three `constraints` formulas below, `REGRandom-K4-L3` and `Nb44T6` (few
      rows, issue 50, as in §5) and `rook-56-1-1` (1.8 s against 2.5);
    - the A100: four circuits at 0.06 to 0.15 s, the three `constraints` formulas and `mul7`
      (a tie at 0.51 s).

**The ring-0 fix.** Three formulas lost 10 to 14 times on both GPUs, and CaDiCaL takes under
1 s on them: `constraints_17_0.5`, `constraints_18_0.4` and `constraints_18_0.5`. They have 2,720
to 3,264 variables, and `constraints_18_0.5`'s clauses average 153 literals (680 at most).

- T4: 11.7 to 28.2 s against the rounds' 1.0 to 2.2.
- A100: 8.3 to 19.7 s against 0.8 to 1.8.
- The time was on the host: 27 to 62 s of user time per cell.

Ring 0 read each long clause once for every literal a fold had set false in it, which is
quadratic in the clause length. It now reads each clause once per fold. On the RTX 4080, for
`constraints_18_0.5`:

- the fixpoint went from 13.31 s to 1.64 s, against the rounds' 1.36 to 1.40 s;
- the probes, folds, chase, failed list and root are identical;
- of the rest, 1.35 s is nine launches of deep probes and 0.24 s is the host.

Data: `$GPAP_RESULTS/fixpoint_20261126/r2_ring0/`. The T4 and A100 numbers above predate the
fix. It changes no probe, and it saves host time only on formulas whose long clauses each lose
many literals in one fold.

## 7. Marks and kept states (2026-11-27)

> 2026-12-04: on a GPU whose kernel watchdog keeps launches short (the RTX 4080 under WSL),
> kept states keep little of the gain below since main's block rule; see §8.

§5 and §6 probe every free literal from the baseline, each with a propagation of its own. A
timing trace of the driver on the RTX 4080 (a throwaway build, `imp_spike/`) showed what a long
fixpoint pays for:

- **The sweeps**, where few literals fail. `6s281b35` is one pass and no fold. A few percent of
  the probes hold most of the work, and they repeat each other: on `oski15a08b00s` a quarter of
  the probes imply 11,600 literals each, and a literal is propagated 5,700 times over.
- **The launches**, where many small folds follow each other (§6's A100 losses): a chase launch
  waits one to five milliseconds for its deepest probe, whatever it holds.
- **The host's clause table** on `Kakuro-easy`: 0.76 s of its 1.7 s, built at the first fold.
  Open.

The first is what this section changes ([ENGINE.md](../ENGINE.md) §3). **Marks:** a probe that
ends without a conflict marks every literal on its trail, and a marked literal is answered
without a propagation until the next fold. **Kept states:** in a pass, a row keeps the state of
its last probe and sets the next literal on top of it; a conflict there, or a state that holds
the literal's negation, sends the row back to the baseline, where the probe is exact. Both are
in `_bcp_probe_kernel`. `GPAP_MARKS=0` is the arm without either ("plain": the queue kernel, as
in §5 and §6) and `GPAP_PACK=0` the arm with marks alone.

**When a launch keeps states** is measured in the call. A fixed rule did not hold across
formulas:

- by the share of probes that failed so far: on `6s111` a pass in which no literal fails takes
  29% longer with states kept;
- by the share of probes that conflicted on a kept state: `ak128` gains half again at 1.0%,
  `Kakuro-easy` loses at 0.4% to 0.7%;
- by the time of two launches: the second rides on the first one's marks.

So a test launch keeps a quarter of the rows at the baseline and lets the rest keep states, on
the one queue, and the launches after it keep states where a probe on a kept state walked under
nine tenths of the occurrence entries a probe from the baseline did. Over the formulas below the
entries walked followed the time. With states kept throughout, against marks alone:
`Kakuro-easy` 24% more entries and 38% more time, `f9idw` 11% and 9%, `bvsub` a quarter of the
entries and a third of the time (`marks_local/diag_local.jsonl`, `imp_spike/`).

**The RTX 4080**, 16 formulas, single runs (`scripts/s7_tables.py local`; the same root and the
same failed list on all):

| formula | clauses | rows | plain s | marks s | both s | plain/marks | plain/both |
|---|---|---|---|---|---|---|---|
| `hwmcc17miters-xits-iso-oski15a08b00s.s` | 4,368,063 | 772 | 18.23 | 14.35 | 14.26 | 1.27 | 1.28 |
| `grs-64-64.cnf` | 361,780 | 2784 | 15.08 | 14.79 | 14.62 | 1.02 | 1.03 |
| `T105.2.0.cnf` | 10,684,799 | 263 | 14.57 | 13.93 | 14.32 | 1.05 | 1.02 |
| `g2-ak128boothbg2msaig.cnf` | 1,715,262 | 2152 | 12.60 | 12.00 | 7.99 | 1.05 | 1.58 |
| `Nb44T6.cnf` | 6,737,280 | 472 | 8.63 | 8.78 | 1.91 | 0.98 | 4.51 |
| `bvsub_19952.smt2.cnf` | 1,616,038 | 1904 | 8.21 | 4.44 | 1.63 | 1.85 | 5.02 |
| `hwmcc12miters-xits-iso-6s111.sanitized` | 2,102,486 | 1616 | 3.84 | 3.49 | 3.58 | 1.10 | 1.07 |
| `f9idw.cnf` | 1,570,021 | 2347 | 2.05 | 2.05 | 2.09 | 1.00 | 0.98 |
| `sokoban-p20.sas.cr.33.cnf` | 1,423,778 | 2784 | 2.03 | 1.96 | 1.83 | 1.03 | 1.11 |
| `Kakuro-easy-097-ext.xml.hg_4.cnf` | 16,847,303 | 144 | 1.83 | 1.93 | 2.05 | 0.95 | 0.89 |
| `exam_flat_0.04_2018_3.cnf` | 1,994,905 | 1297 | 1.55 | 0.80 | 0.81 | 1.93 | 1.92 |
| `rook-42-0-1.cnf` | 297,899 | 2784 | 1.12 | 1.11 | 1.07 | 1.01 | 1.05 |
| `goldcrest-and-9.cnf` | 1,133,240 | 2784 | 1.05 | 0.92 | 0.95 | 1.14 | 1.10 |
| `cnf_mo_prop_4_5236_2.cnf_43.96000000.s` | 797,663 | 2784 | 0.86 | 0.83 | 0.81 | 1.03 | 1.06 |
| `cnf_mo_prop_3_3311_2.cnf_9.30000000.sa` | 506,581 | 2784 | 0.53 | 0.53 | 0.54 | 0.98 | 0.97 |
| `1-ZC-512-K-65.sanitized.cnf` | 1,112,502 | 2784 | 0.51 | 0.50 | 0.50 | 1.03 | 1.02 |

Marks alone are 1.12 times as fast (geometric mean) and never clearly slower; with kept states
1.35 times, and 1.91 times over the six that take 5 s or more. `Kakuro-easy` moves by a fifth of
a second from run to run with its clause table.

**A Colab T4**, the 39 formulas of §6 where CaDiCaL takes 10 s or more and the T4 finished, on
the prototype (the same kernel logic; states kept by the failed-share rule above; single runs,
`imp_t4/`, `scripts/s7_tables.py t4`). The same root on all 39. Total 844 s plain, 689 s with
marks, 659 s with both. Over the 16 that take 5 s or more: marks 1.20 times, both 1.32 times,
none under 0.97 with both. The seven largest, and the two that gain most:

| formula | clauses | rows | plain s | marks s | both s | plain/marks | plain/both |
|---|---|---|---|---|---|---|---|
| `hwmcc17miters-xits-iso-6s281b35.saniti` | 7,214,185 | 390 | 345.15 | 241.95 | 236.52 | 1.43 | 1.46 |
| `hwmcc17miters-xits-iso-oski15a08b00s.s` | 4,368,063 | 1074 | 73.12 | 59.99 | 60.50 | 1.22 | 1.21 |
| `hwmcc17miters-xits-iso-oski15a08b08s.s` | 4,369,241 | 1074 | 73.06 | 60.06 | 60.55 | 1.22 | 1.21 |
| `grs-64-64.cnf` | 361,780 | 1280 | 59.92 | 59.20 | 58.00 | 1.01 | 1.03 |
| `T105.2.0.cnf` | 10,684,799 | 374 | 44.94 | 43.29 | 43.39 | 1.04 | 1.04 |
| `g2-ak128boothbg2msaig.cnf` | 1,715,262 | 1280 | 43.44 | 46.09 | 31.38 | 0.94 | 1.38 |
| `bmc_QICE_snp_vld_30.cnf` | 19,013,082 | 202 | 35.96 | 31.32 | 31.21 | 1.15 | 1.15 |
| `bvsub_19952.smt2.cnf` | 1,616,038 | 1280 | 29.07 | 13.32 | 3.85 | 2.18 | 7.56 |
| `exam_flat_0.04_2018_3.cnf` | 1,994,905 | 1280 | 6.20 | 1.67 | 1.83 | 3.70 | 3.39 |

**An Athena A100**, §6's 173 formulas, the build, best of 3 with the three arms interleaved in
one process (one run each where a run passes a minute; `dev` profile, shared nodes;
`marks_a100/`, `scripts/s7_tables.py a100`). The same root and the same failed list on the 172
that finish (`oisc` is cut by the deadline in every arm). Total 432 s plain, 401 s with marks,
386 s with both. The 26 that take 1 s or more:

| formula | clauses | rows | plain s | marks s | both s | plain/marks | plain/both |
|---|---|---|---|---|---|---|---|
| `grs-64-128.cnf` | 924,894 | 6912 | 199.28 | 200.62 | 189.12 | 0.99 | 1.05 |
| `hwmcc17miters-xits-iso-6s281b35.saniti` | 7,214,185 | 1128 | 105.18 | 74.14 | 71.33 | 1.42 | 1.47 |
| `grs-64-64.cnf` | 361,780 | 6912 | 13.21 | 13.31 | 13.28 | 0.99 | 0.99 |
| `bmc_QICE_snp_vld_30.cnf` | 19,013,082 | 597 | 12.51 | 11.83 | 11.86 | 1.06 | 1.05 |
| `T105.2.0.cnf` | 10,684,799 | 1087 | 10.19 | 10.34 | 10.86 | 0.99 | 0.94 |
| `g2-T93.2.1.cnf` | 11,882,170 | 970 | 9.17 | 9.63 | 9.85 | 0.95 | 0.93 |
| `hwmcc17miters-xits-iso-oski15a08b00s.s` | 4,368,063 | 3096 | 8.16 | 6.78 | 6.87 | 1.20 | 1.19 |
| `hwmcc17miters-xits-iso-oski15a08b08s.s` | 4,369,241 | 3095 | 8.15 | 6.92 | 6.96 | 1.18 | 1.17 |
| `64_25.sanitized.cnf` | 13,064,746 | 1088 | 5.56 | 5.63 | 5.87 | 0.99 | 0.95 |
| `bvsub_19952.smt2.cnf` | 1,616,038 | 6912 | 4.68 | 2.71 | 1.66 | 1.73 | 2.81 |
| `g2-ak128boothbg2msaig.cnf` | 1,715,262 | 6912 | 4.52 | 4.66 | 3.54 | 0.97 | 1.28 |
| `rook-56-0-0.cnf` | 705,257 | 6912 | 4.46 | 4.55 | 4.57 | 0.98 | 0.98 |
| `Nb44T6.cnf` | 6,737,280 | 1900 | 2.58 | 2.90 | 2.72 | 0.89 | 0.95 |
| `hwmcc12miters-xits-iso-6s111.sanitized` | 2,102,486 | 6452 | 2.44 | 3.00 | 2.84 | 0.81 | 0.86 |
| `1-ZC-1024-K-116.sanitized.cnf` | 6,604,136 | 6912 | 2.39 | 2.39 | 2.35 | 1.00 | 1.01 |
| `1-ZC-1024-K-117.sanitized.cnf` | 6,702,242 | 6912 | 2.38 | 2.36 | 2.33 | 1.01 | 1.02 |
| `constraints_18_0.5_2.sanitized.cnf` | 175,034 | 5290 | 2.23 | 2.20 | 2.21 | 1.01 | 1.01 |
| `f9idw.cnf` | 1,570,021 | 6912 | 1.84 | 2.09 | 2.15 | 0.88 | 0.86 |
| `constraints_18_0.4_2.sanitized.cnf` | 126,414 | 5290 | 1.73 | 1.72 | 1.73 | 1.01 | 1.00 |
| `Kakuro-easy-097-ext.xml.hg_4.cnf` | 16,847,303 | 598 | 1.69 | 1.90 | 1.90 | 0.89 | 0.89 |
| `test_v7_r17_vr5_c1_s25451.smt2-cvc4.cn` | 2,509,155 | 4690 | 1.46 | 1.48 | 1.54 | 0.98 | 0.94 |
| `REGRandom-K4-L3-Seed40.sanitized.cnf` | 13,231,616 | 901 | 1.45 | 1.54 | 1.56 | 0.94 | 0.93 |
| `rook-56-1-1.cnf` | 705,369 | 6912 | 1.33 | 1.30 | 1.29 | 1.02 | 1.03 |
| `sokoban-p20.sas.cr.33.cnf` | 1,423,778 | 6912 | 1.29 | 1.20 | 1.20 | 1.08 | 1.08 |
| `rook-42-0-1.cnf` | 297,899 | 6912 | 1.22 | 1.24 | 1.24 | 0.98 | 0.98 |
| `exam_flat_0.04_2018_3.cnf` | 1,994,905 | 5183 | 1.19 | 1.03 | 0.70 | 1.15 | 1.70 |

- **The long ones gain:** `6s281b35` 1.47 times, the two `oski` 1.2, `bvsub` 2.8.
- **Under a second nothing can be read** on these nodes: five runs of one arm on a fresh engine
  spread over a factor of two to four (`mul7`, plain: 0.09 to 0.37 s; `marks_a100/diag.jsonl`),
  in every arm alike.
- **Open:** `6s111` reads 0.80 to 0.88 here and in three other runs of this comparison, and
  level in the five-run check (plain 2.47 to 3.09 s, marks 2.47 to 2.54 s). With both,
  `f9idw`, `Kakuro-easy` and the two `T` formulas read 0.86 to 0.94.
- **Eligibility.** This run let a launch keep states from 16 probes a row. `Nb44T6` then tests
  at 17 a row, where no state has grown, and keeps none: 0.95, against 1.84 at a floor of 64.
  At 64 the A100's 6,912 rows leave `bvsub` and `ak128` one eligible launch, the test itself:
  1.69 and 1.01. The floor is 32: a row's budget doubles from one, so about that many probes
  pass before a state takes sixteen. Checked on 11 of the formulas
  (`marks_a100/ab_final_check.jsonl`): `bvsub` 2.72, `ak128` 1.34, `Nb44T6` 1.62, `6s281b35`
  1.48.

**What lost**, each measured on the RTX 4080 (`imp_spike/`):

- **A static order, deepest first** (most binary-implied descendants first): more passes
  (`sokoban` 3 to 5), no time saved.
- **Long clauses that are binary at the current root, in the walk back:** `grs-64-64` 14.7 s to
  41.8 s. The walk's blocks fill with deep probes.
- **Ring 0 and the walk in one block after four ring-0 blocks without a failure:** `grs-64-64`
  gains 12%; `sokoban` loses a quarter and `T105` a seventh.
- **No chase after a fold of more than 4,096 literals**, measured only together with the
  last: `Kakuro-easy` 2.2 times as fast, since its one fold then builds no clause table.

**What the tests cannot see.** Nine mutants of the kernel and its launch were run against the
suite (`marks_local/mutants.py`); eight fail it. Leaving the marks out of the call's sizing
does not: the readout slice every sizing keeps holds them, as it holds a fold's units.

**CaDiCaL already marks.** Every literal its probing assigns on the probe's decision level
records how many units were fixed at the time (`propfixed`, `probe.cpp`, CaDiCaL 3.0.1), and a
literal is not probed again until another unit is fixed. §6's `probe_all` arm keeps that (its
patch changes only which literals are scheduled), so §6's CPU arm already had what marks give
the GPU.

## 8. After main's block rule (2026-12-04)

> 2026-12-05, the review of PR 97: near a deadline the call used to stop growing its blocks,
> which moved folds, so a call that still reached the fixpoint could report a shorter failed
> list (the same root). Blocks now always grow; a block that would not fit before the deadline,
> at the last block's pace, runs in launches no larger than the last one, the deadline checked
> between them, and one it passes cuts the call there
> (`test_a_deadline_that_does_not_cut_the_call_moves_no_fold`). A call far from its deadline
> runs as below.

Main gained the queue's block rule ([PROBE_QUEUE_FINDINGS.md](PROBE_QUEUE_FINDINGS.md) §13):
a call with no budget, on a device whose long kernels no watchdog kills, launches all the sets
one launch may take; otherwise launches follow the clock and stay near 50 ms. Rebased onto it
(main `5888426`), a block runs in one launch, or, where a watchdog bounds the call, in the
clock's launches, none of them folding, so no verdict moves. A budget is checked between
blocks and sizes no launch: sized by it, launches only multiplied while the deadline still
waited for the block (`test_a_budget_splits_no_block`). Data: `rebase_a100/`, `rebase_local/`,
`scripts/rebase_compare.py`; harness `scripts/ab_marks.py` (plain / marks / both, best of 3).

- **Athena A100, no watchdog**, §6's 173 formulas against §7's build: the failed list and the
  root are the same on every formula and arm that finishes (`oisc` is cut by its deadline in
  every arm, before and after), and the times are level. Over the 172 that finish: plain
  432.2 s before and 432.0 s after, marks 401.3 and 403.8 s, both 385.6 and 380.1 s; per
  formula 0.98 to 1.01 over those of a second or more. `test_v7` reads 0.70 with marks and 0.73
  with both, `exam_flat` 0.85 with marks, formulas of one to two seconds on which earlier
  builds spread as far. The engine tests pass there.
- **RTX 4080 under WSL, which reports a watchdog**, §7's 16 formulas, the clock's launches
  against a block a launch (`GPAP_QUEUE_WATCHDOG=0`, what the branch ran before): the same
  results; plain 0.98 and marks 0.99 (geometric means over the formulas of a second or more);
  kept states 0.82, 109.0 s to 128.5 s in all: `Nb44T6` 0.28, `bvsub` 0.72, `T105` 0.72,
  `ak128` 0.76. A launch keeps states only where a row takes 32 of its probes (§7,
  "Eligibility"), and the clock's launches rarely hold that many. Open: a stop inside the kernel
  (issue 94) would let such a device take long launches again (2026-12-06: it does where the
  device has a clock, a block a launch in slices. On this 4080, kept states ran 1.02 times the
  clock's rule in 0.25 s slices and 1.19 in 1 s slices, the default since: `Nb44T6` 2.42 s
  against 8.75 s, as fast as a block a launch; `ak128` needs 2 s slices.
  [PROBE_QUEUE_FINDINGS.md](PROBE_QUEUE_FINDINGS.md) §14).

## 9. On OpenCL: the fold on the queue (2026-12-04)

> 2026-12-05: the probe kernel is in `bcp.cl` too, so OpenCL's probes mark and keep states
> (§10). What follows measured its plain queued jobs, which `GPAP_MARKS=0` still runs; §10
> measures them against the chunks on an A100 too.

The `rebase` kernel is now in `bcp.cl` (`gpap_rebase`: the queue's restore run with the fold's
trail, a work group of 32 a row, across row pieces where the plug splits the rows), so OpenCL
folds in place on the queue's rows as CUDA does. It has no probe kernel yet: its probes are
plain queued jobs, a literal a job, without marks or kept states. Before, OpenCL ran the
fixpoint in chunks: a reset and a CLEAN launch per chunk of a block, and `gpap_assume_units` per
fold. `GPAP_QUEUE=0` still runs that path, which is the arm it is compared with here. Harness
`scripts/ab_ocl.py` (OpenCL on the queue, OpenCL in chunks and CUDA, interleaved in one process,
best of 3) and `scripts/ocl_compare.py`; data `ocl_local/`.

- **RTX 4080 under WSL, through PoCL 7.2's CUDA driver**, §7's 16 formulas, each device's
  watchdog as it reports it: the failed list and the root are the same on all 16 in the three
  arms. On the queue OpenCL takes 186 s in all against 824 s in chunks, 3.14 times as fast
  (geometric mean; from 1.08 on `sokoban-p20` to 9.8 on `exam_flat`). The gap is widest where a
  block takes many chunks: `T105` ran 1,057 queued launches against 98,276 in chunks. Against
  CUDA without marks or kept states (§8's `rebase_local/ab_wd1.jsonl`: the same queued jobs)
  OpenCL on the queue takes 1.20 times as long (1.03 to 1.45). Against CUDA as it ships it
  takes 1.13 to 1.50 times as long, except on `bvsub` (4.5) and `exam_flat` (2.7), where CUDA's
  marks and kept states pay: porting the probe kernel would close that.

## 10. On OpenCL: marks and kept states (2026-12-05)

The probe kernel is in `bcp.cl` too (`gpap_probe_*`, scalar and WAVE), so OpenCL's fixpoint
marks and keeps states as CUDA's does (§7), by the same budget rule. Its marks are atomics where
Triton's are plain loads and stores: rows race for them by design, and Oclgrind's race check
reported a plain access that races (741 events on a test of two rows) and reports nothing with
atomics. The atomics did not move the times below: 114.1 s in all with plain accesses, 114.3 s
with atomics. Harness `scripts/ab_ocl2.py` (OpenCL with the probe kernel, its plain queued jobs
under `GPAP_MARKS=0`, its chunks under `GPAP_QUEUE=0`, and CUDA with and without marks,
interleaved in one process, best of 3; a run picks its arms) and `scripts/ocl_probe_compare.py`;
data `ocl_probe_local/ab_final.jsonl` (`ab.jsonl` is the build with plain accesses) and
`ocl_probe_a100/` (the rows, and the cells that ran the tests).

- **RTX 4080 under WSL, through PoCL 7.2's CUDA driver**, §7's 16 formulas, full blocks on both
  backends (`GPAP_QUEUE_WATCHDOG=0`, as on a device without a watchdog; §8 says what a watchdog
  costs kept states): the failed list and the root are the same on all 16 in the four arms. The
  probe kernel makes OpenCL 1.39 times as fast as its plain queued jobs (geometric mean; 155.8 s
  to 114.3 s in all; from 0.89 on `Kakuro-easy`, a formula of two seconds whose plain arm moved
  by 12% between two runs, to 5.8 on `bvsub`), as it makes CUDA 1.42 times as fast. OpenCL now
  takes 1.15 times CUDA's time (0.95 to 1.34): `bvsub` 0.96 and `exam_flat` 1.17, which §9 read
  at 4.5 and 2.7.
- **Athena A100 through NVIDIA's OpenCL, no watchdog**, §6's 173 formulas with §8's 600 s
  deadline, full blocks on both backends (a launch a block, as many on each): the failed list
  and the root are the same in every arm that finishes, on the 172 formulas that finish (`oisc`
  reaches the deadline in every arm, as in §8). Over the 28 of a second or more on CUDA, the
  probe kernel makes OpenCL 1.21 times as fast as its plain queued jobs (geometric mean; 0.95 on
  `rook-56-0-0` to 3.16 on `bvsub`; 514.2 s to 435.8 s over the 172). OpenCL then takes 1.02
  times CUDA's time (0.66 to 1.81), where its plain jobs take 1.23 times. Its slowest are the
  longest formulas, where it runs fewer rows and its plain jobs lag as much (`bmc_QICE` 1.81
  with 487 rows against 591, `T105` 1.26 with 883 against 1,075); its fastest are `spg_200_316`
  and `exam_flat` (0.66 and 0.68), formulas of one to two seconds on which §8 read CUDA's marks
  and kept states at 0.64 and 0.98. In all, 435.8 s against CUDA's 389.7 s. On the queue the
  plain jobs are 3.39 times as fast as the chunks (over the 170 formulas both finish; 3.55 over
  the 26 of a second or more, up to 24 on `64_25`), and the chunks miss the deadline on
  `6s281b35` and `bmc_QICE`, which the queue finishes in 137 s and 23 s. The engine tests pass
  there on both backends and across row pieces.
- **PoCL's CPU driver (the CI's device), the laptop's CPU**, before the fix below, on the hub
  formula `test_kept_states_propagate_what_probes_share_once` had then (40,000 roots, a cone of
  50): the scalar kernel kept no state at 32 or 64 rows (the same literals set with
  `GPAP_PACK=0`), 1.23 times fewer at 128 and 10.3 at 256; WAVE 4.1 to 4.5 at every count. PoCL
  runs a work group's items one after another, and the plug's scalar kernels take 64 rows a
  group, so the first rows, the test launch's control, took every job and the test never
  compared. A test where one side ran no probe now keeps states (`cpp/src/fixpoint.cpp`): 1.8
  times fewer at 32 rows on that hub, where one row taking every job alternates a root and its
  negation, so the test's hub gained a literal whose probe marks the negations (4.3 times).
