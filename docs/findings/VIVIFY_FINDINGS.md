# Vivification on the GPU

> **Reader:** contributors and researchers — where `gpap_vivify`'s time goes, what made it
> faster, what did not, how much it shortens and how fast it is against one CPU core. A dated
> research log, not a user guide.
>
> **Status:** built on CUDA and OpenCL (GitHub issue 106); measured on CUDA. Measured on clauses
> alone, never with a solver: how a solver gains from the shortened clauses is outside this file.
> **Measured:** 2026-12-07 on a laptop's RTX 4080 (12 GB, WSL2) and an Athena A100 (40 GB), on
> branch `gpu-viv` over main `d25979b`. Inputs: 14 formulas (§1 to §4) and 33 (§5), each with the
> clauses one CaDiCaL run learned, recorded per epoch; the formula is the CNF, the units learned
> before the base epoch and the clauses of at most 8 literals learned before it; the clauses to
> shorten are the next ones of 2 to 60 literals, in the order learned.
> **Rule lives in:** `cpp/include/gpap/gpap.h` (`gpap_vivify`), `cpp/src/check.cpp`
> (`vivify_on_queue`: the order, the budget), `cpp/src/engine.cpp` (`QueuedCall::launch_vivify`),
> `cpp/kernels/bcp.py` (`_bcp_vivify_kernel`, `_bcp_vivify_win_kernel`,
> `_bcp_vivify_prefix_kernel`) and `cpp/kernels/bcp.cl`, which follows it.
> **Gated by:** `tests/engine/test_vivify.py` (both backends, both modes),
> `tests/engine/test_opencl_backend.py` (CUDA against OpenCL), `tests/engine/test_opencl_pieces.py`.

The queue it runs on is in [ENGINE.md](../ENGINE.md) §6b. Data, drivers and logs:
`$GPAP_RESULTS/vivk_20261207/`.

## 1. Where a call's time goes (2026-12-07)

- **The kernel is the call.** Nsight Systems on three formulas, an A100: the vivify kernel is
  95% to 99.7% of a call's GPU time; copies and the rows' reset take under 0.3 ms.
- **Inside the windowed kernel** (clock counters in a throwaway build, the RTX 4080, 14
  formulas, 8,000 clauses a call): propagating the tests 31% to 68% (about 46%), restoring a
  row after a test 11% to 34% (about 26%), the windows' bases 11% to 42% (about 23%: the base's
  propagation, its copy to the work row, both rows back to the root), the rest 2% (seeding,
  flags, loops).
- **Why:** about two thirds of the tests keep their literal, and such a test propagates to a
  fixpoint without a conflict, about 950 literals at 9 occurrence entries each, then undoes it.
  A test that removes a literal stops at its conflict.
- **Calls too small for the device.** On the A100, microseconds a clause: 101 at 500 clauses a
  call, 39 at 2,000, 18.5 at 8,000, 13.3 at 32,000. The RTX 4080 is full from 2,000.

## 2. Longest first, and each clause over its own literals (2026-12-07)

Each against the port (`c2e5a07`), `kbench.py --speed`, the 14 formulas; the flags are
identical on every formula for every build:

| | the walk, 8,000 clauses | 32,000 | clauses of 17-60 literals |
|---|---|---|---|
| A100 | 1.10x | 1.09x | 1.17x |
| RTX 4080 | 1.05x | 0.98x | 0.98x |

Nearly all of the A100's gain is the order: a clause's tests run one after another on one
row, so a launch ends no sooner than its longest clause, which ran last when the clauses were
sorted shortest first. Looping each clause over its own literals instead of the batch's widest
adds nothing measurable: seeding and loops are 2% of the time (§1).

## 3. The window (2026-12-07)

The walk at windows 2 to 64, the RTX 4080, the 14 formulas, 8,000 clauses: 4 and 8 are equal
and fastest; 2 is 0.55x to 0.96x of 8, 16 is 0.68x to 0.97x, 64 is 0.38x to 0.87x. The flags
are identical at every window. A smaller window propagates more bases, a larger one seeds more
literals in each test. The default is 8.

## 4. The prefix rule first, then the walk: lost (2026-12-07)

The prefix rule shortens each clause in one propagation, then the walk runs on what it kept (two
calls). The RTX 4080, the 14 formulas: the literals removed are the walk's (1.007x) and the two
calls are 5% slower than the walk alone (its time over theirs, geometric mean: 0.95). The prefix
rule removes the literals whose tests conflict at once, which cost the walk little; the cost is
the tests that keep their literal.

## 5. Against one core, how much it shortens, and what testing buys (2026-12-07)

Athena, profile `final`: an A100 and 15 cores of an AMD EPYC 7742 node to itself. 33 formulas
(4.5k to 1.55M clauses), up to 32,000 clauses each. The one-core tool, `vivcpu` (watched
literals, `$GPAP_RESULTS/viv_20261128/scripts/vivcpu.cpp`), ran on one core of the same node on
the same formula and clauses: its `dc` mode (divide and conquer, its fastest) gives the walk's
clauses and its `classic` mode the prefix rule's. They were identical line for line to the
GPU's on all 33 formulas, for both. Times: the core's clause loop and the GPU's call, the
formula's loading excluded on both. Geometric means unless said; tables by formula in
`$GPAP_RESULTS/vivk_20261207/final/` (`final_table.py records.jsonl`).

**Speed: one core's time over the A100's.**

| clauses a call | 2,000 | 8,000 | 32,000 |
|---|---|---|---|
| the walk (window 8) | 7.8x | 17.2x | 24.5x (4.4x to 94x) |
| the prefix rule | | 27x | 32x |

The lowest are formulas whose literals occur in many clauses (20002310, 62 occurrence entries
a literal set: 4.4x; 0062dc10 6.0x): the GPU's counters visit every clause that holds the
literal, the core's watches two literals a clause.

**How much it shortens** (medians over the 33): the walk removes 23.8% of the literals (2.5% to
52%) and shortens 77% of the clauses; the prefix rule 9.4% and 55%.

**What the testing buys.**
- The prefix rule finds 34% of the walk's removals in 12% of its time.
- By length (4,000 clauses a class): clauses of 2-8 literals lose 13% of their literals, at
  5.5 microseconds a literal removed; 9-16, 22% at 4.1; 17-60, 32% at 2.5. The long clauses are
  the cheapest per literal removed.
- Under a budget, longest first: half the full time removes 66% of what the full walk removes
  (29% of the clauses walked), a quarter 39%, a tenth 25%. A tenth takes a third of the full
  time: the call's fixed costs and its first launch.
- A walk stopped after the first T positions of each clause removes in proportion to its tests
  (exact, from the flags: 8 positions, 44% of the tests and 39% of the removals; 16, 70% and
  66%). No position holds the removals.
