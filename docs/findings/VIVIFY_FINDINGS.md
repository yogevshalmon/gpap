# Vivification on the GPU

> **Reader:** contributors and researchers — where `gpap_vivify`'s time goes, what made it
> faster, what did not, how much it shortens, how fast it is against one CPU core, and which
> rule and formula to choose (§9). A dated research log, not a user guide.
>
> **Status:** built on CUDA and OpenCL (GitHub issue 106), measured on both. Measured on clauses
> alone, never with a solver: how a solver gains from the shortened clauses is outside this
> file, and issue 109 lists what else is not measured.
> **Measured:** 2026-12-07 on a laptop's RTX 4080 (12 GB, WSL2) and an Athena A100 (40 GB), on
> branch `gpu-viv` over main `d25979b` (§5 at `9792408`); §6 to §9 on 2026-12-08, an Athena A100
> (NVIDIA's driver 595.71.05) and one core of its AMD EPYC 7742, at `gpu-viv` `9b00512`; §10 on
> 2026-12-23, an Athena A100, one core of its AMD EPYC 7742 and one of an Intel Gold 6230, at main
> `993082b`, §11 on 2026-12-24, an Athena A100 at `41ef2b8`, and §12 that day, the same card, at
> `2ccec53`, the first commit of pull request 136, on their own inputs; §13 on 2026-12-30, the
> laptop's RTX 4080 and an Athena A100, on its own inputs. Inputs of §1 to §9:
> 14 formulas (§1 to §4) and 33 (§5 on), each with the clauses one CaDiCaL run learned, recorded
> per epoch; the formula is the CNF, the units learned before the base epoch and the clauses of
> at most 8 literals learned before it; the clauses to shorten are the next ones of 2 to 60
> literals, in the order learned. The base epoch is the recording's second on all 33: the
> start of a run (§8 follows each recording to its end).
> **Rule lives in:** `cpp/include/gpap/gpap.h` (`gpap_vivify`), `cpp/src/check.cpp`
> (`vivify_on_queue`: the order, the budget), `cpp/src/engine.cpp` (`QueuedCall::launch_vivify`),
> `cpp/kernels/bcp.py` (`_bcp_vivify_kernel`, `_bcp_vivify_win_kernel`,
> `_bcp_vivify_prefix_kernel`) and `cpp/kernels/bcp.cl`, which follows it; §12's in
> `cpp/src/splice.cpp`.
> **Gated by:** `tests/engine/test_vivify.py` (both backends, both modes),
> `tests/engine/test_opencl_backend.py` (CUDA against OpenCL), `tests/engine/test_opencl_pieces.py`;
> §12 by `tests/engine/test_splice.py`.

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
literals in each test. The default is 8. A clause no longer than the window has no base: §13.

## 4. The prefix rule first, then the walk: lost (2026-12-07)

The prefix rule shortens each clause in one propagation, then the walk runs on what it kept (two
calls). The RTX 4080, the 14 formulas: the literals removed are the walk's (1.007x) and the two
calls are 5% slower than the walk alone (its time over theirs, geometric mean: 0.95). The prefix
rule removes the literals whose tests conflict at once, which cost the walk little; the cost is
the tests that keep their literal.

## 5. Against one core, how much it shortens, and what testing buys (2026-12-07)

*2026-12-08: the core here runs our own tool, which is twice as slow as CaDiCaL's own
vivification (§7); §8 and §9 measure against CaDiCaL.*

Athena, profile `final`: an A100 and 15 cores of an AMD EPYC 7742 node. 33 formulas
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

The lowest are the formulas with the most occurrence entries a literal set (20002310, 62:
4.4x; 0062dc10 6.0x).

**How much it shortens** (medians over the 33): the walk removes 23.8% of the literals (2.5% to
52%) and shortens 77% of the clauses; the prefix rule 9.4% and 55%.

**What the testing buys.**
- The prefix rule finds 34% of the walk's removals in 12% of its time.
- By length (4,000 clauses a class): clauses of 2-8 literals lose 13% of their literals, at
  5.5 microseconds a literal removed; 9-16, 22% at 4.1; 17-60, 32% at 2.5. The long clauses are
  the cheapest per literal removed.
- Under a budget, longest first: half the full time removes 66% of what the full walk removes
  (29% of the clauses walked), a quarter 39%, a tenth 25%. A tenth takes a third of the full
  time: a row finishes the clause it holds, so a cut call ends after its first round, the
  longest clauses (2,160 to 2,700 walked on 25 of the 27 formulas whose walk takes over 50 ms),
  and never before
  its start-up (5 to 12 ms); issue 108.
- A walk stopped after the first T positions of each clause removes in proportion to its tests
  (exact, from the flags: 8 positions, 44% of the tests and 39% of the removals; 16, 70% and
  66%). No position holds the removals.

## 6. OpenCL against Triton (2026-12-08)

Athena, profile `final`: the 33 formulas of §5, each in one cell on one A100, both backends,
alternating which runs first (NVIDIA's OpenCL 3.0 driver). Data: `$GPAP_RESULTS/vivk_20261207/ocl/`.

- **Same clauses.** OpenCL's shortened clauses are Triton's on all 33, for the walk and the
  prefix rule.
- **Speed.** OpenCL's time over Triton's, geometric mean: 1.07 at 2,000 clauses a call, 1.10 at
  8,000, 1.14 at 32,000 (0.88 to 1.35); the prefix rule 1.01. Which ran first changed nothing.
  OpenCL ran 4,096 rows, Triton 6,912 (6,369 on the largest formula). Against §5's core, 21.6x
  at 32,000 (Triton 24.7x here, its times 0.99 of §5's in geometric mean).
- **The builds that stop.** NVIDIA's driver gives the plug its clock (1 GHz), so the vivify
  kernels' stopping builds ran for the first time, and every vivify test passed, none skipped.
  Under a tenth of the full time a call took 27% of it (median), Triton's 32%.

## 7. Against CaDiCaL's own vivification, 32,000 clauses a call (2026-12-08)

CaDiCaL 3.0.1's vivify routine on one EPYC 7742 core, on §5's formulas and clauses: the clauses
added as learned clauses of tier three, one call with no effort limit and no schedule cap, tiers
one and two and the formula's own clauses switched off, the rest at its defaults. It tried every
clause it vivifies (all but binary ones, a median 221 of 32,000). So CaDiCaL propagates over the
formula and the 32,000 clauses, as it does in a solver; there its defaults also cap vivification
at 50 per mille of the search's effort, a tenth of it for tier three, and at 5,000 clauses a tier
a round. Data: `$GPAP_RESULTS/vivk_20261207/cadviv/` (`xtab/` compares clause by clause).

- **Speed.** CaDiCaL's seconds over the walk's, the walk on §5's formula: 12.6x (1.6x to 93x);
  over the prefix rule's, 104x. With the 32,000 clauses in the walk's formula too: 2.0x (median
  1.6x; CaDiCaL faster on 9 of 33; 1.4x without the four formulas where CaDiCaL propagates
  deepest). §5's one-core tool takes 2.0 times CaDiCaL's time, but it does the walk's exact work
  and sets 7.6 times as many literals: §5's ratios compare equal work, these compare two
  methods.
- **What each returns.** CaDiCaL deletes a median 30.7% of the clauses: 13.5% another clause
  subsumes, 10.8% the rest implies. gpap deletes none, and with the clauses in its formula a
  fifth of its results are copies of another. On the clauses CaDiCaL keeps, CaDiCaL leaves 75.0%
  of the literals and that walk 65.0% (fewer on 33 of 33). After one cleanup of both outputs (a
  result that contains another result or a formula clause is dropped) that walk leaves 44.7% of
  all the literals, CaDiCaL 49.3% (the walk fewer on 28 of 33).
- **Sizes decide the second ratio.** The clauses have 9.6 to 37.5 literals (median 17.1), the
  formulas' own 2.1 to 4.1, so loading them multiplies the formula's literal total by 1.1 to 35
  (median 3.7) and the walk's time by 6.3 (correlation of the two logarithms 0.84; over twice
  the growth on 10 formulas). Where the total grows under 1.5 times (8 formulas, median 436,000
  clauses) the ratio is 6.4x; from 1.5 to 5 times (12), 1.5x; over 5 times (13, median 16,500
  clauses), 1.3x.
- **Timing.** The walk's time is its best of 3 calls on a loaded engine, CaDiCaL's one run: with
  the walk's first call and its rows' allocation 12.6x is 11.0x. CaDiCaL's call includes its
  pass over the whole formula, 1% to 7% of its time on the five formulas where that is largest
  (a laptop core). Loading the clauses into the engine is in neither ratio.

## 8. Rounds of 8,000 clauses, as a run goes on (2026-12-08)

Each of the 33 recordings cut into rounds of 8,000 clauses (185 rounds, 1 to 10 a formula). A
round's formula is §5's plus the earlier rounds' clauses of at most 8 literals, as learned: a
median 1,937 such clauses in the first round, 12,789 in the last. The walk, then CaDiCaL as in
§7, on the same files. The recordings end at 50,000 to 90,000 learned clauses; later is not
measured. Data: `$GPAP_RESULTS/vivk_20261207/prog/`.

- **Speed.** CaDiCaL's seconds over the walk's: 6.9x in the first round, 4.6x in the last, 5.5x
  over all (CaDiCaL faster in 4 of 185). From first to last the formula's literal total grows
  1.37x, CaDiCaL's time 1.37x, the walk's 1.9x. Where the kept clauses grow the total by over a
  half (12 formulas, median 14,000 clauses) the ratio goes from 10.7x to 5.2x; by under a tenth
  (12, median 339,000 clauses), from 4.3x to 4.0x. With the round in the walk's formula: 2.7x.
- **Call size.** The same first 8,000 clauses give 6.8x here and 12.6x in §7's call of 32,000:
  the walk costs 10.4 microseconds a clause against 7.7, CaDiCaL 70 against 97.
- **Strength.** On the clauses CaDiCaL keeps the walk leaves 66.0% of the literals, CaDiCaL
  76.3% (the walk fewer in 166 of 185 rounds).
- **A caller that drops contained clauses first** (12.5% of a round, median) saves both sides
  about the same (the walk's time 0.83x, CaDiCaL's 0.87x; 5.8x). CaDiCaL then still deletes
  18.6% of the clauses as implied, and of the round's literals the walk leaves 52.6%, CaDiCaL
  54.9% (58.1% against 53.7% in the first round).

## 9. Which rule, which formula, which call (2026-12-08)

The first and the last round of §8 (65 rounds), every setting timed 3 times (medians; the flags
equal over the repeats in all 2,701 timed settings, and the walk's equal to §8's in all 65
rounds). "Left" is the share of the round's literals left after §7's cleanup: the cleanup alone
leaves 87.8%, CaDiCaL 53.8%. "Twice" is the prefix rule called again on its own result, each
clause's literals reversed. Data: `$GPAP_RESULTS/vivk_20261207/opts/` (`report.md`).

| on §8's formula | microseconds a clause | CaDiCaL's time over its | left |
|---|---|---|---|
| the prefix rule | 1.7 | 51x | 76.1% |
| the prefix rule twice | 3.3 | 27x | 69.8% |
| the walk | 15.4 | 5.7x | 56.9% |

- **The formula's learned clauses, by length** (the walk, last round; time against "at most
  8"): none 0.43 and 58.9% left; at most 2 literals (a median 348 clauses) 0.46 and 56.8%; 4
  (3,053) 0.57 and 52.0%; 8 (12,789) 1.00 and 50.1%; 16 (24,962) 1.98 and 48.5%; all, to 60
  (36,677), 4.32 and 48.3%. In the first round, when few exist: 62.3% to 58.7%, 0.88 to 1.70.
- **The round's own clauses in the formula.** Those of at most 8 literals: the walk's time
  1.07x, 50.9% left (CaDiCaL's time over its 5.3x); the whole round: 2.04x, 45.3% (2.8x). The
  prefix rule twice: 66.7% and 65.2%.
- **Call size** (first round; microseconds a clause at 2,000, 8,000 and 32,000 clauses): the
  walk 24.2, 11.1, 7.8 (CaDiCaL's time over its 3.3x, 7.1x, 12.5x); the prefix rule 2.4, 1.3,
  1.0 (33x, 61x, 95x); twice 4.9, 2.5, 2.1.
- **Clause length** (up to 2,000 clauses a call; microseconds a clause and literals removed):
  2 to 8 literals, the walk 7.6 and 13.8%, the prefix rule 1.9 and 4.9%, twice 3.7 and 5.1%;
  17 to 60, 39.2 and 36.9%, 2.9 and 12.4%, 5.8 and 17.0%; over 60 (median 78), 238.8 and
  55.4%, 11.0 and 20.1%, 22.4 and 27.5%.
- **Formula size.** CaDiCaL's time over the walk's: 7.4x under 50,000 clauses, 5.3x to 300,000,
  3.9x over; over the prefix rule's: 57x, 51x, 44x.
- **Window.** 4 costs 1.08 times the default 8, and 1 costs 1.62 times; same flags.
- **One long clause** (2026-12-09, the laptop's RTX 4080; one clause on a chain formula, whose
  tests all propagate the whole chain without a conflict, the worst case for a row): the walk
  took 55 ms at 330 literals, 207 at 630, 457 at 930 and 921 at 1,230, a time that grows with
  the square of the length; the prefix rule 1 to 2.5 ms. A row cannot stop inside a clause, so
  a GPU watchdog that kills long kernels can end a call on such a clause (issue 108). Data:
  `$GPAP_RESULTS/vivk_20261207/longclause/`.
- **What the prefix rule lacks** (a one-core model, `prefana/`, whose plain rule gives the
  kernel's count on all 33 formulas): on the clauses CaDiCaL keeps the prefix rule leaves 89.4%
  of the literals, with CaDiCaL's conflict analysis added 87.7%, twice 85.0%; CaDiCaL 77.4%,
  the walk 70.1%. Analysis is not what it lacks.

## 10. Short clauses in rounds, on a growing formula (2026-12-23, intermediate)

*Intermediate: one seed, UNSAT formulas only.*

§7 to §9 shorten one solver's learned clauses (median 17 literals) in large calls. Here the
clauses are the short ones that the 13 threads of a parallel solver shared, in the order and
at the pace of the run. 49 formulas (3,200 to 19 million clauses, median 73,000), each
recorded at two sharing volumes: a normal one (a median 1,060 clauses of 4.9 literals a call)
and four times that (3,800 of 6.1). 98 runs, 13,411 calls, 24.9 million clauses. Each
recording is replayed through the library: the shared clauses of 2 to 60 literals join the
engine's formula every 10 s and nothing leaves it. Main `993082b`, an Athena A100 with the
engine held to 8 GB, one core of an AMD EPYC 7742 and one of an Intel Gold 6230. The core runs
our own tool, which does the walk's exact work: removed literals, shortened and new clauses
were equal on every call compared. Geometric means over runs with 95% bootstrap intervals;
times include adding the clauses. Data: `$GPAP_RESULTS/viv_rounds_20261222/`.

- **Speed on the same work.** The AMD core's time over the A100's: 5.2x [4.5, 6.0]; 3.8x at
  the normal volume, 7.2x at four times it. Over OpenCL 5.3x, and against the Intel core 6.6x
  (OpenCL). The core is faster on 2 of the 98 runs; over OpenCL on 4, two of them on the
  19-million-clause formula.
- **A growing formula slows both sides.** From a run's first quarter to its last, the time a
  clause grows 4.8x on the A100 and 4.1x on the core at the normal volume, 7.1x and 6.2x at
  four times it.
- **Small calls leave the A100 idle.** At the normal volume, twice the tests in a call cost
  about 1.26 times the time; at four times it, about 1.6 times (fitted within each run). 89%
  and 83% of the tests keep their literal (medians).
- **Kissat's own vivification** (4.0.4, one call with no effort limit, on the same clauses and
  formula, one AMD core) takes 0.84 and 1.07 times the A100's time (OpenCL) at the two volumes
  and finds 77% and 52% as many new clauses in all (60% and 49% as means over runs). CaDiCaL
  3.0.1's, on the Intel core, takes 1.6 times Kissat's time there. "New": a shortened clause that
  was neither shared nor found before.
- **What the formula holds** (CUDA, against keeping every shared clause):

| the formula takes | speed | new clauses |
|---|---|---|
| shared clauses of at most 4 literals | 2.8x (1.8x, 4.2x at the two volumes) | 96% |
| each clause as shortened instead of as shared, in the next batch | 1.4x | 97% |
| the same, right after each call, results of at most 4 literals | 2.3x (1.5x, 3.6x) | 102% |

The last two rows cover 93 runs: five, on three formulas of over 600,000 clauses, have no result.

- **Count new clauses, not removed literals.** With each round's clauses in the formula before
  their own call, the walk removes 1.8 times the literals and finds 3% to 8% fewer new clauses
  (the one-core tool): many results are then copies of a clause the formula already holds.
- **Adding clauses** is 7% of the A100's time over all runs, and most of that is the
  19-million-clause formula, rebuilt at each batch in about 7 s (no longer: §12).
- **Not measured:** satisfiable formulas, a second seed, a current CPU, and what a solver
  gains.

## 11. Dropping the clauses no call uses (2026-12-24)

*Intermediate: one seed, UNSAT formulas only.*

§10's formula only grows. Here learned clauses leave it again, through issue 131's calls: a
vivify call marks the clauses it uses (`gpap_vivify_options::mark`), then one
`gpap_engine_update_clauses` adds the call's clauses, each as shortened, and removes every learned
clause of three or more literals that none of the last three calls used. Replayed as in §10, at
`41ef2b8`, on every fourth of §10's 49 formulas by size (12, of 3,272 to 1.2 million clauses) at
both volumes: 24 runs. Times are the C calls: the walk, the changes of the formula, the units and
reading the marks. Data: `$GPAP_RESULTS/viv_rounds_20261222/api/`.

| against keeping every clause | speed | the walk alone | new clauses | slower on |
|---|---|---|---|---|
| one update after each call | 2.6x [2.0, 3.4] | 3.6x | 104% (worst run 95%) | 2 of 24 |
| one update after every second call | 2.7x [2.1, 3.5] | 3.3x | 104% (worst 96%) | 1 of 24 |
| `replace`, then a second update for the unused | 1.8x [1.3, 2.4] | 2.5x | 93% (worst 78%) | 6 of 24 |

- **These runs are not a neutral test of the rule.** Their formulas were picked by size alone, but
  the age of three calls was the fastest of 3, 10 and 30 on one core over all 98 recordings. On
  that core (the Intel Gold 6230) the rule gains 1.32x [1.03, 1.70] on these 24 runs and 1.13x
  [0.96, 1.35] on the other 74, so expect less than the table over all 98. Formulas that played
  no part in the choice are owed.
- **It pays where learned clauses are most of the formula:** 2.7x to 7.6x on formulas of up to
  17,000 clauses, 0.9x to 2.8x from 76,000 to 600,000, 0.7x and 1.0x at 1.2 million. An update
  still uploaded the whole formula: 3 to 10 ms on the small ones, 100 ms on the largest (§12).
- **Not all of it is the dropping.** The control's formula grows every 10 s and this one changes
  after every call, so it is also fresher. That may be why the walk removes 1.29 times
  [1.22, 1.37] the literals a clause; it is not measured apart.
- **One combined update beats `replace` for a caller that also drops clauses.** `replace` needs
  each clause in the formula before its call, where some results become copies of clauses already
  there (§10), and dropping others takes a second upload. It is for a caller whose clauses are in
  the formula anyway and who changes nothing else.
- **The marks are enough.** On 48 recorded calls, removing every unmarked clause left the call's
  flags the same, and `replace` left the engine the formula the update by hand leaves.
- **Marks cost nothing measurable.** Over main `993082b`, on 48 recorded calls for each of three
  rules (window 8, window 1, prefix), a call takes 0.99 to 1.01 of the time with marks off and
  1.00 to 1.01 with them on, with equal flags.
- **On OpenCL** the update after each call gains 2.3x [1.8, 2.9], at 0.96 of CUDA's speed.
- **Not measured:** satisfiable formulas, a second seed, and what a solver gains.

## 12. What a change of an engine's clauses costs (2026-12-24)

One `gpap_engine_update_clauses` that takes 4,000 clauses of six literals out and puts 4,000 in.
Those that go were added by an earlier update, as a solver's learned clauses are (for clauses the
engine was created with, see below).
Before (main `8cf876a`) one CPU core built every list of the formula again and all of it was
uploaded; now the device makes the new lists from the old ones and only the change is uploaded
(`cpp/src/splice.cpp`). Eight formulas with real learned clauses from the runs of a parallel
solver, an Athena A100, the engine held to 8 GB. Milliseconds, the median of six updates. Data:
`$GPAP_RESULTS/viv_rounds_20261222/`, `campaigns/vivr_upd1/` and `cheap/mix3.txt`.

| clauses | CUDA before | now | OpenCL before | now | 200 out, 200 in: CUDA now |
|---|---|---|---|---|---|
| 32,000 | 2.9 | 2.4 | 3.2 | 3.4 | 0.6 |
| 163,000 | 10 | 3.2 | 11 | 3.7 | 0.9 |
| 604,000 | 31 | 4.0 | 42 | 4.4 | 1.9 |
| 717,000 | 55 | 21 | 56 | 5.2 | 2.4 |
| 1.9 million | 99 | 4.6 | 108 | 5.2 | 2.5 |
| 3.4 million | 199 | 5.0 | 202 | 5.9 | 4.0 |
| 7.1 million | 340 | 7.8 | 360 | 30 | 7.8 |
| 19 million | 6,362 | 16 | 6,364 | 23 | 13 |

- **The rows are now the larger part.** A change frees them and the next call fills them again: 3
  to 30 ms here, more than the update itself on six of the eight formulas, on either backend. So
  clauses still go in batches.
- **In whole runs it matters on large formulas.** 38 recorded runs (3,000 to 82 million clauses)
  replayed over OpenCL with every clause kept and new ones added every 2 s: 1.09x [1.03, 1.19]
  as fast, changes included, and 1.30x [1.07, 1.74] on the ten of a million clauses and more, with
  as many literals removed and new clauses found. On small formulas the walk is nearly all of the time.
- **Reading back only what was added** (`gpap_engine_clauses_from`) takes 0.05 ms at every size;
  the ids and marks of all clauses take 0.1 to 235 ms.
- **Two medians stand out and are not explained:** 717,000 clauses on CUDA (its slowest update
  took 53 ms) and 7.1 million on OpenCL; the other backend takes 5 and 8 ms there.
- **Clauses the engine was created with cost more once:** the first removal of one with three or
  more literals writes out the literals of all of those on the host. At 8 million clauses, half of
  them long, that update takes 0.25 to 0.28 s where the long ones have three literals and 0.55 s
  where they have eight (`cheap/first_removal_laptop.txt`). After it such a removal takes 8, 12 and
  31 ms at 500,000, 2 million and 8 million clauses, where removing added ones takes 6, 7 and 16 (a
  laptop's RTX 4080, CUDA, 2026-12-30, random formulas; the rebuild takes 4.3 s at 8 million).
  Reading them off the lists at every removal, as this did first, took 10, 30 and 116 ms. Data:
  `cheap/upd_created_laptop.txt`.
- **A long run does not slow down or fill up:** 3,679 updates of a million clauses, each with 4,000
  random ones out and 4,000 in, 15 times the formula in all (the same laptop and day). The median
  update stays at 12 to 14 ms and the formula at 26 MB on the device; the process holds 30 to 75 MB
  more than at the start, with no trend. The first update took 115 ms. At the end a vivify call
  answers as on a new engine. Data: `cheap/long_run_laptop.txt`.
- **An update right after a vivify call also frees that call's rows,** which every update did
  before too: 60 ms in place of 12 on that laptop, 47 of them the driver's. The laptop's other times
  here, and the table's, are of updates with no call between them; the whole runs include it.
- **A change of most of a formula is still faster rebuilt** (the same laptop, 2026-12-28, a million
  clauses of two literals, `cheap/upd_binary_laptop.txt`). As many out as in: 16 ms for 10,000 clauses, 57 ms for
  100,000 and 184 ms for 500,000, where the rebuild takes 81, 87 and 122 ms.
- **Not measured:** the table's changes on another card.

## 13. Clauses that fit the window, and rows kept under a limit (2026-12-30)

Two changes that leave every answer as it was, each against main: on a laptop's RTX 4080 (CUDA,
WSL2) against `de9c4d3`, and on an Athena A100 (40 GB; `600ed90` against `8d56d22`, two passes). The
old library is timed before and after the new one. The clauses are what Glucose 4 learned on each
formula in 30,000 conflicts or 40 s, of 3 to 60 literals; the formulas are 13 of the gate's, of
8,300 to 1.1 million clauses. Geometric means of old time over new, with the worst and the best
formula. Data: `$GPAP_RESULTS/viv_rounds_20261222/short_rows/`, the A100's in `a100/`.

**A clause no longer than the window** has no literal outside it, so there is nothing for its tests
to share. It now skips the base step (§3), and a launch of such clauses alone runs one row a clause,
not two. **Rows kept under a memory limit:** a smaller queued call used to give a bigger one's rows
back, and the next call took and filled them again. The last two lines time calls of 4,000 and 500
clauses in turn, with no change of the formula between them, on five formulas of 218,000 to 1.1
million clauses. One call is the best of 8, calls in turn the median of six.

| | laptop | A100 |
|---|---|---|
| one call, 500 clauses of 3 to 8 literals | 1.10x (0.96, 1.32) | 1.18x (1.03, 1.38) |
| 4,000 of them, 10 formulas | 1.11x (1.04, 1.22) | 1.18x (1.03, 1.45) |
| one call, 500 clauses of 3 to 60 literals | 1.02x (0.92, 1.12) | 1.04x (0.99, 1.12) |
| 4,000 of them | 1.10x (0.90, 1.42) | 0.99x (0.94, 1.03) |
| 4,000 and 500 in turn, limit of 4 GB | 4.6x (1.1, 18) | 1.6x (1.03, 2.4) |
| the same without a limit | 1.07x (0.94, 1.42) | 1.04x (0.99, 1.19) |

Calls of a few milliseconds do not repeat well (the old library against itself moves by up to 30% on
the laptop, once by half on the A100), so only the means say anything. Against the faster of the two
old runs the A100's short clauses gain 1.07x and 1.14x. The laptop's 1.10x on 4,000 mixed clauses did
not repeat there: four of the 13 formulas were 1 to 8% slower in both passes. Taking memory is slow
under WSL2, which is the likely reason the laptop gains more from rows that stay.

**Not measured:** OpenCL, and calls with a change of the clauses between them, which still frees the
rows (§12).

Not measured: issue 109.
