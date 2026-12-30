# The GPAP engine — how it works

> **Reader:** library users and contributors who want to know how the engine works — its data layout, kernels and batch sizing, and what it guarantees.

GPAP's engine runs Boolean Constraint Propagation (BCP) over K independent partial assignments
at once, entirely on the GPU. K ranges from a few thousand rows on the largest formulas to 64
rows per warp the card keeps resident; each row is its own assumption set over the same
formula, propagated to its own
fixpoint, and no clause is ever scanned. The solution sampler, entailed-clause mining and
batched assumption checking are all consumers of this one primitive.

The engine is one C++ library, `libgpap` ([`cpp/`](../cpp/)), with a C ABI and two faces: Python
through ctypes and C++ through `<gpap/gpap.hpp>`. The kernels are written in Triton
([`cpp/kernels/bcp.py`](../cpp/kernels/bcp.py)) and compiled ahead of time into the library, so
running it needs only the NVIDIA driver (`libcuda`). This page is for building on the engine or
judging its claims; using it needs none of it — see [PYTHON_API.md](PYTHON_API.md) and
[`cpp/README.md`](../cpp/README.md). The paper ([arXiv:2610.28805](https://arxiv.org/abs/2610.28805),
Section 4) presents the same design with its rationale: the jobs, the sum-packed word, the
one-bit-per-literal assignment and Wave.

## 1. The formula on the GPU

**Literals are indices.** DIMACS `+v` is `2(v−1)` and `−v` is `2(v−1)+1`, so negation is `l ^ 1`
and a variable's two polarities are neighbours. `N` variables give `2N` literal indices.

**Negated occurrence lists.** `occ[l]` lists the clauses in which `~l` appears — exactly the
clauses that lose a literal when `l` becomes true. Setting `l` walks `occ[l]` and nothing else.
The lists are one CSR array shared read-only by every row.

**Clauses are segregated by length:**

| clause length | where it lives | per-row state | propagating it costs |
|---|---|---|---|
| 1 (unit) | asserted once, at construction, into the flush cache (§3) | none | nothing |
| 2 (binary) | an implication edge in `occ`: the entry for `(~l \| b)` in `occ[l]` carries `b` itself | none | one bitmap `atomic_or` (§2) |
| ≥ 3 (long) | a clause index in `occ`, plus one packed counter word per row | 4 bytes (8 on the int64 word, §2) | one `atomic_add` on that word (§2) |

On circuit CNFs 59–82% of clauses are binary and only 10–23% are long, so per-row state is
`4·M_long` bytes rather than `4·M`. Within each `occ[l]` segment the binary entries come first
(`occ_mid[l]` marks the split).

## 2. Two words that detect their own events

Every BCP step must know, per touched clause, whether it just became empty (conflict) or unit
(a forced literal), and per forced literal whether it is already assigned or contradicted. Both
are encoded so that the old value of a single word update is the whole answer — each update is
one atomic, and its return value resolves any race between lanes of the WAVE kernel.

| state | one word holds | the update | what the old value says |
|---|---|---|---|
| long clause — `(K, M_long)` words | `sat_count` in the low `SHIFT` bits; the sum of the surviving literal indices, modulo its field, above | `atomic_add(−(1 + (¬l ≪ SHIFT)))` | old count 1: this update emptied the clause (conflict); old count 2: it is now unit, and the forced literal is `(old_sum − ¬l) & MASK` |
| assignment — `(K, ⌈2N/32⌉)` int32 bitmap | bit `l` = literal `l` is true | `atomic_or(1 ≪ (l & 31))` | old bit `l`: duplicate, skip; old bit `l^1`: contradiction |

Why a sum: when `sat_count` reaches 1 exactly one literal survives, so the sum of surviving
indices is that literal. Every removal is exact modulo 2^F, and the fields never interfere: a
decrement only happens at `sat_count ≥ 1` (a row that reaches 0 has conflicted and stops), so
the `−1` never borrows into the sum, and the sum wraps off the top of the word.

```
 an int32 word: SHIFT = 32 − (the bits the value 2N needs)
   bit:  31                      SHIFT SHIFT−1              0
        +---------------------------+-----------------------+
        |     Σ surviving lits      |       sat_count       |
        +---------------------------+-----------------------+
 an int64 word: SHIFT = 32, both fields 32 bits
```

One rule picks the layout (`gpap_packed_shift`): the sum field as wide as 2N needs, the count
field the rest of an int32 word. It follows from the variable count alone, so added clauses
never move it; as a kernel argument, it lets every split run the same binaries. A formula whose
longest clause does not fit takes the int64 word, slower, at 8 bytes a long clause; only a plug
without the int64 kernels refuses one, at its creation. `force_shift` or
`GPAP_SHIFT` pins a layout
([findings/PACKED_WORD_FINDINGS.md](findings/PACKED_WORD_FINDINGS.md)). Why a bitmap: `l` and
`l^1` share a 32-bit word, so one load (or one atomic) answers free / duplicate / contradiction
together, and the assignment is 8× smaller than a byte per literal.

## 3. Lifecycle

```mermaid
flowchart TD
    F["formula: clauses in DIMACS"] --> B["build (cpp/src/formula.cpp)<br/>occ CSR + occ_mid · packed init (M_long words) · unit list"]
    B --> FL["flush cache: ONE K=1 fixpoint over the unit clauses<br/>= the starting state of every row"]
    FL -->|"reset(K): broadcast the cached row<br/>(skipped when the rows are already clean, §6)"| S["live state, K rows<br/>packed (K, M_long) · bitmap (K, ⌈2N/32⌉) · trail · active/conflict flags · counters"]
    S --> E1["entry point 1 — apply_and_propagate(K×L decisions)<br/>one fixpoint launch"]
    S --> E2["entry point 2 — run_trajectory(order, n_support, B, seed)<br/>the whole decide+propagate loop, one launch per chunk"]
    E1 --> R
    E2 --> R
    R["readout — the selection API<br/>select_complete · check_sound · var_bits (on device: only counts and bits cross the bus)<br/>conflict · active · assignment (copies, off the hot path)"]
```

Construction runs the unit clauses to fixpoint once, at K=1; every row of every chunk starts
from that state, so `reset(K)` is a broadcast of one cached row, never a per-chunk propagation.

**The formula and the rows.** Inside an engine, what the formula puts on the device (the
occurrence lists, the baseline the flush leaves, the soundness pairs) is a formula state of its
own; the rows are the engine's; and the plug belongs to a device object that every formula
state and engine holds, so it outlives every buffer (`cpp/src/gpap_internal.hpp`). A formula in
use is never written, except its clauses' marks (below), which no propagation reads, and its
baseline, which `gpap_assume_units`, `gpap_engine_recache_flush` and the fixpoint's folds move for
the one engine that owns it.
`gpap_engine_add_clauses` and `gpap_engine_update_clauses`, which also removes clauses, build
the changed formula beside it, carry the baseline over (the new clauses' words read off its
assignment, and what they force propagated on row 0), and swap it in. The engine then answers as
one built on the clauses it now has would, every literal its baseline had fixed still assumed. Its
rows go, since a row has a word per long clause, and a sampler made on it before refuses to run.

**What a change costs.** The device makes the new arrays from the old ones: they differ by a few
entries out, a few in, and the long clauses' numbers closed up, so the host uploads those alone
and three support kernels copy the rest (`cpp/src/splice.cpp`). They come out as the builder
would make them, item for item. On the host a change touches the clauses from the first removed
one on, once the device has succeeded. The first one that removes a clause of three or more literals
the engine was created with also writes out the literals of all of those, off that formula's lists,
which it then frees (`cpp/src/host_clauses.hpp`). A plug without the three kernels, and a change
whose own upload does not fit, get a rebuild on the host. What is left to pay is mostly the next
call's rows ([VIVIFY_FINDINGS.md](findings/VIVIFY_FINDINGS.md) §12), so clauses still go in batches:
mining adds a width's clauses to its one probe engine (GitHub issues 65 and 131).

**Clause ids.** A clause is removed by its id, which never changes and is never given again: its
position in the formula the engine was built from, or the next number when it was added. On the
device the clauses that stay close up, so a row is as wide as the long clauses there are now;
`gpap_engine_clause_ids` lists the ids in that order, the column order of every per-clause
readout, and `gpap_engine_clauses_from` those from an id on, with their marks.

**Vivifying the engine's own clauses.** Two options of `gpap_vivify`, both off by default:
- `replace` names the clause each vivified one is, and the call ends with one update that puts
  what is left of each shortened clause in its place. That follows from the formula and the units
  assumed, and implies the clause it replaces, so this is always sound.
- `mark` puts the caller's number on every long clause that was the first to set a literal, or
  that conflicted (an int32 a long clause on the formula's side, which `gpap_engine_clause_marks`
  reads). Every conflict the call found follows from the clauses it marked and the binary ones, so
  a caller can drop the learned clauses no recent call marked; the engine drops none itself. A mark
  goes with its clause when the formula changes, and to the clause that replaces it.

**Entry point 1 — batched assumption checking.** Each row receives its own assumed literals and
is propagated to fixpoint in one launch. `check_sets` wraps it for any number of sets (the chunk
loop is `cpp/src/check.cpp`, shared by both faces), and the probe (`cpp/src/probe.cpp`) feeds it
every k-subset of a literal pool under a work budget — the primitive behind failed-literal
detection and entailed-clause mining.

**The width-1 fixpoint** (`gpap_probe_fixpoint`, `cpp/src/fixpoint.cpp`; GitHub issue 74) runs
failed-literal detection to its end in the core, for both faces: probe every free literal, fold
the negation of each failed one into the baseline, until every free literal has been probed from
the final root without a conflict. The root is unique; the schedule only decides how soon it is
reached:
- **Versions.** A fold moves the root, and a literal is probed again only if it has not been
  shown at the current one.
- **The chase.** After a fold the literals it can have made fail come first: ring 0, the
  negations of the free literals of every long clause that lost a literal; once ring 0 finds
  nothing, a walk back from it along binary implications. A chain of failed literals, each
  failing only once the last is folded, is followed inside one pass instead of a round per link.
  The clause table this needs is built on the host at the first fold, from the occurrence lists
  (read back from the device once the host has let its copy go, at the latest when the clauses
  change): the device holds no clause-to-literal table.
- **Fixed counts.** Blocks are counts, never the rows, the batch or a time, and folds happen
  only between blocks, so the failed literals and their order are a function of the formula,
  unless a budget cuts the call. A block runs in one launch, or, on a device whose long kernels
  a watchdog kills, in launches of a slice each, or in the clock's launches where launches
  cannot stop (§6b), none of them folding. A budget cuts a block, never reshapes one:
  `max_tuples` ends it at the last probe it allows, and a deadline stops the block's launch
  where it falls; where launches cannot stop, it is checked between launches, and a block that
  would not fit before the deadline runs in launches no larger than the last one. The part of a
  cut block that ran, a prefix, is folded, and the call stops.
- **Marks.** A literal that is true in a state which did not conflict cannot fail: propagation
  from it alone derives a subset of that state. A probe that ends without a conflict marks
  every literal on its trail, and a marked literal is answered without a propagation until the
  next fold moves the root.
- **Kept states.** In a pass, a row may keep the state of its last probe and set the next
  literal on top of it, so what several probes imply in common is propagated once. No conflict
  there shows the literal does not fail; a conflict there, or a state that holds the literal's
  negation, sends the row back to the baseline, where the probe is exact. A row keeps a state
  for longer while its states end clean, and probes from the baseline after one conflicts.
  Whether a formula's probes share enough to pay for that is measured, not guessed: a test
  launch keeps a quarter of the rows at the baseline and lets the rest keep states, on the one
  queue, so both kinds see the same literals, and the launches after it keep states only where
  a probe on a kept state walked less, or where one kind took no job (a device that runs a work
  group's rows one after another, as PoCL does on a CPU, gives every job to the first rows).

Marks and kept states change how long a block takes and no verdict, so the rule for when a
launch keeps states may read the rows and what the launches report (`cpp/src/fixpoint.cpp`).
They need the probe kernel (§6b); `GPAP_MARKS=0` and `GPAP_PACK=0` switch them off (§8).

On the queue, a fold happens in place between launches (§6b); elsewhere it is
`gpap_assume_units` between chunks. Measured: [findings/FIXPOINT_FINDINGS.md](findings/FIXPOINT_FINDINGS.md).

**Entry point 2 — fused trajectory sampling.** Each row runs a whole randomized
decide-and-propagate trajectory: take the next `B` free variables in a caller-supplied order,
give each a hash-derived polarity, propagate, repeat until the row is fully assigned (a model) or
conflicts. No host round-trips inside the loop (§5).

**Readout never moves row state.** The selection API computes which rows are complete and sound
on the device and hands back a count; `var_bits` then gathers only the columns asked for. The
worked example is in [`cpp/README.md`](../cpp/README.md), "Getting answers out: the selection
API". The array accessors (`assignment`, `conflict`, `active`) are copies for tests and
off-hot-path consumers.

## 4. Propagation: the scalar and WAVE kernels

Both kernels drain a per-row trail of literals. One Triton program owns one row, so rows never
race with each other; the only races are between lanes inside a WAVE program, and the atomics
of §2 resolve exactly those.

- **Scalar** pops one literal and walks its occurrences serially: the binary prefix pushes the
  payload literal; each long entry does `word −= 1 + (¬l ≪ SHIFT)`, count 0 is a conflict and
  count 1 yields the forced literal from the high field, which the bitmap classifies as
  duplicate, contradiction or push. No atomics, one memory request in flight per row — enough
  when the formula is tiny and rows are many.
- **WAVE** pops up to `W = 32` literals, flattens their occ segments (prefix sums + a
  warp-shuffle lower_bound; no shared memory), issues `W` scattered atomics per step, classifies
  each by its return value and compacts the new forced literals onto the trail. Two lanes forcing
  `l` and `¬l` serialize on the bitmap word; exactly one sees the other's bit. The atomics are
  relaxed: a row belongs to one program, so they need atomicity and their return values, not
  ordering against other programs. A barrier before each wave and one after the last order the
  program's own threads (`cpp/kernels/bcp.py`, "Memory ordering under WAVE").

The clause count decides which one runs (`gpap_dispatch_wave` in `cpp/src/calibrate.cpp`,
resolved inside every `reset`, so every consumer gets it): WAVE when `M ≥ 2048`, or when the
batch is no larger than the card's resident warps; scalar otherwise. Do not key the rule off the
batch: a batch-based rule was a proxy for `M` that broke when batch sizing changed. The queue
of §6b is not a batch of rows and runs WAVE.
`GPAP_KERNEL=scalar|wave` forces a kernel; it can only change speed, never results.

**Confluence.** A BCP fixpoint is unique, so the two kernels — which visit clauses in different
orders — reach bit-identical states on every row that does not conflict. A conflicted row stops
at the first emptied clause, and which clause that is depends on order; its partial state and
its implication counter are unspecified, while its `conflict` flag is exact.

## 5. The trajectory kernel

`_bcp_trajectory_kernel` fuses the sampler's loop: pick the next `B` free variables in `order`
(polarity = a stateless splitmix hash of seed, row and variable), propagate to fixpoint (§4),
repeat; a row ends on conflict, or with every variable assigned — a model by construction.
`order` is the decision priority — the independent support first, completion variables after —
and a decision group never straddles that boundary: phase 1 reaches a fixpoint over the support
before any completion variable is decided (straddling it once collapsed an instance's success
from 100% to 0%).

The selection API reads the models out, and `check_sound` re-verifies every clause of every
selected row on the device — binaries and units against the bitmap, long clauses against their
words — independently of the propagate kernels' own bookkeeping.

Two compile-time variants: **VSCAN** (WAVE only) screens `W` order entries per step with one
bitmap gather instead of walking them one by one — the same picks, 12–19% faster where it
applies. **SOFT** chooses the lower-risk polarity from the clauses each literal would touch; it is
opt-in (`--allow-soft`) because it biases the distribution enough for Barbarik to reject it.

## 6. CLEAN mode: launches that leave no trace

Probing and mining run `reset → apply → read the flags` millions of times, and the reset
broadcast (`K·M_long` words per chunk) was 50–94% of their wall while a probe dirtied at most a
few percent of the words. `apply_clean` runs the same fixpoint and then, inside the same launch,
rewrites the words it touched back to the baseline — the trail is still in registers and the
words still in L2 — so the engine knows those rows are clean and the next `reset` skips the
broadcast. The restore covers every word a row could have touched (`∪ occ[l]` over its trail),
which is why it is safe on conflicted rows that stopped mid-walk: over-restoring writes baseline
over baseline. Only the clause words are restored; the bitmap keeps the fixpoint, so readouts
that need the post-apply state (`sat_rows`, `check_sound`, `recache_flush`) refuse after a clean
launch — use plain `apply` for those. `GPAP_CLEAN=0` is the exact legacy behaviour, for A/Bs.
Design, lemmas and measurements: [findings/CLEAN_MODE_FINDINGS.md](findings/CLEAN_MODE_FINDINGS.md).

## 6b. The queue: many sets on few rows

A chunked sweep gives every set a row of its own, and a launch ends with its slowest row. On a
big formula most rows sit idle while a few deep sets finish, and every chunk starts with a reset.
The queue turns this around. A launch takes a block of sets and a few rows of state. A row takes
the next set from a shared counter, propagates it with the code of §4, writes that set's conflict
flag and implied count, puts back the words it touched, and takes another. No row waits, and
nothing is reset between sets.

Two restores bring a row back: the packed words, as in CLEAN mode (§6), and the bitmap words of
the literals on the row's trail. The second is complete because the baseline is a BCP fixpoint:
no clause can force a literal that is false there, so a bit set during a set belongs to a literal
on the trail or to the negation of one, and a literal shares its word with its negation.

What runs on it: the probe sweeps (`gpap_probe_*`, so mining too), `gpap_check_sets` when it
returns flags and counts only, and `gpap_vivify` (a clause a set, issue 106; the rule is in
`gpap.h`, which rule and formula to choose in
[findings/VIVIFY_FINDINGS.md](findings/VIVIFY_FINDINGS.md) §9). A
call that reads a row after its set, for assignments or sat counts, stays in chunks: a queued
row is back at the baseline by then. The answers are the chunked sweep's, in the same order,
because a set starts from the baseline whichever row runs it and BCP is confluent.

A queued call has three steps. Between them the engine refuses, by name, every call that would
change the rows or the kernel (reset, apply, trajectory, `recache_flush`, `set_mode`, another
queued call):

- **Begin.** Every row it uses is put at the baseline. The packed words are copied only where the
  CLEAN-mode claim (§6) does not already cover the rows, and a call with fewer sets than the last
  one keeps its rows (under a limit, as §7 says). The bitmap, which is small, is copied every time,
  so no second claim exists for a launch path to forget to drop.
- **Launches.** Each one takes a block of sets and leaves every row at the baseline again, so
  the next follows with no reset. A launch that fails drops the claim, and the next call copies.
- **Folds** (the fixpoint's, §3). Between launches the baseline itself may move: the units
  propagate on row 0 alone, row 0 becomes the baseline, and the `rebase` kernel rewrites every
  other row from the fold's trail. That is complete by CLEAN mode's argument (§6): a fold that
  ended without a conflict popped every literal on its trail, so the two baselines differ only
  in the packed words of those literals' long occurrence lists and the bitmap words holding
  them. No row is broadcast, and the host waits once per fold. A backend whose plug lacks the
  kernel runs the fixpoint in chunks instead.
- **Probes** (the fixpoint's, §3). Its literals run on the probe kernel
  (`QueuedCall::launch_probes`): a queued launch of one literal a job, whose rows share the
  call's marks, one word per literal, and of which the rows from a given one on keep their
  state between jobs. A fold gives the
  marks a new version, so none of the old root's is read at the new one. Every row is at the
  baseline when the launch ends, as after any queued launch. A plug without the kernel runs
  the literals as plain queued jobs.
- **End.** The engine is as `gpap_engine_reset` leaves it for the queue's rows: every row at the
  baseline, its kernel the one §4's rule gives for them, and no selection. A readout then reads
  the baseline. Its buffers may hold more rows than that (§7), so reset before an `apply`.

The sizes:

- **Rows.** As many as the device runs at once, and never more than the batch of §7 less the
  rows the launch buffers would fill: a row the device is not running takes no set.
- **Kernel.** WAVE for every formula, unless one is pinned (`GPAP_KERNEL`,
  `gpap_engine_set_mode`). The rows are counted in warps, and only a WAVE row fills one: a scalar
  row is a warp with one working lane on CUDA, and one work item on OpenCL. §4's rule chooses for
  chunks. `gpap_engine_queue_stats` reports the kernel the queue ran.
- **Blocks.** A launch pays for its slowest set once: rows that run out of sets wait for it.
  So a call gives every launch all the sets one launch may take (`kQueueMaxJobs`), the first
  included, wherever time does not bound a launch: with no time budget on a device whose long
  kernels no watchdog kills, and wherever launches stop themselves (below). With no deadline
  its launches follow from its sets alone and repeat; on a formula with deep sets one launch
  can run for minutes. A call whose launches cannot stop, under a `seconds` budget or on a
  watchdog device (a display GPU, WSL), keeps the clock's rule instead. The first launch takes
  the sets a chunk would, so it is never longer than the chunk it replaces; the second takes
  eight times the sets the first ran, if eight times its time fits what is left of the budget.
  Later blocks grow eightfold while launches take under 50 ms and eight times the last launch
  fits what is left of the budget, which is checked between launches, so a sweep ends within
  about one launch of it. Growth starts from the sets a launch took, which a block cut to keep
  its job matrix in bounds makes fewer. Whether a device has a watchdog, and the switch that
  overrides it, are in the knob table (§8). Sizing these launches from
  counted work did not hold against a budget
  ([PROBE_QUEUE_FINDINGS.md](findings/PROBE_QUEUE_FINDINGS.md) §13). No answer depends on the
  sizes.
- **Stops.** Where the device has a clock (every CUDA device and, on OpenCL, NVIDIA's driver:
  only a clock whose rate is stated counts, [OPENCL.md](OPENCL.md)), a launch stops itself at
  its deadline; `gpap_engine_clock_hz` says whether an engine's can. The counter the rows take sets from is the launch's header: the next set, the
  launch's first set, and a deadline on the device's clock, which the host maps from its own
  through a stamp of the device's clock taken before the launch. Before each set a row reads the clock; past
  the deadline it may take only the launch's first set, which one row alone can win, so a
  launch finishes at least one set, and the sets it finished are a prefix, which the host reads
  back from the counter. A row stops only between sets, so every row is at the baseline after
  a stopped launch too. A launch's deadline is the caller's budget or, on a watchdog device, a
  slice (`kQueueWatchdogSliceS`; `GPAP_QUEUE_SLICE=<seconds>` overrides it, 0 for one set a
  launch), whichever comes first: the call resumes a slice's stop from the prefix, with the
  same sets, and ends at the caller's with the sets that finished. So a fixpoint's block is
  resumed, never folded part-way, unless the budget cut it. A sweep fills a block's sets on the
  host before its launch, which for a whole block can take longer than a near deadline leaves:
  under a budget the fill stops once half the time left has passed, so the launch has the
  rest. The core checks a device's clock once per backend, device and process, when the first
  engine opens the device, and a clock that does not count at its stated rate counts as none.
  Each queued kernel is built twice: a launch with a
  deadline runs the build that reads the clock, and one without runs the plain build, whose
  claim loop is the one it had before the stop, so a call with no deadline pays nothing for it.
  `GPAP_QUEUE_CLOCK=0` runs a call as on a device without a clock, on the clock's rule, for
  A/Bs; `GPAP_QUEUE_CLOCK=1` refuses a call on a device without one.

`GPAP_QUEUE=0` runs every sweep in chunks, as before the queue, and `gpap_engine_queue_stats`
says which path ran. So does `GPAP_CLEAN=0`: a queued row restores itself with CLEAN mode's
restore, and that switch is the escape hatch from it. `gpap_vivify` has no chunked path: under
either switch, or where the formula's own units conflict, it is refused. The OpenCL backend has
the same kernel ([OPENCL.md](OPENCL.md)).
Measurements: [findings/PROBE_QUEUE_FINDINGS.md](findings/PROBE_QUEUE_FINDINGS.md).

## 7. Batch size

Nobody names K. Every face sizes it from the formula and the GPU, by one rule
(`size_rows` in `cpp/src/memory.cpp`):

```
row_bytes = w·M_long  +  4·⌈2N/32⌉  +  4·trail_cap  +  flags and counters     (w = 4; 8 for the int64 word of §2)
K         = min( rows the memory bounds leave ,  cap )
cap       = 64 · resident warps                   (262,144 where they are unknown: OpenCL)
```

| memory bound | where it applies | bytes it leaves for the call |
|---|---|---|
| memory | CUDA always; OpenCL unless a limit is set; a host's own plug that reports no grant | free memory less the reserve (below), under `GPAP_VRAM_BUDGET_MIB`; OpenCL, which cannot measure free memory, takes 0.80 of its total less what GPAP's other engines hold there and the reserve |
| limit | a memory limit is set (below) | the limit, at most the device, less what GPAP holds there |
| grant | a host's own plug that reports a grant | what the host still grants GPAP, as it is |

Each bound's bytes, less what the call allocates once (a queued call's launch buffers, for its
own sets and its widest set), divided by the bytes of a row, gives its rows; the batch is the
smallest, then the cap, then the device's one-buffer limit (OpenCL: the rows one buffer holds
of a per-row buffer kept whole, and of the row state the rows of as many buffers as the plug
splits it into; [OPENCL.md](OPENCL.md)). `gpap_engine_batch_bound`
(Python `batch_bound`) says which one set it. Every bound also counts what a call allocates
after it is sized: selected-row lists, soundness flags, the smallest readout slice, pair masks
(`exact_terms` in `cpp/src/engine.cpp`); a readout slice then grows only into the room the bound
leaves. A batch smaller than the engine's last keeps the bigger one's rows for the next, unless the
call's own buffers do not fit beside them; under a limit only a queued call (§6b) and
`gpap_assume_units` do, and only while no other engine of GPAP's own holds memory on the device; any
other batch, and every one under a grant, gives the extra rows back. `gpap_engine_trim` frees them.
Where not even one row fits, the call fails with `GPAP_ERR_MEMORY` (Python `MemoryError`) and says
what a row needs: it never runs a batch of one row. A buffer the device cannot back fails at its
allocation, on OpenCL too, where a runtime may back a buffer only at its first use: the plug writes
it once when it allocates it.

`trail_cap = N + 32` is a proof, not a tuning knob: every trail push is deduplicated against the
bitmap and `l`/`¬l` share a word, so a variable enters a row's trail at most once — the bound is
exactly `N`, whatever the decision batch `B` or the assumption width. The `+32` is one
wavefront: the vectorised append writes at `tail + prefix_sum` with no bound test, so a wavefront
is the granularity a broken invariant would overshoot by. There is deliberately no `B` term (one
used to charge callers for a trail that was never allocated). The model is verified against
measured VRAM (1.00–1.04×). Because `K × M_long` is roughly the memory budget however
large the formula, a chunk's wall is roughly constant, and models per chunk = K × success is the
throughput proxy the sampling pipeline uses to decide whether mined clauses paid.

The cap is a saturation limit, not a safety one: a card's rate rises with its batch up to some
multiple of the warps it keeps resident and only creeps after it, so the cap follows the card
and `--k-cap auto` means a different batch on each card
([findings/MEMORY_FINDINGS.md](findings/MEMORY_FINDINGS.md) §8). Overrides exist for measurement
(`k_cap`, `pin_batch`) — pin them for any A/B, and for any comparison across cards.

Free VRAM counts the rows the engine already holds: its next batch reuses those buffers, so a
later call on one engine sizes the batch the first one did, not what the first left free
([findings/CPP_BACKEND_FINDINGS.md](findings/CPP_BACKEND_FINDINGS.md) §7). Other engines and
other processes still count as used. The sampler sizes its batch again at the start of every
run, from the memory free then; a pinned batch stays.

**The memory limit** caps the device memory GPAP's engines hold, summed over engines:
`--mem-limit 8G` on the CLI, `GPAP_MEM_LIMIT=8G` for every face (read on every call, inherited
by child processes), `gpap.set_mem_limit("8G")` in Python, `gpap_set_mem_limit(device, "8G")` in
C, `gpap::set_mem_limit` in C++. A limit is a size in binary units (`8G`, `512M`, `1.5G`: 1G is
1024³ bytes), a share of the device's total (`75%`), or `none`; the API's setting overrides the
variable on its device. It is a ceiling: on CUDA GPAP also stays inside free memory less the
reserve, and on OpenCL it takes the place of the default share of the total. An allocation that would pass it
fails with `GPAP_ERR_MEMORY` and names the limit, so nothing spills to host memory and nothing
aborts. A lowered limit applies from each engine's next sizing; nothing is freed to meet it.
Engines that size at the same moment in two threads share the room the limit leaves, and the
one that allocates second can be refused.

**The memory reserve** is what GPAP leaves free beside everything it holds, for what it cannot
count: other processes and the desktop, the caller's own allocations, kernel code loaded at a first
launch. The default batch is sized from free memory less the reserve, all of it: the call's
later buffers are counted, so no fraction is held back. On CUDA every allocation keeps half the
reserve too, so a pinned batch past the card fails with `GPAP_ERR_MEMORY` and names the reserve
instead of paging to host memory, which WSL2 does silently (a native card fails loudly anyway);
the other half is slack for what the sizing cannot see, such as allocation rounding and kernel
code a first launch loads. On CUDA, under the default budget, a smaller batch keeps the
engine's bigger buffers, and what a call allocates beside them is sized to fit there; on OpenCL
the batch stays a function of the formula and the card, and the share's margin covers that.
The default is 1 GiB ([findings/MEMORY_FINDINGS.md](findings/MEMORY_FINDINGS.md) §9); set it as
the limit is set, with the limit's grammar: `--mem-reserve 2G`, `GPAP_MEM_RESERVE=2G`,
`gpap.set_mem_reserve("2G")`, `gpap_set_mem_reserve(device, "2G")`, `gpap::set_mem_reserve`;
`none` leaves nothing. Under a limit it still applies: the limit caps what GPAP holds, the reserve
what it leaves free. On OpenCL it comes off the total before the share. Engines that allocate at
the same moment in two threads can both pass the check before either allocates.

What GPAP holds is counted, buffer by buffer, where it allocates (`DevBuf`, `cpp/src/memory.hpp`),
in two kinds: the formula, which an engine builds once and keeps, and rows, which grow with a
batch or a call. A formula's buffers are counted on a holder of their own (§3), once, whatever
runs on it. `gpap info` prints the limit in force and what a new engine's rows would be
sized against and the reserve; `gpap_mem_held` / `gpap_mem_peak` (Python `gpap.engine.memory()`)
report what GPAP holds on a device, and a sampling run's stats carry `batch_bound`, `mem_limit`,
`mem_reserve` and `mem_peak`. The count is not the driver's own context and kernel code, nor memory the caller
owns (`_dev` pointers). Leave room for the driver's context when you choose a limit.

An idle engine can give its rows back and keep its formula (`gpap_engine_trim`, `.trim()`), so a
second engine on the device sizes as if the first held none. A sampling run does that before
every mining call, so mining sizes from the formula and the card rather than from what the
sampler's warmup rows leave, which under a tight limit would be no row at all (GitHub issue 76).

## 8. Knobs

| | effect | default |
|---|---|---|
| `GPAP_KERNEL=scalar\|wave` | force the propagate kernel | auto (§4) |
| `GPAP_SHIFT=<1..30\|32>` | pin the packed layout for every engine whose options pin none (§2): an int32 split, or the int64 word. A split that does not hold the formula refuses the engine; another value is an error | the formula's own |
| `GPAP_CLEAN=0` | disable CLEAN mode, the reset skip and the queue (exact legacy behaviour); `gpap_vivify`, which has no chunked path, is refused | on |
| `GPAP_QUEUE=0` | run probe sweeps and flags-only checks in chunks, one set per row per launch (§6b); `gpap_vivify` is refused | on |
| `GPAP_QUEUE_WATCHDOG=0\|1` | run queued launches as on a device without (0) or with (1) a kernel watchdog: 1 stops each launch after a slice, or keeps the clock's short launches where launches cannot stop; 0 lets a call with no budget take full ones (§6b). Read by every probe sweep and flags-only check, queued or not, every vivify call, and a fixpoint where the plug has `rebase`; any other value refuses the call | what the device reports; a GPU that cannot say counts as 1 ([OPENCL.md](OPENCL.md)) |
| `GPAP_QUEUE_CLOCK=0\|1` | run queued launches as on a device without (0) or with (1) a clock a launch stops itself at (§6b): 0 keeps the clock's short launches, for A/Bs, and the OpenCL plug then compiles its kernels without a clock ([OPENCL.md](OPENCL.md)); 1 refuses a call on a device without one. The engine reads it where `GPAP_QUEUE_WATCHDOG` is, and any other value refuses the call; the OpenCL plug reads it once, when it first lists its devices, so there a 0 holds for the process and any other value refuses the engine | what the device has |
| `GPAP_QUEUE_SLICE=<seconds>` | how long a queued launch runs on a watchdog device before it stops and the next one resumes it (§6b); 0 runs one set a launch. A finite number, at least 0; anything else refuses the call | `kQueueWatchdogSliceS` (`cpp/src/queue_blocks.hpp`) |
| `GPAP_MARKS=0` | run the fixpoint's probes as plain queued jobs: no marks, no kept states (§3). Same results | on |
| `GPAP_PACK=0` | start every probe of the fixpoint from the baseline: marks, no kept states (§3). Same results | on |
| `GPAP_SPLICE=0` | rebuild a changed formula on the host and upload it whole (§3). Same results; `check` does both and fails the call where an array differs | on |
| `vscan = -1` in `gpap_engine_options` | disable the warp-wide decision scan | on in WAVE |
| `GPAP_LIB=/path/libgpap.so` | which library the Python face loads | `$GPAP_BUILD_DIR`, `build/`, `cpp/build/`, then the installed copy |
| `GPAP_MEM_LIMIT=<size>` | the most device memory GPAP's engines hold: `8G`, `512M`, `75%`, `none` (§7). A malformed value is an error, never "no limit" | unset (no limit) |
| `GPAP_VRAM_BUDGET_MIB=<MiB>` | caps the memory bound the batch is sized from, for every caller of `gpap_mem_available` (C, C++ and Python alike). For reproduction: it lets a larger card reproduce a smaller card's batch, and changes nothing on a card with less free memory. To limit memory, use `GPAP_MEM_LIMIT` | unset (no cap) |
| `WAVE_W` in `cpp/tools/build_kernels.py` | lane width, a power of two, baked at build time | 32 (both ways of raising it measured out) |

## 9. What is guaranteed

- **Two entry points** — `apply_and_propagate` (with `check_sets`, the probe, `apply_clean` and
  the queue over it) and `run_trajectory` — plus readout. Application code never touches row state. The
  sampling chunk loop over entry point 2 (chunks, the config bandit, stop valves, kept-row
  buckets, accounting) is also the core's — `gpap_sampler_*` in `cpp/src/sample.cpp` — so the
  Python and C++ sampler faces are marshalling over one implementation.
- **`conflict` and `active` are exact** on every row. A non-conflicted row holds the exact BCP
  fixpoint; a conflicted row's partial state is unspecified (§4).
- **Every emitted model is verifiable** by anyone: a full assignment satisfying every clause,
  checked on the device before it is returned and re-checkable on the host.
- **Validated** against a pure-Python reference BCP (`tests/reference/bcp.py`) and a reference
  formula builder (`tests/reference/formula.py`), in both kernels and every packed layout, plus a
  bit-identical model-count gate that re-runs on every kernel change.

## 10. Where the evidence lives

| decision | evidence |
|---|---|
| the sum-packed word — one `atomic_add` per clause update | [findings/INSIGHTS.md](findings/INSIGHTS.md), 2026-07-13 |
| the assignment bitmap — one `atomic_or` per push | INSIGHTS.md, 2026-07-14 |
| binary clauses as implication edges; only long clauses carry state | [findings/BINARY_OCC_FINDINGS.md](findings/BINARY_OCC_FINDINGS.md) |
| the WAVE propagate and its shuffle-based lane schedule | [findings/WAVE_SHUFFLE_FINDINGS.md](findings/WAVE_SHUFFLE_FINDINGS.md) |
| the `M ≥ 2048` dispatch rule; the wave/scalar ratio by formula size; WAVE's relaxed atomics | [findings/KERNEL_AB_FINDINGS.md](findings/KERNEL_AB_FINDINGS.md), INSIGHTS.md 2026-11-26 |
| CLEAN mode | [findings/CLEAN_MODE_FINDINGS.md](findings/CLEAN_MODE_FINDINGS.md), [findings/MINING_FINDINGS.md](findings/MINING_FINDINGS.md) |
| the queue | [findings/PROBE_QUEUE_FINDINGS.md](findings/PROBE_QUEUE_FINDINGS.md) |
| the batch model, the cap, and why K is not a throughput lever | [findings/CROSS_GPU_FINDINGS.md](findings/CROSS_GPU_FINDINGS.md), INSIGHTS.md |
| the C++ core and the ahead-of-time kernel build | [findings/CPP_BACKEND_FINDINGS.md](findings/CPP_BACKEND_FINDINGS.md) |
| what was tried and lost — XOR word, 1-byte state, W > 32, in-kernel retry, clause renumbering | INSIGHTS.md, "Measured and lost" |
