# Contributing to GPAP

> **Reader:** anyone changing GPAP, people and coding agents alike — how to build and test, where
> each kind of fact belongs, and the rules that keep the engine and its published claims correct.

## Build and test

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[build,dev]"      # triton to build the kernels; pytest, ruff, python-sat
scripts/build_core.sh              # builds libgpap; needs cmake and a C++17 compiler
gpap info                          # confirms the library loads and sees the GPU

pytest -m "not gpu and not slow"   # host-only checks, no GPU needed (this is what CI runs)
pytest                             # the default suite: engine, applications, repository checks
pytest tests/experiments           # the evaluation layer's tests, run separately
ruff check .
```

No CUDA toolkit is needed: the kernels are written in Triton and compiled ahead of time into the
library, which opens the driver's `libcuda` at run time. There is no CPU execution path on CUDA.
A second backend runs part of the engine through OpenCL (`GPAP_BACKEND=opencl`,
[docs/OPENCL.md](docs/OPENCL.md)), on any OpenCL device and without the NVIDIA driver; it needs
nothing at build time, and `scripts/setup_opencl.sh` installs a runtime where the system has
none.
Optional tools build from pinned sources: `scripts/build_abc.sh` (the ABC circuit encoder),
`scripts/build_cmsgen.sh` (CMSGen, for comparisons) and `scripts/fetch_benchmarks.sh`.

## Layout

```
cpp/                     the engine: libgpap, a C ABI and a header-only C++ wrapper
  include/gpap/gpap.h    the C ABI: formula, engine, selections, readout, counters, sizing
  include/gpap/gpap.hpp  the C++ wrapper: Sampler / AssumptionChecker over Formula / Engine
  include/gpap/gpu_api.hpp  the GPU socket: one plug per GPU library (src/gpu_cuda.cpp,
                         src/gpu_opencl.cpp) or a host's; opencl_launch.hpp: OpenCL's launch rules
  src/                   formula builder, engine state, readout, batch sizing and kernel
                         dispatch, the sampling loop, probing, batched checking
  kernels/bcp.py         the BCP kernels, in Triton (the reference)
  kernels/bcp.cl         the fixpoint and support kernels in OpenCL C; follows bcp.py
  tools/build_kernels.py compiles the Triton kernels into the library ahead of time
gpap/                    the Python package
  engine/                the Python face (ctypes): BCPEngine, AssumptionChecker, LiteralProbe, sizing
  sampling/              the sampler: pipeline, portfolios, preprocessing, output writers
  circuits/              .bench / AIGER parsing, simulation, unrolling, encoders
  mining.py              entailed-clause mining, built on LiteralProbe
  gate/                  `gpap gate`: two versions, one set of inputs, every answer compared
  verdict.py             the soundness-verdict readers, importable without numpy
  cli.py, benchmark.py   the `gpap` command and the `gpap bench` suite driver
examples/                runnable Python examples (C++ examples are in cpp/examples/)
eval/                    the evaluation layer: campaign drivers, rival harnesses, uniformity
                         tests, the paper's table generator and artifact tooling
scripts/                 build and fetch scripts
benchmarks/              small committed instances
docs/                    guides, design, measurement protocol, findings; papers/ holds one
                         folder per paper
tests/                   pytest; tests/experiments covers eval/, tests/reference holds the
                         pure-Python oracles the kernels are checked against
```

Three directories are never committed, and only `gpap/paths.py` and `eval/paths.py` name them
(shell scripts ask those modules):
- `.gpap/` — built tools, fetched sources and benchmark sets, scratch (`$GPAP_HOME` moves it);
- `.experiments/` — a run's output while it is being produced;
- `$GPAP_RESULTS` (default `../gpap-results`) — where finished campaigns are kept.

## Where things go

Each kind of fact has one home; everything else links to it.

| kind of fact | its one home |
|---|---|
| what the code does, and its invariants | the code and its comments |
| why we decided it, with the measurement | `docs/findings/` (dated) |
| how to use it | the guides and references in `docs/`, `cpp/README.md` |
| a paper's claims and numbers | the paper and the files generated from the data; never retyped |
| a paper's evaluation, protocol and artifact guide | its folder, `docs/papers/<venue-yy>/` |
| how to work in the repo | this file |
| open questions and planned work | GitHub issues |

## Conventions

- **Code carries the rule; `docs/` carries the evidence.** A comment says what the code does and
  why it is correct, and names the one refactor that would break it. The measurement that settled
  it (date, GPU, numbers) goes in `docs/findings/`. Source files carry no dated numbers and no
  GPU names.
- **Every doc names its reader** in a `> **Reader:**` line under its title. Guides are timeless:
  they state rules and point to the evidence instead of quoting it.
- **New measurements go in the findings**, dated, or in files generated from data; a guide
  links to them rather than copying a number. (A few older guides still quote illustrative
  figures.)
- **Findings** open with a status block (`Status`, `Measured`, and `Rule lives in` or
  `Record only`). Code cites their sections by number (`UNIFORMITY_FINDINGS.md §4b`), so sections are
  appended, never renumbered. A new measurement annotates the old one and adds an entry to
  `docs/findings/INSIGHTS.md`.
- **A test's docstring says what it proves**, and a new check must be seen to fail before it
  passes. `tests/repo/test_docs_hygiene.py` keeps doc links, section citations and status blocks
  honest.
- **Check comment-only edits mechanically**: compare the AST with docstrings removed (Python) or
  the comment-free token stream (C/C++) against the previous version.

## Invariants that break silently

The engine:
- On every options struct, `{0}` and a NULL pointer mean the same thing: each field's zero is its
  default, and a field whose useful default is "on" is named for the opt-out (`same_var`).
- An ABI break moves the soname (`cpp/CMakeLists.txt`), an additive C ABI change does not; any change
  but speed to what a host plug compiles in does (`gpu_api.hpp`, `opencl_launch.hpp`, `bcp.cl`).
- Key any cache of results on `gpap_build_id()`, never on `gpap_version()`.
- The packed layout is one number, `gpap_packed_shift` (32: the int64 word). Packed sizes are in
  `pw()` int32 units, and a kernel reading a word takes it last; slips show under `GPAP_SHIFT=32`.
- A kernel binary the kernel cannot tell apart is not shipped: `build_kernels.vscan_is_read` and
  `engine.cpp::traj_key` are one rule (`tests/engine/test_kernel_table.py`). Kernel binaries embed
  line info, so compare their executable sections, not their bytes.
- Kernel dispatch is decided once, in the core (`gpap_dispatch_wave`), from the clause count —
  never from the batch alone. The queue is the one exception: it runs WAVE.
- `gpap_trail_cap` is the only definition of the trail bound; keep its slack in step with `WAVE_W`.
- Every device buffer the engine allocates is a `DevBuf`, which counts it on the ledger
  (`cpp/src/memory.hpp`) as formula or rows; a buffer a trim keeps is a `FormulaBuf`. A buffer
  that goes round `DevBuf` is invisible to the memory limit.
- A formula in use is never written: a change of its clauses (`change_formula`,
  `cpp/src/engine.cpp`) builds a new `FormulaState` beside it and swaps it in, so a failed one
  leaves the old whole; the host's record of the clauses (`HostClauses`) changes last, at the
  commit. The device makes the new arrays from the old (`cpp/src/splice.cpp`) and they equal the
  builder's item for item: a change of an order in `formula.cpp` lands there too
  (`GPAP_SPLICE=check`, `tests/engine/test_splice.py`). A clause's position moves when others are removed; its id never does.
  Only `gpap_assume_units`, `gpap_engine_recache_flush` and the fixpoint's fold
  (`QueuedCall::fold`) write a baseline, the engine's own, and only a vivify call that marks
  writes the clauses' marks, which no propagation reads.
- A fixpoint's blocks are fixed counts, never the rows, the batch or a time, and its folds fall
  only between blocks (`cpp/src/fixpoint.cpp`): which literals fail is then a function of the
  formula, and mining's units with it, unless a budget cuts the call; a budget cuts a block,
  never reshapes one (`tests/engine/test_fixpoint.py`).
- The `Device` owns the plug, and every `FormulaState` and engine holds it, declared before their
  buffers: every buffer frees through the plug before the plug goes.
- On every bound, a call's sizing counts everything the call allocates afterwards
  (`exact_terms` in `cpp/src/engine.cpp`). A new buffer goes there, or
  `tests/engine/test_mem_limit.py` fails under a tight limit or a small default budget. Under a
  limit a smaller batch refits the row state to itself (`ensure_state`'s `fit`), as it does
  under the default budget where nothing fits beside the rows it keeps, and only a
  caller that re-initializes every row afterwards may ask for that: a refit under `apply` or a
  trajectory loses the rows.
- The batch comes from the memory model (`gpap_row_bytes`, `cpp/src/calibrate.cpp`) and the batch
  rule (`size_rows`, `cpp/src/memory.cpp`; under the default budget on a measured device,
  `engine_batch` then cuts it to what fits beside the buffers the engine keeps), never from a
  runtime memory probe. Any change to that model changes the batch: re-validate it as
  [BENCHMARKING.md](docs/BENCHMARKING.md) §2 describes, and re-check dispatch.
- A CLEAN-mode launch restores the words it touched, so anything that reads state after the
  launch (assignments, satisfied-clause readout, selections, `recache_flush`) uses plain `apply`.
- A queued launch leaves every row at the baseline, so only a sweep that needs a flag or a count
  per set runs on it. It runs WAVE unless a kernel is pinned. A queued call copies the bitmap at
  its start and trusts one claim, `packed_clean_rows`, for the packed words, so every engine path
  that dirties a row drops it; never add a second claim ([ENGINE.md](docs/ENGINE.md) §6b,
  `tests/engine/test_queue.py`).
- A queued call launches full blocks wherever no deadline bounds a launch or its launches stop
  themselves at one (a device clock, `QueuedCall::run_jobs`); with no deadline its launches
  follow from its sets alone and repeat. A stopped launch finished the prefix its counter shows:
  read flags only there, resume a watchdog slice's stop from it, and never fold inside a block.
  Only a call that cannot stop (no device clock, or `GPAP_QUEUE_CLOCK=0`) under a budget or a
  watchdog brings back the clock's rule in `cpp/src/queue_blocks.hpp`
  (`tests/engine/test_queue_blocks.py`, `tests/engine/test_queue.py`). Each queued kernel is
  built twice (`bcp.py`, `_claim`): a launch with a deadline runs the build that stops, one
  without the plain build, which reads no clock; a change to the claim lands in both builds and
  in `bcp.cl` (`tests/engine/test_kernel_table.py`).
- `max_tuples` is a work budget. A per-width budget must give width 1 an explicit `0`, or the
  fallback silently caps the backbone (`pipeline.STAGE1_MAX_TUPLES`).
- Application code reads results through the selection API; the array accessors are copies for
  tests.
- The Python and C++ faces share their defaults as well as their loop
  (`tests/cli/test_cli_contracts.py`).
- The engine names no GPU library. Every device operation goes through
  `cpp/include/gpap/gpu_api.hpp`, and only `gpu_cuda.cpp` includes `cuda.h`.
- The Triton kernels are the reference and `cpp/kernels/bcp.cl` follows them: a change of
  behaviour in a kernel both implement lands in both, in one change
  ([OPENCL.md](docs/OPENCL.md), `tests/engine/test_opencl_backend.py`). A kernel the OpenCL plug
  does not list is refused by name, never replaced by another.
- On OpenCL the packed words and the trail may be held in pieces of whole rows
  (`Gpu::alloc_rows`). A kernel's row-buffer argument is declared with `GPAP_ROW_PARAMS` in
  `bcp.cl` and marked in the plug's `kSpecs`
  (`test_the_plugs_row_marks_match_bcp_cls_row_parameters`), at most three a kernel (a
  `static_assert`, `test_the_plugs_row_slots_and_piece_bounds_match_bcp_cl`), and a host
  transfer on one stays inside a piece (the plug refuses one that crosses). Every other buffer
  is one buffer under the limit: a per-row one is counted whole by the batch rule
  (`widest_whole`) or cut to what one buffer holds (`Device::rows_in_one_buffer`). A slip there
  is wrong only past the one-buffer limit, so it shows under `GPAP_OPENCL_MAX_BUFFER`
  (`tests/engine/test_opencl_pieces.py`).

Sampling and measurement:
- The batch is not part of the seed. Before comparing counts or rates across runs or machines,
  pin the batch and a single configuration (`--portfolio b8|b1|s1`).
- A change that should move no answer passes `gpap gate` ([BENCHMARKING.md](docs/BENCHMARKING.md)
  §3); rates alone are noisy.
- Optional self-checks bill their time to `phases_diag`, never to `phases`, so no rate depends on
  them.
- The `soft` configuration stays opt-in (`--allow-soft`): it fails the uniformity test. Claims
  about uniformity come only from Barbarik with its controls (`eval/uniformity/`).
- Directions that were measured and lost are listed in `docs/findings/INSIGHTS.md`; do not retry
  one without new evidence.

The evaluation:
- The TACAS 2027 submission's evaluation protocol is frozen at the paper's tag,
  `tacas27-artifact-rc1` ([PROTOCOL.md](docs/papers/tacas-27/PROTOCOL.md)): what the paper
  reports is that tag's. On main, engine and evaluation changes may move a budget or a batch;
  each one that does is logged in
  [RIVAL_FAIRNESS_FINDINGS.md](docs/findings/RIVAL_FAIRNESS_FINDINGS.md) §17, as are proposals
  to change the protocol itself.
- The rules that decide which cells a table counts live once, in
  `eval/artifact/paper_tables.py`; every table, figure and gate imports them. One row per
  encoder: never report the better of two encoders.

## Definition of done

- The code, its test and the one doc that owns the rule change together.
- `pytest -m "not gpu and not slow"` passes, and `pytest` on a machine with a GPU. Run
  `pytest tests/experiments` if you touched `eval/`, and `GPAP_BACKEND=opencl pytest` if you
  touched a kernel, the GPU socket or a plug.
- `gpap gate` (`--set wide` for the engine and kernels) says "same answers", or the PR says why not.
- `ruff check .` is clean.
- A performance claim comes with a measurement in `docs/findings/`;
  [BENCHMARKING.md](docs/BENCHMARKING.md) says how to take one.

## Proposing a change

Small fixes can go straight to a pull request. Open an issue first for anything that changes the
C ABI, a default, or the evaluation protocol.
