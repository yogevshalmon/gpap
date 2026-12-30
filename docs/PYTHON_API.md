# The GPAP Python API — a map

> **Reader:** Python users choosing where to enter the API — which call answers which question, the conventions every public surface follows, and the engine's contract.

Which call to use, and the conventions that hold everywhere. The reference
documentation is the docstrings (every public module, class and method carries one); this page
says where to look. C++ consumers get the same map in [`cpp/README.md`](../cpp/README.md) — the
two APIs are faces of one engine, `libgpap`.

## The map

| you want to… | call | example |
|---|---|---|
| check many assumption sets | `gpap.engine.AssumptionChecker` | [`check_assumptions.py`](../examples/check_assumptions.py) |
| find every failed literal, or every conflicting pair or triple from a pool | `gpap.engine.LiteralProbe`: `fixpoint`, `probe` | [`mine_clauses.py`](../examples/mine_clauses.py) |
| mine clauses the formula already entails | `gpap.mining.mine_entailed`, `gpap mine` | [`mine_clauses.py`](../examples/mine_clauses.py) |
| shorten clauses the formula implies | `BCPEngine.vivify` | in C++: [`vivify.cpp`](../cpp/examples/vivify.cpp) |
| add or remove clauses in place | `update_clauses`, on `BCPEngine` and `LiteralProbe` | adding, in C++: [`probe.cpp`](../cpp/examples/probe.cpp) |
| sample solutions of a CNF or a circuit | `gpap.sample`, `gpap.sample_circuit`, `gpap sample` | [`sample_solutions.py`](../examples/sample_solutions.py) |
| write a loop of your own | `gpap.engine.BCPEngine` over a `CnfFormula` | |
| cap the GPU memory | `gpap.set_mem_limit`, `gpap.set_mem_reserve` | |

`BCPEngine` is the engine itself; `AssumptionChecker`, `LiteralProbe`, `gpap.mining` and
`gpap.sampling` are built on the same engine. Use the most specific one that answers your question.
Below them all, `gpap.engine._core` is the private ctypes binding to `libgpap` (`cpp/`), the one
implementation; its surface tracks the C ABI.

From clauses in memory: `AssumptionChecker.from_clauses(nv, clauses)`, `LiteralProbe(nv, clauses)`,
or `f = CnfFormula(); f.init_formula(nv, clauses); eng = BCPEngine(f)`.

## Conventions that hold on every public surface

- **Literals are DIMACS**: `+v` true, `-v` false, 1-based, exactly the numbers in the file. Two
  exceptions. The internal index of a literal (`+v -> 2(v-1)`, `-v -> 2(v-1)+1`;
  `ext_lit_to_lit_index`) is what `BCPEngine.apply_and_propagate` takes and what the columns of
  every `assignment` are. Arguments that name variables, not literals (`support`, `order`, the
  `cols` of `BCPEngine.var_bits`), are 0-based; `info["cols"]` and `write_samples` use DIMACS
  numbers.
- **Nobody names K, the batch size.** Every face sizes its batches from the formula and the GPU
  (`gpap.engine.calibrate`, binding the model in `cpp/src/calibrate.cpp`). Overrides exist for
  measurement (`k_cap`, `pin_batch`, `chunk`), not for normal use. The knobs for normal use are
  memory: `gpap.set_mem_limit("8G")` caps what GPAP holds on the GPU, `gpap.set_mem_reserve("2G")`
  sets what it leaves free (1 GiB by default), and `gpap.engine.memory()` reports both
  ([ENGINE.md](ENGINE.md) §7). A batch that fits no row raises `MemoryError`, and so does an
  allocation that would leave less than half the reserve free.
- **A built `libgpap` and a GPU are required** (`scripts/build_core.sh`; `gpap info` checks both).
  There is no CPU path on CUDA. In a program, `gpap.engine.core_available()` says the library loads
  (a stale one raises `LibraryVersionError`) and `device_count()` that it sees a device. Everything
  but sampling also runs under `GPAP_BACKEND=opencl` ([OPENCL.md](OPENCL.md)).
- **A device is a number**: `device=` is a device of the backend `GPAP_BACKEND` names, 0 by
  default, as in the C ABI; `gpap info` and `gpap.engine.device_info()` list them.
- **Return types**: numpy arrays everywhere, in host memory, as the C++ face returns vectors.
- **Errors**: a packed layout pinned too narrow raises `ValueError`; a missing or stale
  library raises with the build instructions; out-of-range literals raise before any GPU work.
- **`__all__` is the contract.** What `gpap`, `gpap.engine`, `gpap.mining` and `gpap.sampling`
  export is the supported API; anything reached another way may change without notice.

## The engine contract (what `BCPEngine` guarantees)

Defined once in [`gpap/engine/__init__.py`](../gpap/engine/__init__.py) and mirrored in C++ by
[`cpp/include/gpap/gpap.hpp`](../cpp/include/gpap/gpap.hpp):

1. **Batched checking** — `check_sets(flat_lits, offsets)`, whose loop runs in the core
   (`cpp/src/check.cpp`) so every face validates, splits and pads identically; or `reset(K)` +
   `apply_and_propagate(...)`, one set per row, to read the rows yourself.
2. **Fused trajectory sampling** — `run_trajectory(...)`: the whole randomized decide-and-propagate
   loop in one launch per chunk.

**Vivification.** `vivify(flat_lits, offsets)` takes clauses the formula implies, in the shape of
`check_sets`, and returns which literals each can lose. With `replace=ids` it puts each shortened
clause in place of the engine's own, and with `mark=n` it puts the number `n` on each clause of
three or more literals it used, which `clause_marks()` reads. Which rule to use and what each option
means: [ENGINE.md](ENGINE.md) §3.

**Changing the formula.** `update_clauses(remove=ids, add=clauses)`, on `BCPEngine` and
`LiteralProbe`, removes clauses by the ids `clause_ids()` lists and adds DIMACS ones. The engine
then answers as one built on the clauses it now has, with every literal fixed before still assumed,
whatever clause had fixed it. Each call frees the engine's rows, which the next one fills again, so
pass clauses in batches ([ENGINE.md](ENGINE.md) §3). `clause_ids(start)`, and on `BCPEngine`
`clause_marks(start)`, read only the clauses from an id on.

**The fixpoint.** `LiteralProbe.fixpoint(budget=None)` (a budget is a `ProbeBudget(seconds=...,
max_tuples=...)`) probes every free literal and folds in the negation of each failed one, until none
fails. It returns the `failed` literals and their `units`; `exhausted` says the fixpoint was
reached. Afterwards the probe starts from what it proved. Unless a budget cuts the call, the result
depends on the formula alone ([ENGINE.md](ENGINE.md) §3). To vivify on what it proved, give the
units to a `BCPEngine`: `eng.update_clauses(add=[[int(u)] for u in probe.fixpoint().units])`.

Everything else is readout. Hot paths use the selection API (`make_pair_mask` +
`select_complete` + `var_bits` / `check_sound` — counts and small matrices cross the bus, never
row state); the array accessors (`assignment`, `conflict`, `active`) are copies for tests and
off-hot-path consumers.

BCP fixpoints are confluent, so kernel and chunking choices change speed but never answers on
surviving rows (a conflicted row's non-`conflict` fields are snapshots — see
`AssumptionChecker.check_assumptions`). The kernels are A/B'd against a pure-Python reference
BCP (`tests/reference/bcp.py`), the formula builder against `tests/reference/formula.py`, and
every emitted model is externally verifiable.

How the engine works: [`ENGINE.md`](ENGINE.md). Measurement protocol:
[`BENCHMARKING.md`](BENCHMARKING.md). Settled results: [`findings/INSIGHTS.md`](findings/INSIGHTS.md).
The documentation tree: [`README.md`](README.md).
