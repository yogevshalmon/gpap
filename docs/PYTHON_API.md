# The GPAP Python API — a map

> **Reader:** Python users choosing where to enter the API — the tiers, the conventions every public surface follows, and the engine's contract.

What the tiers are, which one to use, and the conventions that hold everywhere. The reference
documentation is the docstrings (every public module, class and method carries one); this page
says where to look. C++ consumers get the same map in [`cpp/README.md`](../cpp/README.md) — the
two APIs are faces of one engine, `libgpap`.

## The tiers

```
gpap.sample(path, n)                       tier 0 — one call, samples out
│
├── gpap.sampling                          tier 1 — the one-call faces
│     pipeline.sample_file / sample_clauses    the full e2e sampling flow (ELS, mining,
│     GPUSampler                               warmup, portfolios, contract-timed run)
├── gpap.engine.AssumptionChecker              "propagate THESE assumption sets"
├── gpap.engine.LiteralProbe                   "probe every k-subset of this literal pool"
├── gpap.mining                                an application on LiteralProbe: the clauses
│                                                a formula already entails
│
├── gpap.engine.BCPEngine / CnfFormula     tier 2 — the engine primitive
│     reset(K) / apply_and_propagate / check_sets / vivify / run_trajectory + selection readout
│
└── gpap.engine._core                      tier 3 — private ctypes binding
      └── libgpap (cpp/) — the ONE implementation; C++ callers enter at <gpap/gpap.hpp>
```

Use the lowest-numbered tier that answers your question. Sampling: `gpap.sample()` or the
pipeline. Checking assumption sets: `AssumptionChecker`. Combinatorial probing (failed literals,
entailed clauses, backbones, lookahead): `LiteralProbe`; `gpap.mining` is a worked application
on it. A new application (your own decide/propagate loop, a different readout): `BCPEngine`,
the tier the one-call faces are written on. Tier 3 is private: its surface tracks the C ABI.

## Conventions that hold on every public surface

- **Literals are DIMACS**: `+v` true, `-v` false, 1-based, exactly the numbers in the file. The
  internal 2N index scheme (`+v -> 2(v-1)`, `-v -> 2(v-1)+1`) appears only on `BCPEngine`'s raw
  `apply_and_propagate`, where it is documented.
- **Nobody names K.** Every face sizes its batches from the formula and the GPU
  (`gpap.engine.calibrate`, binding the model in `cpp/src/calibrate.cpp`). Overrides exist for
  measurement (`k_cap`, `pin_batch`, `chunk`), not for normal use. The knobs for normal use are
  memory: `gpap.set_mem_limit("8G")` caps what GPAP holds on the GPU, `gpap.set_mem_reserve("2G")`
  sets what it leaves free (1 GiB by default), and `gpap.engine.memory()` reports both
  ([ENGINE.md](ENGINE.md) §7). A batch that fits no row raises `MemoryError`, and so does an
  allocation that would leave less than half the reserve free.
- **CUDA + a built `libgpap` are required** (`scripts/build_core.sh`; verify with `gpap info`).
  There is no CPU execution path. `gpap.engine.core_available()` is the programmatic check
  (a stale library raises `LibraryVersionError` there). Under `GPAP_BACKEND=opencl` mining and
  checking run on an OpenCL device instead ([OPENCL.md](OPENCL.md)).
- **A device is a number**: `device=` is a device of the backend `GPAP_BACKEND` names, 0 by
  default, as in the C ABI; `gpap info` and `gpap.engine.device_info()` list them.
- **Return types**: numpy arrays everywhere, in host memory, as the C++ face returns vectors.
- **Errors**: a packed layout pinned too narrow raises `ValueError`; a missing or stale
  library raises with the build instructions; out-of-range literals raise before any GPU work.
- **`__all__` is the contract.** What `gpap`, `gpap.engine` and `gpap.sampling` export is the
  supported API; anything reached another way may change without notice.

## The engine contract (what tier 2 guarantees)

Two entry points, defined once in [`gpap/engine/__init__.py`](../gpap/engine/__init__.py) and
mirrored by the C++ tiers in [`cpp/include/gpap/gpap.hpp`](../cpp/include/gpap/gpap.hpp):

1. **Batched assumption checking** — `reset(K)` + `apply_and_propagate(...)`, or the packaged
   `check_sets(flat_lits, offsets)` whose chunk loop runs in the core (`cpp/src/check.cpp`) so
   every face validates, chunks and pads identically. `vivify(flat_lits, offsets)` takes clauses
   the formula implies in the same shape and returns which literals each can lose
   ([findings/VIVIFY_FINDINGS.md](findings/VIVIFY_FINDINGS.md) §9: which rule to choose). With
   `replace=ids` it puts each shortened clause in place of the engine's own, and with `mark=n` it
   numbers the clauses it used, which `clause_marks()` reads ([ENGINE.md](ENGINE.md) §3).
2. **Fused trajectory sampling** — `run_trajectory(...)`: the whole randomized
   decide+propagate loop in one launch per chunk.

The formula can change in place: `update_clauses(remove=ids, add=clauses)`, on `BCPEngine` and
`LiteralProbe`, removes clauses by the ids `clause_ids()` lists and adds DIMACS ones
(`LiteralProbe.add_clauses` only adds). The engine then answers as one built on the clauses it now
has, with every literal fixed before still assumed, whatever clause had fixed it. The rows go with
each call, so pass clauses in batches ([ENGINE.md](ENGINE.md) §3). `clause_ids(start)`, and on
`BCPEngine` `clause_marks(start)`, read only the clauses from an id on.

`LiteralProbe.fixpoint(budget=None)` runs width 1 to its fixpoint in the core
(`gpap_probe_fixpoint`, the loop the C++ face shares): every free literal probed, the negation of
each failed one folded in, until no free literal fails. It returns a `FixpointResult`: the
`failed` literals in the order found, their `units`, the probes, passes and folds, and
`exhausted` when the fixpoint was reached. `marked` counts the probes answered without a
propagation, because another probe had already shown the literal cannot fail; rows race for
those, so it varies from run to run, as `launches` does on a GPU whose kernel watchdog sizes
launches by the clock. Afterwards the probe's baseline is the fixpoint's
root. The root is unique, and the failed list is a function of the formula: the same on every
device and batch, unless the budget cuts the call ([ENGINE.md](ENGINE.md) §3).

Everything else is readout. Hot paths use the selection API (`make_pair_mask` +
`select_complete` + `var_bits` / `check_sound` — counts and small matrices cross the bus, never
row state); the array accessors (`assignment`, `conflict`, `active`) are copies for tests and
off-hot-path consumers.

BCP fixpoints are confluent, so kernel and chunking choices change speed but never answers on
surviving rows (a conflicted row's non-`conflict` fields are snapshots — see
`AssumptionChecker.check_assumptions`). The kernels are A/B'd against a pure-Python reference
BCP (`tests/reference/bcp.py`), the formula builder against `tests/reference/formula.py`, and
every emitted model is externally verifiable.

## Runnable starting points

| you want | start from |
|---|---|
| samples from a CNF / circuit | [`examples/sample_solutions.py`](../examples/sample_solutions.py), `gpap sample` |
| assumption checking | [`examples/check_assumptions.py`](../examples/check_assumptions.py) |
| entailed-clause mining | [`examples/mine_clauses.py`](../examples/mine_clauses.py), `gpap mine` |
| C++ | [`cpp/examples/`](../cpp/examples/) (tier 1 + raw C ABI) |

How the engine works: [`ENGINE.md`](ENGINE.md). Measurement protocol:
[`BENCHMARKING.md`](BENCHMARKING.md). Settled results: [`findings/INSIGHTS.md`](findings/INSIGHTS.md).
The documentation tree: [`README.md`](README.md).
