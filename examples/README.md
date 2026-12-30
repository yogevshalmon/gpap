# Examples

> **Reader:** anyone looking for working code to start from, in Python, C++ or C.

Runnable programs for both faces of GPAP. They need a built `libgpap` (`scripts/build_core.sh`;
`gpap info` checks) and a GPU: CUDA for the sampling ones, and the others also run through OpenCL
([docs/OPENCL.md](../docs/OPENCL.md)).

## Python

```bash
python examples/check_assumptions.py [formula.cnf]   # propagate many assumption sets at once
python examples/mine_clauses.py [formula.cnf]        # probe, then prove clauses the formula entails
python examples/sample_solutions.py [formula.cnf]    # sample a CNF's solutions
```

All default to `benchmarks/sampling/10.sk_1_46.cnf`, so they run bare.

## C and C++

Built into `build/` by the library's CMake:

```bash
./build/gpap_assumptions [formula.cnf]                             # gpap::AssumptionChecker
./build/gpap_probe formula.cnf [width [add] | fixpoint]            # gpap::Prober
./build/gpap_vivify formula.cnf clauses.cnf [--window N] [--prefix] [--seconds S]   # Engine::vivify
./build/gpap_sample formula.cnf [n] [seed] [out.txt]               # gpap::Sampler
./build/gpap_c_api [formula.cnf]                                   # plain C, the raw ABI
```

Sources: [`../cpp/examples/`](../cpp/examples/); start with the C++ ones — `gpap.hpp`'s tier 1
needs no knowledge of the engine. [`c_api.c`](../cpp/examples/c_api.c) is the reference for
`gpap/gpap.h` (DIMACS literals, except the internal indices `gpap_engine_apply` takes; 0-based
variables, caller-owned buffers, `gpap_status` returns) and for binding from another language.

Embedding: [`embed/`](../cpp/examples/embed/) builds libgpap static inside a host project, and
[`host_plug.cpp`](../cpp/examples/host_plug.cpp) runs the engine on a host's own GPU layer.

## What only `c_api.c` does

Pick a batch size: everywhere else the library sizes the batch to the card and the formula, picks
the propagate kernel and splits the work into launches. `K` is tunable (`SampleOptions::k`,
`GPUSampler(k_cap=...)`) but not needed unless benchmarking:
[`docs/BENCHMARKING.md`](../docs/BENCHMARKING.md).
