<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)"  srcset="docs/assets/wordmark/gpap_wordmark_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/wordmark/gpap_wordmark_light.png">
  <img src="https://raw.githubusercontent.com/yogevshalmon/gpap/v0.5.0/docs/assets/wordmark/gpap_wordmark_light.png" width="590"
       alt="GPAP — the wordmark beside the logo, a 3x3 grid of purple cells inside a chip die with gold pins">
</picture>

**GPU-Parallel (partial) Assignment Propagation**

Boolean constraint propagation (BCP) on the GPU: hand it a CNF formula and **thousands of
independent partial assignments**, and it propagates every one of them to its own fixpoint **in one
kernel launch**. A foundation for SAT on the GPU, and a library to build on.

[![CI](https://github.com/yogevshalmon/gpap/actions/workflows/ci.yml/badge.svg)](https://github.com/yogevshalmon/gpap/actions/workflows/ci.yml)
[![license MIT](https://img.shields.io/badge/license-MIT-8E5EFA?labelColor=2C125A)](LICENSE)
[![python 3.10+](https://img.shields.io/badge/python-3.10%2B-8E5EFA?labelColor=2C125A)](pyproject.toml)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-8E5EFA?labelColor=2C125A)](cpp/)
[![runtime: libcuda only](https://img.shields.io/badge/runtime-libcuda%20only-E4C470?labelColor=2C125A)](#install)

[**Docs**](docs/) · [**Python API**](docs/PYTHON_API.md) · [**C++ API**](cpp/README.md) · [**Engine
internals**](docs/ENGINE.md) · [**Sampling guide**](docs/SAMPLING.md) · [**Examples**](examples/) ·
[**Contributing**](CONTRIBUTING.md) · [**Papers**](docs/papers/README.md)

</div>

---

## What it is

**An engine.** GPAP takes one formula and any number of partial assignments and propagates each
one to its own BCP fixpoint, reporting whether it conflicted and, if not, what it implied. A second
entry point makes the decisions itself and runs a whole randomized decide-and-propagate trajectory
per row. The formula can change between calls: clauses are added and removed in place. The engine is
application-agnostic; everything else in this repository is built on it.

**Applications built on it today:**

- **[Batched assumption checking](#batched-assumption-checking)** (`AssumptionChecker`) answers
  "which of these sets of literals conflict, and what do they force?" for any number of sets.
- **[Literal probing](#literal-probing)** (`LiteralProbe`) finds every failed literal, or every
  conflicting pair or triple from a pool you choose.
- **[Entailed-clause mining](#entailed-clause-mining)** (`gpap mine`) proves clauses the formula
  already implies, so that later propagation becomes stronger.
- **[Clause vivification](#clause-vivification)** (`BCPEngine.vivify`) shortens clauses the formula
  implies, such as the clauses a solver has learned.
- **[Solution sampling](#solution-sampling)** (`gpap sample`) draws random solutions of a CNF or a
  circuit. Every sample is a real solution.

More applications are planned for future work — stay tuned!

**Design at a glance:**

- **No clause scanning.** A clause update is one `atomic_add` on a packed word, and its return
  value flags units and conflicts ([how](#how-it-works)).
- **K private jobs, one shared formula.** A row is the GPU state of one assignment. Rows never
  communicate, so there is nothing to serialize, and the batch is sized to the card and the formula.
- **A queue of work.** When only the verdicts are needed, a row that finishes one assignment takes
  the next inside the same launch, so no row waits for the slowest.
- **One library, two faces.** [`libgpap`](cpp/), with Python and C++ faces over one C ABI that
  give the same answers. It runs on the NVIDIA driver alone, and a solver can
  [embed it](cpp/README.md).

## How it works

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)"  srcset="docs/assets/animation/gpap_propagate_dark.gif">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/animation/gpap_propagate_light.gif">
  <img src="https://raw.githubusercontent.com/yogevshalmon/gpap/v0.5.0/docs/assets/animation/gpap_propagate_light.gif" width="675"
       alt="Animation of the core idea. On the left, an assignment drawn as a vine: a gold leaf per random decision, a green leaf per implied variable. On the right, the formula as a bunch of grapes, one row per clause. Propagation falsifies literals until a fixpoint; each clause collapses into one packed word; then the rows multiply, each propagating to its own fixpoint in the same launch.">
</picture>
</div>

Every row reads the same formula; only a few bytes per clause belong to each row, and that
footprint decides how many rows fit on the card. So a clause is never scanned:

1. **Negated occurrence lists.** Setting `l` true visits exactly the clauses where `~l` appears.
   Binary clauses live there as implication edges, with no per-row state.
2. **One packed word per longer clause, per row:** how many of its literals are still alive, and
   the sum of their indices.
3. **The sum trick.** At count 1 the sum *is* the surviving literal, so one `atomic_add` updates
   the clause and its return value reveals a unit or a conflict.
4. **The queue.** A row that is done puts back only the words it touched and takes the next
   assignment from a shared counter. Nothing is reset between assignments.

The details are in [`docs/ENGINE.md`](docs/ENGINE.md), the kernels in
[`cpp/kernels/bcp.py`](cpp/kernels/bcp.py).

## Install

You need Linux (WSL2 works), an NVIDIA GPU of compute capability 8.0 or newer (Ampere or later)
with its driver, cmake, a C++17 compiler and Python 3.10 or later.

```bash
git clone https://github.com/yogevshalmon/gpap.git && cd gpap
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[build]"    # python side + triton, which compiles the kernels
scripts/build_core.sh        # the engine core, libgpap.so (cmake + a C++17 compiler; no CUDA toolkit)
pip install -e ".[dev]"      # + pytest, ruff, python-sat
gpap info                    # device, kernels, encoder, power-limit warning
```

The kernels are compiled for one GPU architecture: rebuild when you move to another card
generation (the loader names the mismatch). To skip the toolchain, run GPAP in Docker:
[docs/DOCKER.md](docs/DOCKER.md).

A first run: a three-variable formula to check by hand, then 200,000 assumption sets.

```bash
python examples/check_assumptions.py
```

> [!IMPORTANT]
> The default backend, and sampling, need an NVIDIA GPU. Everything but sampling also runs through
> OpenCL, on other GPUs and, for testing, on a CPU: [docs/OPENCL.md](docs/OPENCL.md).

## Quickstart: Python

```python
from gpap.engine import AssumptionChecker, LiteralProbe

# Propagate many assumption sets at once (DIMACS literals)
checker = AssumptionChecker("formula.cnf")
r = checker.check_assumptions([[1, -2, 3], [-1, 2, -3], [4]])
r["conflict"]                 # (n,) bool: did propagation refute the set?
r["num_propagated"]           # (n,) how many literals each set implied

# Probe every literal, again and again until none fails
probe = LiteralProbe.from_file("formula.cnf")
units = probe.fixpoint().units     # the literals this proves

# Sample solutions of a CNF, projected on its support (`c ind` lines if present)
import gpap
samples, info = gpap.sample("formula.cnf", n=50_000)
samples.shape                 # (50000, S) uint8; column j is DIMACS variable info["cols"][j]
```

Pass any number of assumption sets. They are split into GPU-sized launches internally and returned
in input order. [`docs/PYTHON_API.md`](docs/PYTHON_API.md) says which call answers which question,
and [`examples/`](examples/) has runnable scripts for checking, probing and mining, and sampling.

## Quickstart: CLI

```bash
gpap mine formula.cnf --width 1 2 --pool all --seconds 10 --out stronger.cnf
gpap sample formula.cnf -n 50000 --out samples.out --stats run.json
gpap sample b10.bench --cycles 25 -n 50000 --out stim.out   # unroll, sample, write input stimuli
gpap circuit2cnf benches/ cnf_out/ --cycles 25 --pin-outputs 1
```

## Quickstart: C++

The same library, as a C ABI (`gpap/gpap.h`) plus a header-only C++ layer (`gpap/gpap.hpp`).

```cpp
#include <gpap/gpap.hpp>

gpap::AssumptionChecker checker("formula.cnf");            // the engine
gpap::CheckResults r = checker.check({{1, -2, 3}, {-1, 2, -3}}, /*assignments=*/true);
bool refuted = r.conflict(0);
gpap::Value x3 = r.value(1, 3);                            // True / False / Free after BCP

gpap::Prober prober("formula.cnf");                        // applications on it
gpap::Probe failed = prober.fixpoint();                    // failed.clause(i): a proved unit

gpap::Sampler sampler("formula.cnf");
gpap::Solutions sols = sampler.sample(100000);             // 100k satisfying assignments
```

```cmake
find_package(gpap REQUIRED)     # after `cmake --install build --prefix <dir>`
target_link_libraries(my_solver PRIVATE gpap::gpap)
```

`gpap::Engine` exposes both entry points directly, for building a loop of your own. Examples are
in [`cpp/examples/`](cpp/examples/), and the full API is in [`cpp/README.md`](cpp/README.md).

## Applications

### Batched assumption checking

This is the engine's first entry point, exposed directly. `AssumptionChecker` takes any number of
assumption sets and returns, for each one, whether it conflicts, how many literals it implied and,
on request, its full assignment. See
[`examples/check_assumptions.py`](examples/check_assumptions.py).

### Literal probing

`LiteralProbe` checks every k-subset of a literal pool within a budget. A set that conflicts proves
a clause: the negation of its literals. `fixpoint()` probes the single literals, adds what each
failed one proves, and repeats until no literal fails. Unless a budget cuts it short, the result
depends only on the formula, not on the GPU or the batch.

### Entailed-clause mining

`gpap mine` runs those probes over chosen widths under a work budget and writes the clauses they
prove. Width 1 gives the BCP-visible backbone. Every clause found is entailed, so adding them leaves
the solution set exactly unchanged and makes later propagation stronger. See
[`examples/mine_clauses.py`](examples/mine_clauses.py).

### Clause vivification

`vivify` takes clauses the formula implies, tries to drop each literal, and returns the literals to
keep. The shortened clauses are implied too. It can also put them in place of the engine's own
clauses and report which clauses the propagation used, so that a solver can drop learned clauses
that go unused. See [`cpp/examples/vivify.cpp`](cpp/examples/vivify.cpp).

### Solution sampling

Each row of a launch runs one randomized decide-and-propagate trajectory. A trajectory either
reaches a full assignment, which is a model by construction, or conflicts and is discarded. The
sampler handles projected CNF and circuits (`.bench` and AIGER), which it unrolls and encodes
itself, and it mines the formula first. The library makes no uniformity claim. Every option, a
recorded run and how to read its statistics: [`docs/SAMPLING.md`](docs/SAMPLING.md). See
[`examples/sample_solutions.py`](examples/sample_solutions.py).

## Contributing

The tests, the repository layout, the conventions and how to propose a change:
[`CONTRIBUTING.md`](CONTRIBUTING.md).

## Measuring GPAP, and papers

- [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md): how to measure GPAP.
- `gpap gate`: in a checkout, does a change keep every answer?
- `gpap bench`: benchmark a glob of instances, optionally against CMSGen
  (`scripts/build_cmsgen.sh`).
- [`docs/papers/`](docs/papers/README.md): papers that use GPAP, each with its evaluation in a
  repository of its own. The first is accepted at TACAS 2027 and will appear in its proceedings;
  its preprint is [arXiv:2610.28805](https://arxiv.org/abs/2610.28805).

## Citation and licence

To cite GPAP, cite the paper, *SAT Sampling at Scale via GPU-based Boolean Constraint
Propagation* ([arXiv:2610.28805](https://arxiv.org/abs/2610.28805)), to appear at TACAS 2027.
[`CITATION.cff`](CITATION.cff) holds the entry, and GitHub's "Cite this repository" button reads
it. GPAP is under the MIT licence ([`LICENSE`](LICENSE)). Benchmark files and quoted upstream code
keep their own licences: see [`THIRD_PARTY.md`](THIRD_PARTY.md).

<div align="center">
<br>
<picture>
  <source media="(prefers-color-scheme: dark)"  srcset="docs/assets/animation/gpap_idle_wake_dark.gif">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/animation/gpap_idle_wake_light.gif">
  <img src="https://raw.githubusercontent.com/yogevshalmon/gpap/v0.5.0/docs/assets/icon_wake/gpap_icon_wake_256.png" width="96"
       alt="The GPAP chip mark, its nine cells blinking">
</picture>
</div>
