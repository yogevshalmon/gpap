# Third-party material

> **Reader:** anyone using or redistributing GPAP — which files here are not GPAP's own, their
> licences, and what to keep with them.

GPAP's own code and documentation are MIT ([LICENSE](LICENSE)). The `gpap` package and `libgpap`
contain no third-party code. Everything below keeps its own licence, which the MIT licence does
not cover.

## In this repository

Unmodified copies of their source.

| files | what | source | licence |
|---|---|---|---|
| `benchmarks/circuits/bench/seq/b*.bench` | 9 ITC'99 circuits (I99T, Politecnico di Torino) | [cad-polito-it/I99T](https://github.com/cad-polito-it/I99T) `8a2c3b5` | [EUPL-1.2](benchmarks/circuits/LICENSE-ITC99.EUPL-1.2.txt) |
| `benchmarks/circuits/epfl/` | one circuit of the EPFL combinational suite | [lsils/benchmarks](https://github.com/lsils/benchmarks) `82d8cc6` | [MIT](benchmarks/circuits/epfl/LICENSE) |
| `benchmarks/sampling/` | 3 SAT-sampling instances (Sketch problems) | `Benchmarks/` of [QuickSampler](https://github.com/RafaelTupynamba/quicksampler) `f9a3e09` | [BSD-3-Clause](benchmarks/sampling/LICENSE-QuickSampler.BSD-3-Clause.txt) |
| `benchmarks/circuits/bench/comb/`, `benchmarks/circuits/bench/seq/s*.bench` | ISCAS-85 and ISCAS-89 circuits | the classic `.bench` distribution | none stated |

- **None stated:** neither the files nor their distributors give a licence. They are standard
  research benchmarks, kept as test inputs; if you hold rights in one and want it removed, open an
  issue.
- **ITC'99 is copyleft (EUPL).** Redistribute those circuits under the EUPL, with its text and the
  notices inside the files.
- **One patch quotes the code it changes.** `scripts/cmsgen_gpap_eval.patch` quotes CMSGen's
  `src/main.cpp` and `src/main.h` (MIT, [notice below](#cmsgen-notice)).

## Fetched by scripts, not redistributed

Each is pinned to a commit, a package build or a SHA-256.

| component | script | upstream | licence |
|---|---|---|---|
| ABC, the optional circuit encoder | `scripts/build_abc.sh` | [berkeley-abc/abc](https://github.com/berkeley-abc/abc) `bcfdf59` | University of California, permissive (`copyright.txt`) |
| CMSGen, for `gpap bench` | `scripts/build_cmsgen.sh` | [meelgroup/cmsgen](https://github.com/meelgroup/cmsgen) `8210aa9` | MIT |
| PoCL, LLVM, ocl-icd, clinfo and Oclgrind, installed with micromamba | `scripts/setup_opencl.sh` | conda-forge | each package's |
| the formulas of `gpap gate` | `gpap gate --fetch` | [benchmark-database.de](https://benchmark-database.de) | each formula's |

## In the Docker image

The image built from `Dockerfile` redistributes what it installs, each under its own licence:

| component | licence |
|---|---|
| Ubuntu 24.04 packages (Python 3.12, g++, cmake, git, …) | each package's, under `/usr/share/doc/<package>/copyright` |
| Triton, with NVIDIA's `ptxas` and CUDA headers in its wheel, and the other Python packages | Triton MIT, `ptxas` and the headers NVIDIA's; `/opt/gpap-image/pip-freeze.txt` lists the packages |
| ABC, from the commit above | as above |

## Dependencies you install

- **Python:** NumPy (BSD-3-Clause); for the tests, python-sat and pytest (MIT).
- **To build:** Triton (MIT), which bundles NVIDIA's `ptxas` and CUDA headers under NVIDIA's
  licence; CMake; a C++17 compiler.
- **To run:** the NVIDIA driver (`libcuda`), under NVIDIA's licence.

The random-number generators in `cpp/src/sample.cpp` and `cpp/kernels/bcp.py` re-implement
xoshiro256** and splitmix64 (Blackman and Vigna, public domain).

Citing a benchmark suite: [benchmarks/circuits/README.md](benchmarks/circuits/README.md) and
[benchmarks/sampling/README.md](benchmarks/sampling/README.md) list the papers.

## CMSGen notice

For the lines of CMSGen quoted in `scripts/cmsgen_gpap_eval.patch`:

    src/main.cpp: Copyright (c) 2010-2015 Mate Soos
    src/main.h:   Copyright (c) 2016, Mate Soos

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in
    all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
    THE SOFTWARE.
