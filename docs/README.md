# GPAP documentation

> **Reader:** everyone — which document answers what you want to do.

## Using GPAP

| you want to… | read |
|---|---|
| check assumption sets, probe literals, mine or shorten clauses, change a live formula, from Python | [PYTHON_API.md](PYTHON_API.md) |
| the same from C or C++, or embedded in a solver | [../cpp/README.md](../cpp/README.md) |
| start from working code | [../examples/](../examples/) and [../cpp/examples/](../cpp/examples/) |
| sample solutions of a CNF formula or a circuit | [SAMPLING.md](SAMPLING.md) |
| run GPAP in Docker, with nothing else to install | [DOCKER.md](DOCKER.md) |
| understand how the engine works and what it guarantees | [ENGINE.md](ENGINE.md) |
| run the engine through OpenCL instead of CUDA | [OPENCL.md](OPENCL.md) |
| measure GPAP without fooling yourself | [BENCHMARKING.md](BENCHMARKING.md) |

## Changing GPAP

| you want to… | read |
|---|---|
| build, test, follow the conventions, know where a fact belongs | [../CONTRIBUTING.md](../CONTRIBUTING.md) |
| show that a change moved no answer (`gpap gate`) | [BENCHMARKING.md](BENCHMARKING.md) §3 |
| know why the engine is built the way it is | [findings/INSIGHTS.md](findings/INSIGHTS.md) |

## Papers

[papers/](papers/README.md) lists the papers that use GPAP, each with its evaluation's repository
and its artifact.

## The research log: `findings/`

Every design decision in the code rests on a measurement, and the measurement lives here: the
date, the GPU, the numbers, and what was tried and lost. [findings/INSIGHTS.md](findings/INSIGHTS.md)
is the index; each `*_FINDINGS.md` file is one topic and opens with a status block saying what it
settles, when and where it was measured, and where the rule it justifies lives in the code. A
number from a finding holds for the date and the GPU it names. Files marked historical record
directions that were dropped; quote no rate from them.
