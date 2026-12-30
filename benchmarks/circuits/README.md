# Circuit benchmarks — provenance, licenses, citations

> **Reader:** anyone using or redistributing the circuit benchmarks — where each file comes from, its licence, and what to cite.

A few small circuits from the standard suites, the inputs of the tests, the examples and
`gpap gate`. The full sets GPAP was evaluated on are in the paper's repository
([docs/papers/](../../docs/papers/README.md)).

| files | suite | source | license / terms | cite |
|---|---|---|---|---|
| `bench/comb/` | ISCAS-85 | classic distribution | none stated | Brglez & Fujiwara, ISCAS 1985 |
| `bench/seq/s*.bench` | ISCAS-89 | classic distribution | none stated | Brglez, Bryan & Kozminski, ISCAS 1989 |
| `bench/seq/b*.bench` | ITC'99 (I99T), the plain variants | [cad-polito-it/I99T](https://github.com/cad-polito-it/I99T) | **EUPL-1.2** — text in [LICENSE-ITC99.EUPL-1.2.txt](LICENSE-ITC99.EUPL-1.2.txt), shipped because the licence requires it of a redistributor | Corno, Sonza Reorda & Squillero, *IEEE D&T* 17(3), 2000 |
| `epfl/div.aig` | EPFL combinational suite | [lsils/benchmarks](https://github.com/lsils/benchmarks) | MIT — notice in [epfl/LICENSE](epfl/LICENSE) | Amarù, Gaillardon & De Micheli, IWLS 2015 |

`s386` and `s526` differ in bytes from other published copies, but only in comments, whitespace and
line order. An EPFL circuit is combinational: conversion clamps to one cycle; pin a single output
(`--pin-outputs 1`), since pinning all outputs of an arithmetic block leaves almost no solution.
