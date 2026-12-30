# CNF sampling benchmarks — provenance, license, citations

> **Reader:** anyone using or redistributing the CNF sampling benchmarks — where they come from, their licence, and what to cite.

Three formulas of the `sk_` family of the standard sampling suite: constraints blasted from
[Sketch](https://people.csail.mit.edu/asolar/) synthesis problems. They are inputs of the tests and
of `gpap gate`; `10.sk_1_46.cnf` is the examples' default. The other 26 that GPAP was evaluated on
are in the paper's repository ([docs/papers/](../../docs/papers/README.md)).

- Source: the `Benchmarks/` folder of [QuickSampler](https://github.com/RafaelTupynamba/quicksampler)
  at commit `f9a3e0996710303fe0d9fc2b2e795a0557c18f0b`, byte-identical. That repository is licensed
  BSD-3-Clause (notice in
  [LICENSE-QuickSampler.BSD-3-Clause.txt](LICENSE-QuickSampler.BSD-3-Clause.txt)); the files
  carry no notice of their own, and the suite's original authors state no licence.
- Suite: Chakraborty, Meel & Vardi, *A Scalable and Nearly Uniform Generator of SAT
  Witnesses*, CAV 2013. Sampling use: Dutra, Laeufer, Bachrach & Sen, *Efficient Sampling
  of SAT Solutions for Testing*, ICSE 2018 (QuickSampler).
- **`c ind <v...> 0` lines** carry each formula's independent support. GPAP samples exactly that
  projection; the parser keeps them (`gpap.engine.read_dimacs`) and `gpap sample` reads them by
  default.
