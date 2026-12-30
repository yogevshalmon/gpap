# Kept cases of `gpap gate`

> **Reader:** whoever sees a `saved:` case in a gate's report, or wants to keep one.

Each case is a formula (`<name>.cnf.xz`) or a small circuit (`.bench`, `.aag`, `.aig`) and, in
`<name>.json`, the seed its inputs are drawn from, a circuit's cycles, and what it once showed.
Every run of `gpap gate` replays all of them. Keep a formula with
`gpap gate --save CASE NAME`, then say in its `showed` what went wrong.
