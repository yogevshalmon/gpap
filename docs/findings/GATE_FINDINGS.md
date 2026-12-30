# What `gpap gate` catches, and what it costs

> **Reader:** contributors: how far to trust a "same answers", and why each call and setting is in the gate.
>
> **Status:** version 1, answers only (issue 135). Speed is not compared yet.
> **Measured:** 2026-12-29 on a laptop's RTX 4080 (12 GB, WSL2), CUDA, and OpenCL through PoCL's
> CUDA driver, on the branch that adds the gate, from main `8cf876a`; the wide set on A100s (40 GB).
> **Rule lives in:** `gpap/gate/compare.py` (what a call shows), `gpap/gate/worker.py` (the calls),
> `gpap/gate/cases.py` (their inputs and sizes), `gpap/gate/run.py` (the settings, the verdict).

## 1. Two versions that differ by a comment

Status 0: 35 formulas, 100 random cases, 4 kept ones and all ten settings, 1,555 calls the same (18 of
them refused by rule: nine random formulas hold an empty clause, where vivification has no answer),
in 17 minutes. The two default runs take 3 minutes each and the settings 11. In 25 calls neither
version fitted a setting's small memory or small buffers, and the last line says so. No setting
reached the 16 formulas over 100,000 clauses.

The wide set, without the settings: 192 formulas of up to 32.8 million clauses, 100 random cases and
the 4 kept ones, 3,262 calls the same. In 16 shares that is two hours of one A100.

## 2. Thirteen planted mistakes

Each is a slip under a rule that breaks silently (CONTRIBUTING.md), planted alone in a copy of the
sources, against the correct version: the cases where a call differed or failed, of 100 random
formulas, 35 fixed ones and 4 kept in the repository. "Reference" is the number of cases where the
pure-Python propagator, which knows no other version, saw it too. All thirteen are caught.

| planted mistake | random | fixed | kept | seen by | reference |
|---|---|---|---|---|---|
| 1. parallel kernel: one lane never forces a literal | 65 | 32 | 2 | every call but `encode` | 47 |
| 2. the same in the OpenCL kernel alone, for one clause in 64 | 74 | 16 | 2 | every call there, under `opencl` | none |
| 3. a plain launch leaves its rows called clean | 11 | 0 | 4 | `apply` | 4 |
| 4. the in-place restore misses a literal of each group | 2 | 0 | 4 | eight calls, then given up | 6 |
| 5. the packed word's sum field one bit short | 77 | 33 | 3 | every call but `encode` | 72 |
| 6. a clause added to a live engine with one literal negated | 90 | 22 | 4 | `live`, `mine` | 61 |
| 7. the fixpoint does not fold one literal of a block | 12 | 14 | 3 | `fixpoint`, `mine` | none |
| 8. vivification never leaves a single literal | 51 | 22 | 4 | `vivify`, `live` | 52 |
| 9. a stopped launch resumes one set late | 61 | 18 | 3 | ten calls, under `resume` | none |
| 10. mining drops one clause in 64 | 21 | 10 | 2 | `mine` | none |
| 11. the .bench encoder writes an XOR gate one clause short | 0 | 0 | 1 | `encode` | none |
| 12. the full readout leaves out the last literal | 84 | 20 | 3 | `rows`, `apply`, `mine` | 87 |
| 13. the simple kernel draws a polarity from another bit | 9 | 2 | 3 | the sampler, under `simple-kernel` | none |

Mistakes 3 and 4 break the device. After nine lost workers a side is given up, with 190 and 74 of
its 1,555 calls made. The settings were run only for 2, 9 and 13, whose code nothing else runs.

- **Three of them changed the gate.** Mistake 3 was missed at first: rows wrongly called clean show
  only on an engine that has run before, so `apply` runs the queue, a plain launch and the queue
  again. So was 11: no circuit had an XOR gate, and now one with every row of every gate's truth
  table is kept. After 4 every later call of its process failed, so a worker stops at a GPU fault.
- **The reference sees what makes an answer wrong, not every change.** A clause mining leaves out,
  or a fold put off, still gives a sound answer; only the comparison sees it.

## 3. What it has found in gpap

Mining with `drop="derivable"` can ask the host for more memory than it has, after it has proven its
clauses: `_derivable_mask` (`gpap/mining.py`) reads a whole assignment back for each literal of each
clause. On the random formula 7:707 (300,000 variables) that was 299,867 sets, 167.6 GiB, and
a `MemoryError` (issue 140). The gate tries fewer candidates on such formulas; the library is
unchanged.

## 4. What it does not show

- On the largest formulas a search for failed literals stops after a number of probes that falls
  with the formula's size, the same in both versions. The report counts the searches it cut: none in
  the quick set, 19 in the wide one. Without the bound, on an A100, a formula of 24.9 million
  clauses took 200 µs a probe, some 48 minutes for its 14.3 million literals, and another's fixpoint
  took 851 s of the 900 a call may take. The first still needs 408 and 497 s for its two searches: a
  slower GPU wants a longer `--timeout`.
- The planted mistakes are ones we thought of, and most are gross; a rarer one needs more seeds.
- Which kernel builds ran is not reported, so a build no case reaches is not named. Nor is a call
  that gave the same answer with another batch, or on another kernel.
- A sequence of calls on one engine is fixed (`live`, `apply`), never drawn at random.
- Clause marks (`mark`, `clause_marks`) have no call.
