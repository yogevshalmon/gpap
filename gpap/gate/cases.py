"""A gate case: one formula, the inputs of every call made on it, and which calls those are.

The driver writes a case once and both sides read it, so the two never draw anything themselves:
their code may differ, their inputs may not. A case's inputs follow from its formula and its seed.

The calls a formula gets depend on its size. What bounds a call is always a COUNT; none of them
ever gets a time budget, under which two runs of one build would already differ.

An older version's runner reads what is written here and can no longer be changed. So an array of
the inputs is only ever added: none is renamed or given another meaning.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

#: Every call the gate makes, in the order a worker makes them (gpap/gate/worker.py says how).
CALLS = ("check", "rows", "apply", "probe1", "probe2", "probe3", "fixpoint", "vivify",
         "vivify_prefix", "marks", "mine", "update", "sample", "sample_simplified", "encode")

SETS = 20_000                   # more than the queue has rows, or the call runs in chunks instead
SET_WIDTH = 8
ROWS = 1000                     # sets whose whole rows are read back
POOL_VARS = 150                 # pairs over both literals of each
TRIPLES = 1 << 16
VIVIFY = 4096
VIVIFY_LEN = 256                # a clause's vivification takes time quadratic in its length, so
VIVIFY_WORK = 2_000_000         # the clauses of a call also stay under a sum of squared lengths
ADD = 900                       # clauses added to the live engine, in three steps
DROP = 30_000                   # clauses it was created with that go in them, a quarter at most
LIVE_PROBES = 2048
LIST_CLAUSES = 200_000          # above it, no call that holds the formula as Python lists
PROBE_WORK = 50_000_000_000_000 # above it too, a search over every literal stops after this many
                                # probes times clauses: a deep fixpoint ends, and on the largest
                                # formula a sweep is still more than one launch (2^20 sets)
SAMPLE_CLAUSES = 2_000_000
READBACK = 256 << 20            # bytes of one full readout
ROW_STATE = 2 << 30             # bytes of row state one plain launch may take


@dataclass
class Case:
    id: str                     # "random:<seed>:<i>", "formula:<hash>", "repo:..." or "saved:..."
    cnf: str
    inputs: str                 # the .npz this module wrote
    calls: "list[str]"
    answer: str = "unknown"     # "sat", "unsat" or "unknown"
    circuit: "list | None" = None       # [path, cycles] where the CNF came from a circuit
    clauses: int = 0
    left_out: "dict[str, str]" = field(default_factory=dict)    # call -> why it is not made

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Case":
        """A case out of a manifest. A field this version does not know is left out: the driver
        may be newer than the side that reads it."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def only(self, wanted) -> "Case":
        """The case with those of its calls that are in `wanted`."""
        return Case.from_dict({**self.as_dict(), "calls": [k for k in self.calls if k in wanted]})

    def without(self, why: "dict[str, str]") -> "Case":
        """The case without the calls in `why`, each with the reason it is not made. No call leaves
        a run any other way, so the report can name them all."""
        out = {k: why[k] for k in self.calls if k in why}
        return Case.from_dict({**self.only(set(self.calls) - set(out)).as_dict(),
                               "left_out": {**self.left_out, **out}})


def split(lits, off) -> "list[list[int]]":
    """Flattened literals and their offsets as one list per clause."""
    flat = np.asarray(lits).tolist()
    ends = np.asarray(off).tolist()
    return [flat[a:b] for a, b in zip(ends[:-1], ends[1:])]


def flatten(clauses) -> tuple:
    """The inverse of `split`: (int32 literals, int64 offsets)."""
    off = np.zeros(len(clauses) + 1, dtype=np.int64)
    np.cumsum([len(c) for c in clauses], out=off[1:])
    return np.array([l for c in clauses for l in c], dtype=np.int32), off


def read_flat(path) -> tuple:
    """(variables, int32 literals, int64 offsets) of a DIMACS file, without a Python object per
    clause: formulas here run to tens of millions of them. Clauses are 0-terminated tokens, not
    lines; a `%` line ends the file, as in SATLIB's."""
    text = Path(path).read_bytes()
    head = re.search(rb"^p\s+cnf\s+(\d+)\s+(\d+)[^\n]*\n?", text, re.M)
    if head is None:
        raise ValueError(f"{path}: no `p cnf` line")
    body = text[head.end():]
    end = re.search(rb"^%", body, re.M)
    if end is not None:
        body = body[:end.start()]
    if re.search(rb"^c", body, re.M):
        body = re.sub(rb"^c[^\n]*\n?", b"", body, flags=re.M)
    tokens = np.fromstring(body.decode("ascii"), dtype=np.int32, sep=" ")
    stops = np.flatnonzero(tokens == 0)
    lits = tokens[tokens != 0]
    off = np.zeros(len(stops) + 1, dtype=np.int64)
    off[1:] = stops - np.arange(len(stops))
    nv = max(int(head.group(1)), int(np.abs(lits).max()) if lits.size else 0)
    return nv, lits[:off[-1]], off


def _distinct(rng, used, n, w):
    """(n, w) variables out of `used`, no variable twice in a row."""
    if len(used) <= 64:
        return used[np.argsort(rng.random((n, len(used))), axis=1)[:, :w]]
    m = rng.integers(0, len(used), size=(n, w))
    while True:
        s = np.sort(m, axis=1)
        again = (s[:, 1:] == s[:, :-1]).any(axis=1)
        if not again.any():
            return used[m]
        m[again] = rng.integers(0, len(used), size=(int(again.sum()), w))


def _signed(rng, variables):
    return np.where(rng.random(variables.shape) < 0.5, variables, -variables).astype(np.int32)


def _sets(rng, used, n):
    """`n` assumption sets, of 1 to SET_WIDTH literals in equal shares, shuffled."""
    widths = np.arange(n) % min(SET_WIDTH, len(used)) + 1
    rows = [None] * n
    order = rng.permutation(n)
    at = 0
    for w in np.unique(widths):
        k = int((widths == w).sum())
        for r in _signed(rng, _distinct(rng, used, k, int(w))).tolist():
            rows[order[at]] = r
            at += 1
    return rows


def most_literals(nv: int) -> int:
    """How many literals of a clause an int32 packed word counts in a formula of `nv` variables: the
    bits that the value 2 * nv leaves (gpap_packed_shift). An engine on that word refuses a longer
    clause for good, whatever the formula's own longest is."""
    return (1 << (32 - (2 * nv).bit_length())) - 1


def _implied(rng, nv, lits, off, n):
    """Up to `n` clauses the formula implies, each with something to lose: a clause of it, longer
    ones first choice, with two literals over other variables put in, shuffled. A superset of an
    implied clause is implied. None is made longer than every engine on the formula takes."""
    lens = np.diff(off)
    fit = np.flatnonzero((lens >= 3) & (lens <= VIVIFY_LEN))
    if not fit.size:
        fit = np.flatnonzero((lens >= 1) & (lens <= VIVIFY_LEN))
    order = rng.permutation(fit)[:n]
    order = order[np.cumsum((lens[order] + 2) ** 2) <= VIVIFY_WORK]
    out = []
    for i in order.tolist():
        c = list(dict.fromkeys(lits[off[i]:off[i + 1]].tolist()))
        seen = {abs(l) for l in c}
        if len(seen) < len(c):
            continue                                # always true: nothing it implies is a test
        for v in rng.integers(1, nv + 1, size=2).tolist():
            if v not in seen and len(c) < most_literals(nv):
                seen.add(v)
                c.append(v if rng.random() < 0.5 else -v)
        out.append([c[j] for j in rng.permutation(len(c)).tolist()])
    return out


def write_case(case_id: str, cnf, out_dir, seed: int, *, answer: str = "unknown",
               circuit=None) -> Case:
    """Draw the inputs of every call the formula gets, write them, and return the case."""
    nv, lits, off = read_flat(cnf)
    m = len(off) - 1
    rng = np.random.default_rng([seed, m, nv])
    used = np.unique(np.abs(lits))
    if not used.size:
        used = np.arange(1, max(nv, 1) + 1)
    a = {}
    # Three sets no drawing gives, whose answers gpap.h fixes too: an empty one, one with a literal
    # twice, and one that contradicts itself.
    v, w = (int(x) for x in rng.choice(used, size=2))
    a["check_lits"], a["check_off"] = flatten([[], [v, v, w] if v != w else [v, v], [v, -v],
                                               *_sets(rng, used, SETS - 3)])
    a["rows_n"] = np.int64(max(1, min(ROWS, READBACK // (2 * nv + 4 * m + 1))))
    k = int(max(1, min(512, ROW_STATE // (8 * m + 24 * nv + 1))))
    dec = np.full((k, SET_WIDTH), -1, dtype=np.int32)
    for r, s in enumerate(_sets(rng, used, k)):
        dec[r, :len(s)] = [2 * (abs(l) - 1) + (l < 0) for l in s]
    a["apply_dec"] = dec
    pool = rng.permutation(used)[:POOL_VARS].astype(np.int32)
    a["pool"] = np.concatenate([pool, -pool])
    width = min(3, len(used))
    a["triples"] = _signed(rng, _distinct(rng, used, TRIPLES, width))
    a["viv_lits"], a["viv_off"] = flatten(_implied(rng, nv, lits, off, VIVIFY))
    added = _implied(rng, nv, lits, off, ADD)
    a["add_lits"], a["add_off"] = flatten(added)
    a["add_step"] = np.linspace(0, len(added), 4).astype(np.int64)
    a["live_probes"] = _signed(rng, rng.choice(used, size=(LIVE_PROBES, 1)))
    own = int((np.diff(off) > 0).sum())             # an empty clause has no id (gpap.h)
    a["drop"] = rng.choice(own, size=min(DROP, own // 4), replace=False).astype(np.int64)
    a["drop_step"] = np.linspace(0, len(a["drop"]), 4).astype(np.int64)
    a["batch"] = np.int64(2048 if m <= 100_000 else 256)
    a["max_probes"] = np.int64(PROBE_WORK // m if m > LIST_CLAUSES else 0)      # 0: no bound

    why = {}
    if m > LIST_CLAUSES:
        why |= dict.fromkeys(("mine", "sample_simplified"),
                             f"over {LIST_CLAUSES:,} clauses")
    if m > SAMPLE_CLAUSES:
        why |= {"sample": f"over {SAMPLE_CLAUSES:,} clauses"}
    if answer != "sat":
        why |= dict.fromkeys(("sample", "sample_simplified"), "not known to have a model")
    if circuit is None:
        why |= {"encode": "not a circuit"}
    if width < 3:
        why |= {"probe3": "under three variables"}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs = out_dir / f"{re.sub(r'[^A-Za-z0-9._-]', '_', case_id)}.npz"
    np.savez(inputs, **a)
    return Case(case_id, str(cnf), str(inputs), list(CALLS), answer,
                list(circuit) if circuit is not None else None, m).without(why)
