"""Which answers are right, by the pure-Python propagator (gpap/gate/reference.py).

A comparison of two builds cannot see a bug both have. This can: it recomputes, for a small
formula, what the engine's contract says the answer is. It looks at every random and saved case of
a run, and at the items where two sides differ. `check` says what is wrong; [] means that nothing it
looked at was, which for the calls with many items is a sample of them. How many items an answer
should have it takes from the inputs, never from the answer. An answer it cannot read is wrong, and
never an exception: the run has more to report. `update` and `marks` hold their engine to itself
and need no propagator for it (`own_word`), so what they say is read on every formula there is.
"""
from __future__ import annotations

import json
import lzma
import re
import traceback
from pathlib import Path

import numpy as np

from gpap.gate.cases import Case, split
from gpap.gate.reference import Propagator, lit_idx, ref_prefix, ref_walk
from gpap.gate.worker import _hash_rows

ITEMS = 160                     # sets, tuples or clauses looked at in one answer
CLAUSES = 200_000               # above it a formula is too large to hold as Python lists


CONFIGS = ("b8", "b1", "s1")    # what the sampler's calls run


def _ext(index: int) -> int:
    return (index // 2 + 1) * (1 - 2 * (index % 2))


#: What a call says of itself (worker.py), and what it means where that is a no.
OWN_WORD = {
    "marks": {
        "enough": "without the clauses it left unmarked, vivification finds something else",
        "placed": "a mark is not its call's number, or did not stay with its clause",
        "handed": "an added clause has a mark, one put in place of another not that one's, or the "
                  "others' marks moved"},
    "update": {"fresh": "the live engine and a fresh one on its clauses disagree"}}


def own_word(call: str, arrays) -> "list[str]":
    """What a call found wrong by itself, on the engine it had. Saying nothing is wrong too: on a
    formula too large for the reference nobody else would say so."""
    out = []
    for name, wrong in OWN_WORD.get(call, {}).items():
        said = np.atleast_1d(np.asarray(arrays.get(name, ()), dtype=bool))
        out += [] if said.size else [f"{name}: not in the answer"]
        out += [f"after step {i + 1} {wrong}" if said.size > 1 else wrong
                for i in np.flatnonzero(~said).tolist()]
    return out


class Oracle:
    """The reference's view of one formula."""

    def __init__(self, num_vars: int, clauses: "list[list[int]]", sampled: bool = False):
        self.num_vars, self.clauses, self._sampled = num_vars, clauses, sampled
        self._p = Propagator(clauses)
        held = [[lit_idx(l) for l in dict.fromkeys(c)] for c in clauses if c]
        self._lits = np.array([l for c in held for l in c], dtype=np.int64)     # see _counts
        self._starts = np.cumsum([0, *map(len, held)])[:-1]
        self._fixed: "Propagator | None" = None         # see _closure
        self._checks = {"check": self._sets, "rows": self._sets, "apply": self._launch,
                        "probe1": self._singles, "probe2": self._pairs, "probe3": self._triples,
                        "fixpoint": self._fixpoint, "vivify": self._walk,
                        "vivify_prefix": self._prefix, "marks": self._marks, "mine": self._mined,
                        "update": self._update,
                        "sample": self._models, "sample_simplified": self._models}

    def can_check(self, call: str) -> bool:
        return call in self._checks

    def check(self, call: str, inputs, arrays: dict, *, also=()) -> "list[str]":
        """What is wrong with this answer. `also` names items to look at beside the sampled ones:
        positions in the answer's arrays, or whole tuples for a probe."""
        try:
            return self._short(call, inputs, arrays) or self._checks[call](inputs, arrays,
                                                                           list(also))
        except Exception as e:                            # noqa: BLE001 — see the module's text
            at = traceback.extract_tb(e.__traceback__)[-1]
            return [f"could not be read as an answer to {call}: {type(e).__name__}: {e} "
                    f"({Path(at.filename).name}:{at.lineno})"]

    def refused(self, call: str) -> "list[str]":
        """What is wrong with a refusal that gives the formula's own units as its reason."""
        return [] if self._p.unsat else [
            f"{call} was refused because the formula's units conflict, and by the reference they "
            f"do not"]

    @staticmethod
    def _short(call: str, inputs, arrays) -> "list[str]":
        """The arrays that are missing, or do not have the items they should."""
        sets, rows = len(inputs["check_off"]) - 1, int(inputs["rows_n"])
        launch, lits = len(inputs["apply_dec"]), int(inputs["viv_off"][-1])
        want = {"check": {"implied": sets},
                "rows": dict.fromkeys(("implied", "assignment", "counts"), rows),
                "apply": {**dict.fromkeys(("implied", "assignment", "counts"), launch),
                          "after": sets},
                "vivify": {"keep": lits}, "vivify_prefix": {"keep": lits},
                "marks": {"keep": lits},
                "update": {"fresh": 3, "implied": 3},
                "fixpoint": {"root": None, "unsat": None, "exhausted": None},
                "mine": {"clauses": None, "exhausted": 3},
                **dict.fromkeys(("probe1", "probe2", "probe3"),
                                {"conflicting": None, "exhausted": None}),
                **dict.fromkeys(("sample", "sample_simplified"), {
                    **{f"count_{c}": None for c in CONFIGS},
                    **{f"rows_{c}": int(arrays[f"count_{c}"]) for c in CONFIGS
                       if f"count_{c}" in arrays}})}.get(call, {})
        if call in ("sample", "sample_simplified") and not len(arrays.get("cols", ())):
            return ["no variable was sampled"]
        return [f"{name}: not in the answer" if name not in arrays else
                f"{name}: {len(arrays[name]):,} items, not {n:,}" for name, n in want.items()
                if name not in arrays or (n is not None and len(arrays[name]) != n)]

    @staticmethod
    def _some(n: int, also=()) -> "list[int]":
        """A fixed sample of 0..n-1, and the items asked for."""
        picked = np.random.default_rng(n).permutation(n)[:ITEMS].tolist()
        return sorted({*picked, *(i for i in also if 0 <= i < n)})

    # -------------------------------------------------------------- assumption sets

    def _counts(self, row) -> np.ndarray:
        """The literals each clause has left under an assignment row, as gpap_sat_rows counts them:
        those not false, a repeated one once; a clause that is empty has no column."""
        return np.add.reduceat(1 - row[0, self._lits ^ 1], self._starts, dtype=np.int32)[None] \
            if self._starts.size else np.zeros((1, 0), dtype=np.int32)

    def _flags(self, sets, arrays, also) -> "list[str]":
        out, p = [], self._p
        implied, rows, counts = (arrays.get(k) for k in ("implied", "assignment", "counts"))
        for i in self._some(len(implied), also):
            d = [lit_idx(l) for l in sets(i)]
            conflict, assigned = p.run(d)
            want = -1 if conflict else len(assigned - p.root - set(d))
            if want != implied[i]:
                out.append(f"set {i} {sets(i)}: {want} by the reference, {implied[i]} answered "
                           f"(-1 is a conflict)")
            elif rows is not None and not conflict:
                row = np.zeros((1, 2 * self.num_vars), dtype=np.int8)
                row[0, list(assigned)] = 1
                if _hash_rows(row, [False])[0] != rows[i]:
                    out.append(f"set {i} {sets(i)}: its assignment is not the reference's")
                elif _hash_rows(self._counts(row), [False])[0] != counts[i]:
                    out.append(f"set {i} {sets(i)}: its satisfied counts are not the reference's")
        return out

    def _sets(self, inputs, arrays, also):
        lits, off = inputs["check_lits"], inputs["check_off"]
        return self._flags(lambda i: lits[off[i]:off[i + 1]].tolist(), arrays, also)

    def _launch(self, inputs, arrays, also):
        dec = inputs["apply_dec"]
        out = self._flags(lambda i: [_ext(x) for x in dec[i].tolist() if x >= 0], arrays, also)
        return out + ["on the engine a plain launch had used, " + w
                      for w in self._sets(inputs, {"implied": arrays["after"]}, also)]

    # -------------------------------------------------------------- probes

    def _tuples(self, candidates, arrays, also) -> "list[str]":
        """Each candidate conflicts by the reference exactly where the answer lists it, and nothing
        listed fails to conflict."""
        said = {tuple(t) for t in arrays["conflicting"].tolist()}
        listed = sorted(said)
        look = {tuple(sorted(t)) for t in (*candidates, *also)}
        look |= {listed[i] for i in self._some(len(listed))}
        out = []
        for t in sorted(look):
            conflict = self._p.run([lit_idx(l) for l in t])[0]
            if conflict != (t in said):
                out.append(f"{list(t)} {'conflicts' if conflict else 'does not conflict'} by the "
                           f"reference, and the answer says otherwise")
        return out + self._complete(arrays["exhausted"], self._p.unsat)

    @staticmethod
    def _complete(said, unsat: bool) -> "list[str]":
        """No probe or fixpoint of a formula this small has a budget (cases.PROBE_WORK), so each is
        complete, and says so, unless the formula is refuted: nothing is left to ask then, and
        nothing is claimed."""
        return [] if bool(said) != unsat else [
            f"the search says it was {'' if said else 'not '}complete, on a formula that is "
            f"{'' if unsat else 'not '}refuted"]

    def _free(self) -> "list[int]":
        """The free literals whose propagation can reach anything."""
        root, holds = self._p.root, self._p._holds
        return [l for l in range(2 * self.num_vars)
                if l ^ 1 in holds and l not in root and l ^ 1 not in root]

    def _singles(self, inputs, arrays, also):
        free = [] if self._p.unsat else self._free()
        return self._tuples([(_ext(free[i]),) for i in self._some(len(free))], arrays, also)

    def _pairs(self, inputs, arrays, also):
        pool, rng = inputs["pool"].tolist(), np.random.default_rng(2)
        pairs = [] if self._p.unsat else rng.choice(pool, size=(ITEMS, 2)).tolist()
        return self._tuples([t for t in pairs if abs(t[0]) != abs(t[1])
                             and all(self._open(l) for l in t)], arrays, also)

    def _triples(self, inputs, arrays, also):
        t = inputs["triples"]
        look = [] if self._p.unsat else [t[i].tolist() for i in self._some(len(t))]
        return self._tuples(look, arrays, also)

    def _open(self, lit: int) -> bool:
        return lit_idx(lit) not in self._p.root and lit_idx(-lit) not in self._p.root

    # -------------------------------------------------------------- fixpoint, mining

    def _closure(self) -> Propagator:
        """The formula with every failed literal's negation folded in, until none fails."""
        if self._fixed is None:
            p, moved = Propagator(self.clauses), True
            while moved and not p.unsat:
                moved = False
                for l in self._free():
                    if l not in p.root and l ^ 1 not in p.root and p.run([l])[0]:
                        moved = p.fold([l ^ 1])
                        if p.unsat:
                            break
            self._fixed = p
        return self._fixed

    def _fixpoint(self, inputs, arrays, also):
        """The root alone: it is one closure whatever order the literals fold in, where which of
        them were the ones to fail follows from the engine's schedule."""
        p = self._closure()
        if p.unsat != bool(arrays["unsat"]):
            return [f"the formula is{'' if p.unsat else ' not'} refuted by failed literals"]
        want, got = p.root, {lit_idx(l) for l in arrays["root"].tolist()}
        if p.unsat or want == got:
            return self._complete(arrays["exhausted"], p.unsat)
        lost, extra = sorted(map(_ext, want - got)), sorted(map(_ext, got - want))
        return [f"the root lacks {len(lost)} literals {lost[:5]} and has {len(extra)} it should "
                f"not {extra[:5]}"]

    def _mined(self, inputs, arrays, also):
        """Every clause follows by propagation from the formula and from the shorter ones found, in
        whatever order they are listed, and the units are all there are: they leave no literal that
        fails."""
        found = [[l for l in c if l] for c in arrays["clauses"].tolist()]
        by_width = {n: [c for c in found if len(c) == n] for n in range(1, 4)}
        p, moved = Propagator(self.clauses), True

        def follows(p, c):
            return p.run([lit_idx(-l) for l in c])[0]
        left = by_width[1]
        while left and moved:
            now = [c for c in left if follows(p, c)]
            left, moved = [c for c in left if c not in now], bool(now)
            p.fold([lit_idx(c[0]) for c in now])
        # The third width is mined on an engine that was given what the second had found.
        wider = Propagator([*self.clauses, *by_width[1], *by_width[2]])
        out = [f"{c} does not follow by propagation" for c in (
            *left, *(c for c in by_width[2] if not follows(p, c)),
            *(c for c in by_width[3] if not follows(wider, c)))]
        fixed = self._closure()
        if not out and not fixed.unsat and p.root != fixed.root:
            lost = sorted(map(_ext, fixed.root - p.root))
            out.append(f"{len(lost)} literals that must hold do not follow from what was mined "
                       f"{lost[:5]}")
        # Units that refute the formula end the search, and end it whole (mining._mine_units).
        return out or self._complete(arrays["exhausted"][0], self._p.unsat)

    # -------------------------------------------------------------- vivification, the live engine

    def _shortened(self, rule, inputs, arrays, also):
        off, keep, out = inputs["viv_off"], arrays["keep"], []
        if self._p.unsat:                               # a call of no clauses has nothing to refuse
            return ["answered, where gpap.h says to refuse: the formula's own units conflict"] * (
                len(off) > 1)
        clauses = [int(np.searchsorted(off, i, side="right")) - 1 for i in also]
        whole = int(np.searchsorted(off, len(keep), side="right")) - 1
        for i in self._some(whole, clauses):
            c = inputs["viv_lits"][off[i]:off[i + 1]].tolist()
            got = [l for l, k in zip(c, keep[off[i]:off[i + 1]]) if k]
            want = rule(self.clauses, c, self._p.run)[0]
            if got != want:
                out.append(f"clause {i} {c}: {want} is left by the reference, {got} by the answer")
        return out

    def _walk(self, *a):
        return self._shortened(ref_walk, *a)

    def _prefix(self, *a):
        return self._shortened(ref_prefix, *a)

    def _marks(self, inputs, arrays, also):
        return own_word("marks", arrays) + self._walk(inputs, arrays, also)

    def _update(self, inputs, arrays, also):
        return own_word("update", arrays)

    # -------------------------------------------------------------- the sampler

    def _models(self, inputs, arrays, also):
        """Every row satisfies the formula, and there is one where the sampler is known to find it:
        that a formula has a model does not say that sampling comes across it."""
        cols, out = arrays["cols"].tolist(), []
        if self._sampled and not any(len(arrays[f"rows_{name}"]) for name in CONFIGS):
            return ["no model from any configuration, of a formula that has one"]
        for name in CONFIGS:
            rows = np.unpackbits(arrays[f"rows_{name}"], axis=1)[:, :len(cols)]
            for i in self._some(len(rows))[:40]:
                row = [v if b else -v for v, b in zip(cols, rows[i].tolist())]
                if self._p.run([lit_idx(l) for l in row])[0]:
                    out.append(f"{name}: row {i} falsifies a clause")
                    break
        return out


def read_oracle(case: Case) -> "Oracle | None":
    """The oracle of a case's formula, or None where it is too large for one."""
    if case.clauses > CLAUSES:
        return None
    from gpap.gate.cases import read_flat
    nv, lits, off = read_flat(case.cnf)
    # The random formulas made around a model and the kept circuits: small, and always sampled. A
    # formula somebody kept may be one that the sampler never finds a model of.
    sampled = case.id.startswith("random:") or (case.id.startswith("saved:")
                                                and case.circuit is not None)
    return Oracle(nv, split(lits, off), sampled)


def save_case(case: Case, name: str, seed: int, showed: str, dest: Path) -> "list[Path]":
    """Keep a case as `<name>.cnf.xz` and `<name>.json`: its formula, the seed its inputs are drawn
    from, and a line on what it once showed. Every later run replays it."""
    if case.circuit is not None:
        raise ValueError(f"{case.id} is a circuit of this repository, which every run replays: its "
                         "CNF alone would lose the encoder's call")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name):
        raise ValueError(f"{name!r}: name a case in lower-case letters, digits and dashes")
    cnf, about = dest / f"{name}.cnf.xz", dest / f"{name}.json"
    if cnf.exists() or about.exists():
        raise ValueError(f"there is already a saved case called {name!r}")
    dest.mkdir(parents=True, exist_ok=True)
    cnf.write_bytes(lzma.compress(Path(case.cnf).read_bytes()))
    about.write_text(json.dumps({"seed": seed, "answer": case.answer, "showed": showed}, indent=1)
                     + "\n")
    return [cnf, about]
