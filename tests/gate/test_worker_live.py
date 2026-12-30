"""What the call `update` can see by itself, with no other version to compare with. Its engine is
replaced by a small one in Python, right or with one thing wrong, so nothing here needs a
device."""
import types

import numpy as np
import pytest

from gpap.gate import worker
from gpap.gate.cases import read_flat, split
from gpap.gate.reference import Propagator, lit_idx, ref_walk
from tests.gate.test_worker import make



def ext(index):
    return (index // 2 + 1) * (1 - 2 * (index % 2))


class Probe:
    """The part of `LiteralProbe`, and of its engine, that `update` uses, on `Propagator`."""
    forgets = False             # an update drops what was folded in before it
    loses = False               # and so does putting shortened clauses in place
    keeps_removed = False       # a removed clause goes on propagating
    keeps_created = False       # and so does one of the clauses it was created with
    slips = False               # an update takes the clause after a created one that was named
    hides = False               # it propagates from all it has fixed, and does not say all of it
    trims_root = False          # giving its rows back, it gives back what was folded in too
    stale_rows = False          # the rows it takes after that are not those of its root
    refutes = False             # an update refutes it, whatever it was given
    cries = False               # after an update it calls itself refuted, and answers as it should

    def __init__(self, nv, clauses):
        self.engine = self._core = self
        self.flush_conflict, self.shift, self.K = False, 21, 1
        self.updated = self.trimmed = False
        self.held = dict(enumerate(c for c in clauses if c))
        self.created = self.next_clause_id = len(self.held)
        self.root, self.empty, self.num_vars = [], [c for c in clauses if not c], nv
        self._build()

    @classmethod
    def from_file(cls, path):
        nv, lits, off = read_flat(path)
        return cls(nv, split(lits, off))

    def _build(self):
        self.p = Propagator([*self.held.values(), *self.empty])
        self._fold(self.root)

    def _fold(self, lits):
        if not self.p.unsat:
            self.p.fold([lit_idx(l) for l in lits])
        self.unsat = self.p.unsat
        self.root = [ext(i) for i in self.p.root]

    def _refresh(self):
        pass

    def queue_stats(self):
        return 0, 0

    def counters(self):
        return types.SimpleNamespace(ops=0, props=0, launches=0)

    def assigned_literals(self):
        return np.array(sorted(self.root)[:-1 if self.hides and self.updated else None],
                        dtype=np.int32)

    def update_clauses(self, remove=(), add=()):
        refuted, self.updated, self.trimmed = self.unsat, True, False
        for i in [] if self.keeps_removed else np.asarray(remove, dtype=np.int64).tolist():
            if self.slips and i < self.created and i + 1 in self.held:
                i += 1
            if not (self.keeps_created and i < self.created):
                self.held.pop(i, None)
        for c in add:
            self.held[self.next_clause_id] = c
            self.next_clause_id += 1
        if self.forgets:
            self.root = []
        self._build()
        self.unsat = self.p.unsat = self.unsat or refuted
        self.p.unsat = self.unsat = self.unsat or self.refutes
        self.unsat = self.unsat or self.cries

    def assume(self, lits):
        self._fold(np.asarray(lits).tolist())

    def probe_tuples(self, tuples):
        bad = [t for t in tuples.tolist() if lit_idx(-t[0]) not in self.p.root
               and lit_idx(t[0]) not in self.p.root and self.p.run([lit_idx(t[0])])[0]]
        return types.SimpleNamespace(conflicting=np.array(bad, dtype=np.int32).reshape(-1, 1))

    def trim(self):
        self.trimmed = True
        if self.trims_root:
            self.root = []
            self._build()

    def vivify(self, lits, off, replace):
        keep, clauses = [], list(self.held.values())
        for i, c in zip(replace, split(lits, off)):
            left = ref_walk(clauses, c, self.p.run)[0]
            keep += [l in left for l in c]
            if len(left) < len(c):
                del self.held[i]
                self.held[self.next_clause_id] = left
                self.next_clause_id += 1
        if self.loses:
            self.root = []
        self._build()
        return np.array(keep, dtype=bool), types.SimpleNamespace(shortened=1)

    def check_sets(self, lits, off):
        runs = [(self.p.run(d), d) for d in ([lit_idx(l) for l in s] for s in split(lits, off))]
        return (np.array([c for (c, _), _ in runs]),
                np.array([len(a - self.p.root - set(d)) for (_, a), d in runs])
                + (self.stale_rows and self.trimmed), None, None)


@pytest.fixture
def engine(monkeypatch):
    """Puts the engine above in place of gpap's: the one a call works with has `wrong` set, and the
    fresh one that `update` holds it to never has."""
    import gpap.engine

    def put(wrong):
        live = type("Live", (Probe,), {wrong: True} if wrong else {})
        monkeypatch.setattr(gpap.engine, "LiteralProbe", live)
        monkeypatch.setattr(worker, "_clauses", lambda p: (
            np.array([l for c in p.held.values() for l in c], dtype=np.int32),
            np.array([len(c) for c in p.held.values()], dtype=np.int32)))
        monkeypatch.setattr(worker, "_built", lambda nv, lits, lens: Probe(
            nv, split(lits, np.cumsum([0, *lens.tolist()]))))
    return put


def few(tmp_path, i, call):
    """Random case `i` with few enough items for Python."""
    c, _, _ = make(tmp_path, i, calls=[call])
    a = dict(np.load(c.inputs))
    a["check_off"] = a["check_off"][:101]
    a["add_step"] = np.array([0, 12, 24, 36]).clip(max=len(a["add_off"]) - 1)
    np.savez(c.inputs, **a)
    return worker.Context(c)


@pytest.mark.core
@pytest.mark.parametrize("wrong, steps", [
    (None, 0), ("forgets", 9), ("loses", 13), ("keeps_removed", 29), ("keeps_created", 29),
    ("slips", 32), ("hides", 18), ("trims_root", 13), ("stale_rows", 33), ("cries", 11), ("refutes", 11)])
def test_a_live_engine_that_loses_its_place_is_seen(tmp_path, engine, wrong, steps):
    """gpap.h: what an engine has fixed stays fixed through an update, and a removed clause is gone,
    one the engine was created with too. A fresh engine told only what the live one still knows
    would forget with it; it is told what the live one knew. The right engine agrees with it at
    every step of every formula. The numbers are exact, since most faults show in several ways: with
    one of the comparisons gone, some fault shows at fewer of the 36 steps."""
    engine(wrong)
    seen = [worker.update(few(tmp_path, i, "update"))["fresh"] for i in range(12)]
    assert np.sum(~np.array(seen)) == steps


@pytest.mark.core
def test_the_call_says_what_it_removed(tmp_path, engine):
    """A run in which no clause of the formula was ever removed says nothing about removing one,
    and the report warns of it by this count."""
    engine(None)
    c = few(tmp_path, 2, "update")
    worker.update(c)
    assert c.features["created_removed"] > 0 and c.features["removed"] > 0
