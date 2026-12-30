"""What the call `live` can see by itself, with no other version to compare with. Its engine is
replaced by a small one in Python, right or with one thing wrong, so nothing here needs a device."""
import types

import numpy as np
import pytest

from gpap.gate import worker
from gpap.gate.cases import split
from gpap.gate.reference import Propagator, lit_idx, ref_walk
from tests.gate.test_worker import make


def ext(index):
    return (index // 2 + 1) * (1 - 2 * (index % 2))


class Probe:
    """The part of `LiteralProbe`, and of its engine, that `live` uses, on `Propagator`."""
    forgets = False             # an update drops what was folded in before it
    loses = False               # and so does putting shortened clauses in place
    keeps_removed = False       # a removed clause goes on propagating
    hides = False               # it propagates from all it has fixed, and does not say all of it

    def __init__(self, nv, clauses):
        self.engine, self.flush_conflict, self.shift, self.K = self, False, 21, 1
        self.updated = False
        self.held = dict(enumerate(c for c in clauses if c))
        self.next_clause_id, self.root, self.empty = len(self.held), [], [c for c in clauses if not c]
        self._build()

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
        refuted, self.updated = self.unsat, True
        for i in [] if self.keeps_removed else remove:
            del self.held[i]
        for c in add:
            self.held[self.next_clause_id] = c
            self.next_clause_id += 1
        if self.forgets:
            self.root = []
        self._build()
        self.unsat = self.p.unsat = self.unsat or refuted

    def assume(self, lits):
        self._fold(np.asarray(lits).tolist())

    def probe_tuples(self, tuples):
        bad = [t for t in tuples.tolist() if lit_idx(-t[0]) not in self.p.root
               and lit_idx(t[0]) not in self.p.root and self.p.run([lit_idx(t[0])])[0]]
        return types.SimpleNamespace(conflicting=np.array(bad, dtype=np.int32).reshape(-1, 1))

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
                np.array([len(a - self.p.root - set(d)) for (_, a), d in runs]), None, None)


@pytest.mark.core
@pytest.mark.parametrize("wrong", [None, "forgets", "loses", "keeps_removed", "hides"])
def test_a_live_engine_that_loses_its_place_is_seen(tmp_path, monkeypatch, wrong):
    """gpap.h: what an engine has fixed stays fixed through an update, and a removed clause is gone.
    A fresh engine told only what the live one still knows would forget with it; it is told what
    the live one knew. The right engine agrees with it at every step of every formula."""
    import gpap.engine

    class Live(Probe):
        """Wrong in the live engine alone: the fresh one never sees an update."""
    if wrong:
        setattr(Live, wrong, True)
    monkeypatch.setattr(gpap.engine, "LiteralProbe", Live)
    seen = []
    for i in range(12):
        c, _, _ = make(tmp_path, i, calls=["live"])
        a = dict(np.load(c.inputs))
        a["check_off"] = a["check_off"][:101]           # Python is slow
        a["add_step"] = np.array([0, 12, 24, 36]).clip(max=len(a["add_off"]) - 1)
        np.savez(c.inputs, **a)
        seen.append(worker.live(worker.Context(c))["fresh"].all())
    # Two of the twelve show the last without the comparison of what the two engines have fixed.
    assert all(seen) if wrong is None else seen.count(False) > 2
