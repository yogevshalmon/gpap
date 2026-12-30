"""What the calls `update` and `marks` can see by themselves, with no other version to compare with.
Their engine is replaced by a small one in Python, right or with one thing wrong, so nothing here
needs a device."""
import types

import numpy as np
import pytest

from gpap.gate import worker
from gpap.gate.cases import read_flat, split, write_case
from gpap.gate.reference import Propagator, lit_idx, ref_prefix, ref_walk
from tests.gate.test_worker import make

#: On how many of eleven formulas each part of what `marks` says shows a fault: `enough`, `placed`
#: and `handed`.
SEEN = {None: (0, 0, 0), "unmarked": (10, 0, 0), "all_long": (0, 8, 8), "shifts": (0, 10, 0),
        "one_number": (0, 10, 0), "clears": (0, 10, 0), "born_marked": (0, 0, 11),
        "hands_none": (0, 0, 9), "keeps_larger": (10, 0, 0), "loses_ones": (0, 10, 0),
        "loses_old": (0, 0, 10), "prefix_silent": (10, 0, 0),
        "swap_clears_old": (0, 0, 10)}
MARK_NONE = 0x7fffffff          # what a clause without a mark reads as (gpap.h)
EMPTY = (5,)                    # holds an empty clause, where vivification has no answer


def ext(index):
    return (index // 2 + 1) * (1 - 2 * (index % 2))


class Probe:
    """The part of `LiteralProbe`, and of its engine, that the two calls use, on `Propagator`."""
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
    unmarked = False            # one of the clauses a call used carries no mark
    all_long = False            # a clause of two literals is marked like a longer one
    shifts = False              # marks stay where they were when clauses before them go
    one_number = False          # every call marks with a 1
    keeps_larger = False        # a mark is the largest number a clause was given, not the last
    loses_ones = False          # an update takes a mark of 1 for none
    clears = False              # a call that marks takes the marks of the calls before it away
    loses_old = False           # an update that only adds takes the marks of the others away
    prefix_silent = False       # the prefix rule marks nothing
    born_marked = False         # an added clause has a mark
    swap_clears_old = False     # clauses put in place of others take the marks of the rest away
    swap_clears_new = False     # and those of the clauses given with them that lost nothing
    hands_none = False          # the clause put in place of another does not take its mark

    def __init__(self, nv, clauses):
        self.engine = self._core = self
        self.flush_conflict, self.shift, self.K = False, 21, 1
        self.updated = self.trimmed = False
        self.held = dict(enumerate(c for c in clauses if c))
        self.created = self.next_clause_id = len(self.held)
        self.root, self.empty, self.num_vars = [], [c for c in clauses if not c], nv
        self.mark = dict.fromkeys(self.held, 0)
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
        was = list(self.mark.values())
        for i in [] if self.keeps_removed else np.asarray(remove, dtype=np.int64).tolist():
            if self.slips and i < self.created and i + 1 in self.held:
                i += 1
            if not (self.keeps_created and i < self.created):
                self.held.pop(i, None), self.mark.pop(i, None)
        if self.loses_old and not len(remove):
            self.mark = dict.fromkeys(self.mark, 0)
        if self.loses_ones:
            self.mark = {i: 0 if m == 1 else m for i, m in self.mark.items()}
        if self.shifts:
            self.mark = dict(zip(self.mark, was))
        for c in add:
            self.held[self.next_clause_id] = c
            self.mark[self.next_clause_id] = int(self.born_marked)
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

    @property
    def num_long(self):
        return sum(len(set(c)) > 2 for c in self.held.values())

    @property
    def num_clauses(self):
        return len(self.held)

    def clause_ids(self):
        return np.array(sorted(self.held))

    def clause_marks(self):
        return np.array([self.mark[i] if self.all_long or len(set(self.held[i])) > 2 else MARK_NONE
                         for i in sorted(self.held)])

    def vivify(self, lits, off, replace=(), mark=0, prefix=False):
        used, mark = set(), 0 if prefix and self.prefix_silent else mark

        def run(d):
            """One propagation, and the clauses that could act in it: all but one literal false."""
            conflict, true = self.p.run(d)
            used.update(i for i, c in self.held.items() if mark and i not in used
                        and sum(lit_idx(-l) not in true for l in set(c)) < 2)
            return conflict, true

        keep, gone, clauses, replace = [], [], list(self.held.values()), list(replace)
        for k, c in enumerate(split(lits, off)):
            left = (ref_prefix if prefix else ref_walk)(clauses, c, run)[0]
            keep += [l in left for l in c]
            if replace and len(left) < len(c):
                gone.append((replace[k], left))
        if self.unmarked:
            used = {i for i in used if len(set(self.held[i])) > 2 and i % 3}
        if self.clears and mark:
            self.mark = dict.fromkeys(self.mark, 0)
        self.mark.update({i: 1 if self.one_number else max(mark, self.mark[i] * self.keeps_larger)
                          for i in used})
        for i in self.mark if gone else ():
            if self.swap_clears_old and i < min(replace) or self.swap_clears_new and i in replace \
                    and i not in dict(gone):
                self.mark[i] = 0
        for i, left in gone:                            # when the call ends
            del self.held[i]
            self.held[self.next_clause_id] = left
            had = self.mark.pop(i)
            self.mark[self.next_clause_id] = 0 if self.hands_none else had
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
        monkeypatch.setattr(worker.Context, "engine", lambda c: live.from_file(c.case.cnf))
    return put


def few(tmp_path, i, call):
    """Random case `i` with few enough items for Python."""
    c, _, _ = make(tmp_path, i, calls=[call])
    a = dict(np.load(c.inputs))
    a["check_off"], a["viv_off"] = a["check_off"][:101], a["viv_off"][:41]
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
@pytest.mark.parametrize("wrong", [None, "unmarked", "all_long", "shifts", "one_number",
                                   "keeps_larger", "loses_ones", "loses_old", "clears",
                                   "prefix_silent", "born_marked", "swap_clears_old",
                                   "hands_none"])
def test_marks_that_say_too_little_or_move_are_seen(tmp_path, engine, wrong):
    """gpap.h: what a call found needs only the clauses it marked and those that carry no mark; a
    mark is the number of the last call that used the clause, stays with it when others go, and
    goes to the clause put in its place; an added clause has none, nor has one of two literals."""
    engine(wrong)
    got = [worker.marks(few(tmp_path, i, "marks")) for i in range(12) if i not in EMPTY]
    no = {k: sum(not a[k] for a in got) for k in ("enough", "placed", "handed")}
    assert tuple(no.values()) == SEEN[wrong]


@pytest.mark.core
@pytest.mark.parametrize("wrong", [None, "swap_clears_new"])
def test_a_mark_stays_on_a_clause_that_lost_nothing(tmp_path, engine, wrong):
    """The clauses drawn for a formula all have something to lose. Here [1, 2, 3] has not, and is
    used in the test that takes 6 off the other one."""
    engine(wrong)
    cnf = tmp_path / "f.cnf"
    cnf.write_text("p cnf 6 3\n1 2 3 -4 0\n1 2 3 4 5 0\n1 2 3 4 -5 0\n")
    c = write_case("f", cnf, tmp_path / "inputs", 1)
    a = dict(np.load(c.inputs))
    a["viv_lits"], a["viv_off"] = np.array([1, 2, 3, 1, 2, 3, 6] * 2), np.array([0, 3, 7, 10, 14])
    np.savez(c.inputs, **a)
    assert worker.marks(worker.Context(c))["handed"] == (wrong is None)


@pytest.mark.core
def test_the_two_calls_say_what_they_removed(tmp_path, engine):
    """A run in which no clause of the formula was ever removed says nothing about removing one,
    and the report warns of it by these counts."""
    engine(None)
    c, m = few(tmp_path, 2, "update"), few(tmp_path, 2, "marks")
    worker.update(c), worker.marks(m)
    assert c.features["created_removed"] > 0 and c.features["removed"] > 0
    assert m.features["unmarked"] > 0 and m.features["marks_handed"] > 0
