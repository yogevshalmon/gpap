"""A change of an engine's clauses built on the device (cpp/src/splice.cpp): the new formula's
arrays come from the old ones and the change alone.

The arrays must be the ones the builder and an upload give for the changed formula, item for item:
under GPAP_SPLICE=check the engine builds both and fails the call where one differs, so every
update here is such a comparison. What the engine then answers is test_update_clauses.py's and
test_add_clauses.py's, which run on the device's arrays by default.
"""
import ctypes
import gc
import os
import random

import numpy as np
import pytest

from gpap.engine import _core
from tests.engine.test_add_clauses import (_assert_same, _engine, _flat, _model, _planted,
                                           _sets)
from tests.engine.test_add_clauses import _no_limit  # noqa: F401  (an autouse fixture)
from tests.engine.test_update_clauses import _rebuilt, _root

pytestmark = pytest.mark.engine

#: name -> (variables, clauses, their lengths): long lists over few literals; many literals, most
#: of whose lists are short or empty, past one block of a kernel; no long clause; no binary one;
#: under 512 variables with changes large enough for the radix sort, whose digits hold 11 bits; and
#: as many lists as a block of `occ_shift` has, so that the bound after the last starts another.
_SHAPES = {"dense": (30, 2500, [2, 2, 3, 3, 4]), "wide": (3000, 4000, [2, 3, 3, 5, 40]),
           "binary": (200, 1500, [2]), "long": (150, 3000, [3, 4, 9]),
           "digit": (400, 1500, [2, 3, 4]), "block": (512, 1500, [2, 3, 4])}


def _odd(rng, nv, book, lens, model):
    """A clause with what a caller may pass: a copy of one the engine has, a literal twice, a
    literal and its negation, or none of these. The model satisfies every one."""
    kind = rng.randrange(5)
    if kind == 0 and book:
        c = list(rng.choice(list(book.values())))
        rng.shuffle(c)
        return c
    c = _planted(rng, nv, 1, lens, model)[0]
    if kind == 1:
        c.append(rng.choice(c))
    elif kind == 2:
        c.append(-rng.choice(c))
    return c


@pytest.mark.parametrize("shift", [0, 32])
@pytest.mark.parametrize("shape", list(_SHAPES))
def test_the_device_builds_the_arrays_the_builder_builds(monkeypatch, shape, shift):
    """Ten changes in a row, each on the arrays the last one left: a few clauses out, many, all of
    them, only the ones added before, none; copies, repeated literals and tautologies in, and
    units from the seventh change on; with marks from the third on. Every one compares the lists,
    the baseline, the pairs and the marks with a rebuild's. The ids and the columns of
    gpap_sat_rows stay those of a dict kept beside. The run would prove less if the formula ever
    conflicted, if no mark was carried over or if no unit forced a literal: it checks each."""
    monkeypatch.setenv("GPAP_SPLICE", "check")
    rng = random.Random(f"splice-{shape}-{shift}")
    nv, n, lens = _SHAPES[shape]
    model = _model(rng, nv)
    f0 = _planted(rng, nv, n, lens, model)
    e = _engine(nv, f0, force_shift=shift)
    book, following, marked, fixed = dict(enumerate(f0)), n, 0, 0
    for step in range(10):
        ids = sorted(book)
        out = {0: [ids[0], ids[-1]], 1: [i for i in ids if i >= n], 2: [], 6: ids}.get(
            step, rng.sample(ids, min(len(ids), rng.choice([1, 30, len(ids) // 3]))))
        new = [] if step == 3 else [_odd(rng, nv, book, lens, model)
                                    for _ in range(rng.choice([1, 40, 600]))]
        if step >= 7:
            new += _planted(rng, nv, 2, [1], model)
        if step >= 2 and e.num_long:
            some = [c for c in book.values() if len(set(c)) > 2][:200]
            e.vivify(*_flat(some), mark=step)
            marks = e.clause_marks()
            marked += int(((marks > 0) & (marks != _core.MARK_NONE)).sum())
        before = len(_root(e))
        e.update_clauses(remove=rng.sample(out, len(out)), add=new)
        for i in out:
            del book[i]
        book.update({following + j: c for j, c in enumerate(new)})
        following += len(new)
        assert (e.clause_ids().tolist(), e.next_clause_id) == (sorted(book), following), step
        assert not e.flush_conflict, step
        root = set(_root(e))
        fixed += len(root) - before
        e.reset(1)
        want = [sum(-lit not in root for lit in set(book[i])) for i in sorted(book)]
        assert e.sat_rows([0])[0].tolist() == want, step
    assert fixed > 0 and (marked > 0 or shape == "binary")


def test_a_long_life_of_adds_and_removals_keeps_the_added_clauses(monkeypatch):
    """The host keeps the literals of the clauses added since the engine was created, and drops
    those of removed ones once they are most of what it holds. Here clauses of nine literals come
    and go until several times what is alive has gone through, a few staying each time; then the
    survivors are removed or named in `replace`, which needs their own literals. Every change is
    compared with a rebuild."""
    monkeypatch.setenv("GPAP_SPLICE", "check")
    rng = random.Random(44)
    nv = 3000
    model = _model(rng, nv)
    f0 = _planted(rng, nv, 50, [3], model)
    e = _engine(nv, f0)
    book, last = {}, []
    for _ in range(12):
        new = _planted(rng, nv, 3000, [9], model)
        first = e.next_clause_id
        e.update_clauses(remove=last, add=new)
        stay = set(rng.sample(range(len(new)), 20))
        last = [first + j for j in range(len(new)) if j not in stay]
        book.update({first + j: new[j] for j in stay})
    e.update_clauses(remove=last)
    left = sorted(book)
    e.update_clauses(remove=left[::2])
    for i in left[1::2]:
        e.vivify(*_flat([book[i][::-1]]), replace=[i])
        with pytest.raises(_core.GpapError, match=f"not the clause with the id {i}"):
            e.vivify(*_flat([[-book[i][0], *book[i][1:]]]), replace=[i])
    kept = f0 + [book[i] for i in left[1::2]]
    _assert_same(e, _engine(nv, kept), _sets(rng, nv, 100))


def test_the_clauses_an_engine_was_created_with_go_a_few_at_a_time(monkeypatch):
    """The host has the literals of the created clauses in that formula's lists alone until the first
    of them goes, and then writes out those of all, 4,096 clauses together and 2,048 literals at
    once. Here there are more of both, some lists are read before any removal (`replace` names a
    clause) and clauses were added before the first created one goes. Every change is compared with a
    rebuild, and at the end the engine answers as a new one."""
    monkeypatch.setenv("GPAP_SPLICE", "check")
    rng = random.Random(46)
    nv = 3000
    model = _model(rng, nv)
    f0 = _planted(rng, nv, 10000, [2, 3, 4, 9], model)
    e = _engine(nv, f0)
    root = _root(e)
    book = dict(enumerate(f0))
    for step in range(6):
        new = _planted(rng, nv, 300, [2, 3, 5], model)
        out = [] if step == 0 else rng.sample(sorted(book), 40)
        if step == 1:
            out = [min(i for i in book if len(book[i]) > 2), len(f0) - 1]
        named = [i for i in rng.sample(sorted(book), 30) if len(book[i]) > 2][:5]
        for i in named:
            e.vivify(*_flat([book[i][::-1]]), replace=[i])
            with pytest.raises(_core.GpapError, match=f"not the clause with the id {i}"):
                e.vivify(*_flat([[-book[i][0], *book[i][1:]]]), replace=[i])
        following = e.next_clause_id
        assert e.clause_ids().tolist() == sorted(book), "precondition: no clause lost a literal"
        e.update_clauses(remove=out, add=new)
        for i in out:
            del book[i]
        book.update({following + j: c for j, c in enumerate(new)})
    assert e.clause_ids().tolist() == sorted(book)
    _assert_same(e, _rebuilt(nv, [book[i] for i in sorted(book)], root), _sets(rng, nv, 100))


def test_a_change_that_would_not_fit_beside_its_own_upload_is_rebuilt():
    """The device needs the change's own upload beside both formulas, more than a rebuild does. A
    limit that leaves room for the rebuild and not for the upload does not refuse the change: here
    a small formula takes twenty times its clauses, so the upload is far larger than what they
    add to the formula. (That the upload is counted is cpp/examples/host_plug.cpp's to show.)"""
    rng = random.Random(41)
    nv = 400
    model = _model(rng, nv)
    f0 = _planted(rng, nv, 1000, [3, 4], model)
    add = _planted(rng, nv, 20000, [3, 4], model)
    gc.collect()
    twin = _engine(nv, f0 + add)
    grown, row = twin.mem_held_formula, 4 * twin.num_long + 64 * nv
    del twin
    gc.collect()
    a = _engine(nv, f0)
    a.trim()
    _core.set_mem_limit(f"{_core.mem_held(0) + grown + 2 * row}B", 0)
    a.add_clauses(add)
    _core.set_mem_limit(None, 0)
    _assert_same(a, _engine(nv, f0 + add), _sets(rng, nv, 100))


def test_the_host_lets_go_of_the_literals_of_removed_clauses():
    """Clauses that come and go leave nothing on the host: once thirty rounds have given every array
    its room (the device's too, on a CPU's driver), sixty more that each put 20,000 clauses of nine
    literals in place of the last 20,000, 43 MB of literals in all, do not make the process grow
    by as much as a third of that."""
    def resident():
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    rng = random.Random(45)
    nv = 3000
    model = _model(rng, nv)
    e = _engine(nv, _planted(rng, nv, 50, [3], model))
    flat, lens = _core._flatten_clauses(_planted(rng, nv, 20000, [9], model))
    out = np.zeros(0, dtype=np.int64)
    for i in range(90):
        if i == 30:
            gc.collect()
            before = resident()
        first = e.next_clause_id
        _core.check(_core.load().gpap_engine_update_clauses(
            e._h, _core._p(out, ctypes.c_int64), out.size, _core._p(flat, ctypes.c_int32),
            _core._p(lens, ctypes.c_int32), lens.size), "update")
        out = np.arange(first, first + lens.size, dtype=np.int64)
    gc.collect()
    assert resident() - before < 60 * flat.nbytes // 3


def test_the_fixpoint_after_a_change_is_a_fresh_engines():
    """gpap_probe_fixpoint orders its probes after a fold by the occurrence lists, which only the
    device has once the clauses changed. After a change that removes early clauses, so that every later one
    has another number, the call probes, folds and finds in the same order as on a new engine:
    the same failed literals in the same order and the same counts. The control: on the formula
    before the change they differ."""
    rng = random.Random(42)
    nv = 300
    model = _model(rng, nv)
    f0 = _planted(rng, nv, 900, [2, 2, 3, 3, 4], model)
    add = _planted(rng, nv, 80, [2, 3], model)
    gone = set(range(0, 200, 3))

    def fixpoint(e):
        with e.probe_fixpoint(batch=16) as s:
            fx = s.fixpoint_stats()
            return (s.conflicts().reshape(-1).tolist(), int(s.stats.probed), int(fx.passes),
                    int(fx.folds), int(fx.chased))
    a, old = _engine(nv, f0), _engine(nv, f0)
    root = _root(a)
    a.update_clauses(remove=gone, add=add)
    want = fixpoint(_rebuilt(nv, [c for i, c in enumerate(f0) if i not in gone] + add, root))
    assert len(want[0]) > 0 and want[4] > 0, "precondition: a literal fails and the chase runs"
    assert fixpoint(a) == want
    assert fixpoint(old) != want


def test_the_fixpoint_after_a_failed_removal_is_the_same():
    """A change that fails once the host has written out the created clauses' literals leaves the
    formula as it was and the host without that formula's lists: the fixpoint then reads them from
    the device, and finds what it found before, in the same order."""
    rng = random.Random(42)
    nv = 300
    f0 = _planted(rng, nv, 900, [2, 2, 3, 3, 4], _model(rng, nv))

    def fixpoint(e):
        with e.probe_fixpoint(batch=16) as s:
            fx = s.fixpoint_stats()
            return (s.conflicts().reshape(-1).tolist(), int(s.stats.probed), int(fx.folds),
                    int(fx.chased))
    a = _engine(nv, f0)
    gone = next(i for i, c in enumerate(f0) if len(c) > 2)
    gc.collect()
    a.trim()
    _core.set_mem_limit(f"{_core.mem_held(0) + 64}B", 0)
    with pytest.raises(_core.GpapMemoryError):
        a.update_clauses(remove=[gone])
    _core.set_mem_limit(None, 0)
    want = fixpoint(_engine(nv, f0))
    assert want[2] > 0 and want[3] > 0, "precondition: a literal fails and the chase runs"
    assert fixpoint(a) == want


def test_replace_finds_the_clause_it_names_after_earlier_ones_went():
    """Once a clause was removed, a clause's number in the lists is not its id. `replace` still
    checks a named clause against its own literals, one the engine was created with and one added
    later: its literals are taken and its neighbours' refused."""
    created = [[1, 2, 3], [1, 2, 4], [1, 2, 5], [2, 3], [6, 7, 8]]
    e = _engine(9, created)
    e.update_clauses(remove=[0], add=[[3, 4, 5], [3, 4, 6], [7, 9]])
    e.update_clauses(remove=[5])                                   # ids now 1 2 3 4 6 7
    has = {1: [1, 2, 4], 2: [1, 2, 5], 3: [2, 3], 4: [6, 7, 8], 6: [3, 4, 6], 7: [7, 9]}
    assert e.clause_ids().tolist() == sorted(has)
    for i, c in has.items():
        for j, other in has.items():
            if i == j:
                e.vivify(*_flat([c[::-1]]), replace=[i])
            else:
                with pytest.raises(_core.GpapError, match=f"not the clause with the id {i}"):
                    e.vivify(*_flat([other]), replace=[i])


def test_reading_from_an_id_on_is_the_end_of_the_whole_read():
    """gpap_engine_clauses_from gives the ids and marks of the clauses with that id or a later
    one, whether a clause has the id, had it, or none got it yet, and none past the last. Marks
    include clauses of two literals, first and last in the range."""
    rng = random.Random(43)
    nv = 60
    f0 = _planted(rng, nv, 120, [2, 3, 3, 4], _model(rng, nv))
    e = _engine(nv, f0)
    for change in range(3):
        if change:
            ids = e.clause_ids()
            e.update_clauses(remove=ids[ids % 5 == change], add=[[1, 2], [3, 4, 5], [6, 7]])
        e.vivify(*_flat([c for c in f0 if len(c) > 2][:20]), mark=change + 1)
        ids, marks = e.clause_ids(), e.clause_marks()
        assert (marks == _core.MARK_NONE).any() and (marks == change + 1).any()
        for start in (0, 1, 5, 6, 60, len(f0) - 1, len(f0), e.next_clause_id - 1,
                      e.next_clause_id, e.next_clause_id + 9, 2 ** 31 - 1, 2 ** 31, 2 ** 63 - 1):
            assert np.array_equal(e.clause_ids(start), ids[ids >= start]), start
            assert np.array_equal(e.clause_marks(start), marks[ids >= start]), start
    with pytest.raises(_core.GpapError, match="never negative"):
        e.clause_ids(-1)
