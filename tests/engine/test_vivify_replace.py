"""`gpap_vivify_options::replace`: a vivify call that puts its results back itself, each shortened
clause in place of the engine's clause it came from.

The option is a shorthand, so the oracle is the long way: the same call without it, then one
`gpap_engine_update_clauses` that removes the ids of the shortened clauses and adds what is left of
them, in the call's order.
"""
import ctypes
import random

import numpy as np
import pytest

from gpap.engine import _core
from tests.engine.test_add_clauses import _assert_same, _engine, _flat, _sets
from tests.engine.test_add_clauses import _no_limit  # noqa: F401  (an autouse fixture)
from tests.engine.test_update_clauses import _made_by  # noqa: F401  (an autouse fixture)
from tests.engine.test_vivify import _kept
from tests.support import implied_clauses, random_cnf

pytestmark = pytest.mark.engine


def _case(seed, n=80):
    """(nv, clauses of the formula, ids to vivify, their literals in an order of their own): the
    formula ends with `n` clauses the rest implies, and the call names those and six of the
    rest."""
    rng = random.Random(seed)
    nv = 60
    formula = random_cnf(rng, nv, 100, kmin=2, kmax=4)
    formula = [list(dict.fromkeys(c)) for c in formula]
    learned = [list(dict.fromkeys(c)) for c in implied_clauses(rng, formula, nv, n)]
    whole = formula + learned
    ids = rng.sample(range(len(formula)), 6) + list(range(len(formula), len(whole)))
    rng.shuffle(ids)
    return nv, whole, ids, [rng.sample(whole[i], len(whole[i])) for i in ids]


def _by_hand(engine, lits, off, ids, keep):
    """The update `replace` stands for."""
    kept = _kept(lits, off, keep)
    cut = [i for i, c in enumerate(kept) if ids[i] >= 0 and len(c) < off[i + 1] - off[i]]
    engine.update_clauses(remove=[ids[i] for i in cut], add=[kept[i] for i in cut])
    return cut, kept


@pytest.mark.parametrize("shift", [0, 32])
@pytest.mark.parametrize("options", [{}, dict(window=1), dict(prefix=True), dict(mark=4, window=2)],
                         ids=str)
def test_a_replacing_call_is_the_call_and_the_update_by_hand(monkeypatch, options, shift):
    """The flags and the counts are the plain call's; the engine's clauses, their ids and their
    order, its baseline and its answers are those after the update by hand. Every fifth clause is named -1, "not the engine's":
    it is vivified and nothing of it is put back. Some results have one or two literals, so they
    leave the packed words."""
    monkeypatch.delenv("GPAP_SHIFT", raising=False)
    nv, whole, ids, clauses = _case(1)
    ids = [-1 if i % 5 == 0 else c for i, c in enumerate(ids)]
    lits, off = _flat(clauses)
    a, b = _engine(nv, whole, force_shift=shift), _engine(nv, whole, force_shift=shift)
    keep, st = a.vivify(lits, off, replace=ids, **options)
    want, plain = b.vivify(lits, off, **options)
    cut, kept = _by_hand(b, lits, off, ids, want)
    assert np.array_equal(keep, want)
    assert (st.walked, st.tests, st.removed, st.shortened) == \
           (plain.walked, plain.tests, plain.removed, plain.shortened)
    assert len(cut) > 10 and st.shortened > len(cut)
    assert {1, 2} & {len(kept[i]) for i in cut} and any(len(kept[i]) > 2 for i in cut)
    assert np.array_equal(a.clause_ids(), b.clause_ids())
    assert a.next_clause_id == b.next_clause_id == len(whole) + len(cut)
    _assert_same(a, b, _sets(random.Random(2), nv, 200))


def _used_and_shortened(rng, sizes):
    """Clauses that one call both uses and shortens, one for each size k, over variables of their
    own: W = (K | s), with K of k literals. K follows from four clauses that split on two more
    variables, which unit propagation does not see, and s fails by two binary clauses, so the walk
    takes s off W and nothing else. Only W lets it take m off (K | s | m), which is not a clause of
    the formula. Returns (nv, formula, [(id of W, W, K, (K | s | m))])."""
    nv, formula, found = 0, [], []
    for k in sizes:
        v = [x if rng.random() < 0.5 else -x for x in range(nv + 1, nv + k + 7)]
        nv += k + 6
        K, (s, m, t, c, d, e) = v[:k], v[k:]
        formula += [K + [c, d], K + [c, -d], K + [-c, e], K + [-c, -e], [-s, t], [-s, -t]]
        found.append((len(formula), K + [s], K, K + [s, m]))
        formula.append(K + [s])
    return nv, formula, found


@pytest.mark.parametrize("step", [1, -1], ids=["ids_up", "ids_down"])
def test_a_replacement_keeps_the_mark_of_the_clause_it_replaces(step):
    """What is left of a clause takes the clause's mark with its place, 0 or a call's number, and
    MARK_NONE once it has two literals; the clauses that stay keep theirs. The call may name its
    clauses in any order, and the replacements come in that order. A clause added by an update of
    the caller's starts at 0."""
    nv, whole, found = _used_and_shortened(random.Random(3), [3, 2, 4, 3])
    e = _engine(nv, whole)
    e.vivify(*_flat([wide for *_, wide in found[:3]]), mark=4)
    want = {i: 0 if len(c) > 2 else _core.MARK_NONE for i, c in enumerate(whole)}
    want |= {i: 4 for i, *_ in found[:3]}
    assert dict(zip(e.clause_ids().tolist(), e.clause_marks().tolist())) == want
    named = found[::step]
    lits, off = _flat([w for _, w, _, _ in named])
    keep, _ = e.vivify(lits, off, replace=[i for i, *_ in named])
    assert _kept(lits, off, keep) == [k for _, _, k, _ in named]
    for n, (i, _, k, _) in enumerate(named):
        mark = want.pop(i)
        want[len(whole) + n] = mark if len(k) > 2 else _core.MARK_NONE
    assert dict(zip(e.clause_ids().tolist(), e.clause_marks().tolist())) == want
    assert list(want.values())[-4:] == [4, _core.MARK_NONE, 4, 0][::step]
    e.update_clauses(add=[[1, 2, 3]])
    assert e.clause_marks()[-1] == 0


@pytest.mark.parametrize("window", [2, 1])
@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_marking_and_replacing_in_one_call_loses_no_conflict_it_found(mode, window):
    """After a call that marks and replaces, every long clause that reads 0 can go: each test of the
    walk that conflicted, rebuilt here from the flags, still conflicts, since a clause the call used
    and then shortened keeps the call's number and says more than it did. The control: with the
    replacements gone too, as if they had come back with no mark, some test no longer conflicts."""
    nv, whole, found = _used_and_shortened(random.Random(5), [3, 4, 5] * 4)
    clauses = [c for _, w, _, wide in found for c in (w, wide)]
    ids = [x for i, *_ in found for x in (i, -1)]
    lits, off = _flat(clauses)
    e = _engine(nv, whole, mode=mode)
    keep, st = e.vivify(lits, off, mark=1, replace=ids, window=window)
    assert _kept(lits, off, keep) == [k for _, _, k, _ in found for _ in range(2)]
    tests = []
    for i, c in enumerate(clauses):
        k = keep[off[i]:off[i + 1]]
        tests += [[c[p]] + [-l for j, l in enumerate(c) if j != p and (j > p or k[j])]
                  for p in np.flatnonzero(~k)]
    assert len(tests) == st.removed == 3 * len(found)
    at, marks = e.clause_ids(), e.clause_marks()
    e.update_clauses(remove=at[marks == 0])
    assert e.check_sets(*_flat(tests))[0].all()
    e.update_clauses(remove=at[(marks == 1) & (at >= len(whole))])
    assert not e.check_sets(*_flat(tests))[0].all()


def test_a_replacing_call_that_shortens_nothing_leaves_the_formula_alone():
    """With no literal to take off there is no update: the ids stay, and so do the call's rows,
    which an update gives back."""
    rng = random.Random(3)
    nv = 40
    whole = [rng.sample(range(1, nv + 1), 3) for _ in range(30)]        # all positive: no conflict
    e = _engine(nv, whole)
    lits, off = _flat(whole)
    keep, st = e.vivify(lits, off, replace=range(30))
    assert keep.all() and st.shortened == 0
    assert e.clause_ids().tolist() == list(range(30)) and e.next_clause_id == 30
    assert e.K == 30                                    # a row a clause that fits the window


def test_a_cut_call_replaces_the_clauses_it_finished():
    """A call its budget cuts puts back what it walked and nothing else."""
    nv, whole, _, clauses = _case(4, n=300)
    many = whole + clauses * 40
    lits, off = _flat(clauses * 40)
    e = _engine(nv, many)
    keep, st = e.vivify(lits, off, seconds=1e-6, replace=range(len(whole), len(many)))
    assert st.stopped == "deadline" and 0 < st.walked < st.clauses
    kept = _kept(lits, off, keep)
    cut = {len(whole) + i for i, c in enumerate(kept) if len(c) < off[i + 1] - off[i]}
    assert st.shortened == len(cut) > 0
    assert set(range(len(many))) - set(e.clause_ids().tolist()) == cut
    assert e.next_clause_id == len(many) + len(cut)


def test_a_clause_that_is_not_the_named_one_is_refused():
    """The engine takes a clause off only for one that says more, so it checks that the literals
    given are the named clause's, in any order: a literal more, one fewer, one other, one given
    twice, the clause beside it, of every length; and an id no clause has, one removed before, or
    one named twice. Each is refused with GPAP_ERR_ARG before anything runs, and nothing
    changes."""
    whole = [[1, 2, 3], [-1, 2, 4, 5], [2, 3], [-3, 4], [6], [1, 2, 4], [3, 4, 5]]
    e = _engine(8, whole)
    e.update_clauses(remove=[6])
    before = e.queue_stats()[0]

    def refused(clauses, ids, why):
        with pytest.raises(_core.GpapError, match=why) as err:
            e.vivify(*_flat(clauses), replace=ids)
        assert err.value.status == 1, why
        assert e.clause_ids().tolist() == [0, 1, 2, 3, 4, 5] and e.next_clause_id == 7

    ok = [3, 1, 2]
    for bad in ([1, 2], [1, 2, 3, 4], [1, 2, -3], [1, 2, 2], [1, 2, 3, 3], [1, 2, 4], []):
        refused([[4, -1, 5, 2], bad], [1, 0], "clause 1 .*is not the clause with the id 0")
    for bad in ([2], [2, -3], [2, 2], [2, 3, 1], [-3, 4]):
        refused([ok, bad], [0, 2], "clause 1 .*is not the clause with the id 2")
    for bad in ([-6], [6, 6], [1], [6, 7]):
        refused([bad], [4], "clause 0 .*is not the clause with the id 4")
    refused([ok], [7], "no clause has the id 7")
    refused([ok], [-2], "no clause has the id -2")
    refused([[3, 4, 5]], [6], "id 6 was removed before")
    refused([ok, ok], [0, 0], "id 0 is listed twice")
    assert e.queue_stats()[0] == before, "a refused call launched"
    for bad in ([0], [0, 1, 2]):
        with pytest.raises(ValueError, match="replace"):
            e.vivify(*_flat([ok, [4, -1, 5, 2]]), replace=bad)
    e.vivify(*_flat([ok, [4, -1, 5, 2], [3, 2], [6]]), replace=[0, 1, 2, 4])


def test_a_failed_replacement_keeps_the_formula_and_reports_the_results():
    """Where the call's rows fit under the limit and the new formula does not fit beside the old
    one, the call fails with GPAP_ERR_MEMORY, the formula and its ids stay as they were, and the
    flags and the stats are the call's, so a caller can still use them. Without the limit the
    same call goes through."""
    nv, whole, ids, clauses = _case(6)
    rng = random.Random(7)
    pad = [[abs(l) + nv for l in rng.sample(range(1, 2001), 3)] for _ in range(100_000)]
    e = _engine(nv + 2000, whole + pad, force_shift=16)
    lits, off = _flat(clauses)
    want, plain = e.vivify(lits, off)
    e.trim()
    row = 4 * e.num_long + 40 * (nv + 2000)
    _core.set_mem_limit(_core.mem_held(0) + 3 * row + (1 << 17), 0)
    keep = np.ones(lits.size, dtype=np.int8)
    st = _core.VivifyStats()
    named = np.array(ids, dtype=np.int64)
    opts = _core.VivifyOptions(replace=named.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))

    def call():
        return _core.load().gpap_vivify(e._h, _core._p(lits, ctypes.c_int32),
                                        _core._p(off, ctypes.c_int64), len(off) - 1,
                                        ctypes.byref(opts), _core._p(keep, ctypes.c_int8),
                                        ctypes.byref(st))

    assert call() == 6                                                  # GPAP_ERR_MEMORY
    assert np.array_equal(keep.astype(bool), want)
    assert (st.walked, st.removed, st.shortened) == (plain.walked, plain.removed, plain.shortened)
    assert e.next_clause_id == e.num_clauses == len(whole) + len(pad)
    _core.set_mem_limit(None, 0)
    assert call() == 0 and np.array_equal(keep.astype(bool), want)
    assert e.next_clause_id == len(whole) + len(pad) + st.shortened


def test_the_public_engine_marks_replaces_and_drops():
    """The round a solver makes, on `BCPEngine` alone: vivify some clauses with a mark and put the
    results back, read which clauses the call used, and drop the learned ones it did not.
    The engine then equals one updated by hand."""
    from gpap.engine import BCPEngine, CnfFormula
    nv, whole, ids, clauses = _case(9)
    ids, clauses, learned = ids[:30], clauses[:30], 100
    f = CnfFormula()
    f.init_formula(nv, whole)
    e = BCPEngine(f)
    lits, off = _flat(clauses)
    keep, st = e.vivify(lits, off, mark=1, replace=ids)
    all_ids, marks = e.clause_ids(), e.clause_marks()
    drop = all_ids[(all_ids >= learned) & (all_ids < len(whole)) & (marks < 1)]
    assert drop.size > 0 and st.shortened > 0
    e.update_clauses(remove=drop)
    twin = _engine(nv, whole)
    want, _ = twin.vivify(lits, off)
    _by_hand(twin, lits, off, ids, want)
    twin.update_clauses(remove=drop)
    assert np.array_equal(keep, want) and np.array_equal(e.clause_ids(), twin.clause_ids())
    assert e.next_clause_id == twin.next_clause_id
    ids, marks = e.clause_ids(), e.clause_marks()
    for start in (learned, len(whole), e.next_clause_id):
        assert np.array_equal(e.clause_ids(start), ids[ids >= start]), start
        assert np.array_equal(e.clause_marks(start), marks[ids >= start]), start
    assert 0 < e.clause_ids(len(whole)).size < ids.size
    _assert_same(e._core, twin, _sets(random.Random(2), nv, 100))
