"""gpap_engine_update_clauses (cpp/src/formula_state.cpp): clauses removed from a live engine and
others added in one step, and the ids that name them.

The engine must answer exactly as a new engine built on the clauses that stay and the new ones,
with every literal the old baseline had fixed assumed. Every comparison is against such a fresh
engine, or against a plain dict from id to clause kept beside the engine.
"""
import ctypes
import gc
import random

import numpy as np
import pytest

from gpap.engine import _core
from gpap.engine.probe import LiteralProbe
from tests.engine.test_add_clauses import (_assert_same, _engine, _flat, _model, _planted,
                                           _sets)
from tests.engine.test_add_clauses import _no_limit  # noqa: F401  (an autouse fixture)

pytestmark = pytest.mark.engine


@pytest.fixture(autouse=True, params=["device", "host"])
def _made_by(request, monkeypatch):
    """Every test runs twice: the device makes the changed formula, and the host does
    (GPAP_SPLICE=0), as for a plug without the kernels and a change whose upload does not fit."""
    if request.param == "host":
        monkeypatch.setenv("GPAP_SPLICE", "0")


def _root(engine):
    """The literals the engine's baseline fixes, in DIMACS."""
    true = np.flatnonzero(engine.flushed_assignment())
    return [int(j // 2 + 1) * (1 if j % 2 == 0 else -1) for j in true]


def _rebuilt(nv, clauses, root, **kw):
    """What an update must equal: a new engine on `clauses`, the old baseline's literals assumed."""
    e = _engine(nv, clauses, **kw)
    e.assume_units(root)
    return e


_KINDS = {"unit": [1], "binary": [2], "long": [3, 4, 5], "mixed": [1, 2, 3, 4]}


@pytest.mark.parametrize("kind", list(_KINDS))
@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("shift", [16, 8, 32])
def test_an_update_answers_as_a_rebuild(kind, mode, shift):
    """Engine(F0), assume U, then remove R and add C answers as Engine(F0 - R + C) with the old
    baseline assumed: the words of the clauses that stay move with them, in both word types, and
    what the new clauses force is propagated. R holds a third of the clauses of the kind, the
    first and the last of them included. The control: keeping R changes some set's conflict or
    count, so an update that left it in would not pass."""
    rng = random.Random(f"update-{kind}-{mode}-{shift}")
    nv = 60
    model = _model(rng, nv)
    f0 = _planted(rng, nv, 170, [1, 2, 2, 3, 3, 3, 4, 4], model)
    add = _planted(rng, nv, 30, _KINDS[kind], model)
    units = [v if model[v] else -v for v in rng.sample(range(1, nv + 1), 3)]
    of_kind = [i for i, c in enumerate(f0) if len(c) in _KINDS[kind]]
    gone = {of_kind[0], of_kind[-1], *rng.sample(of_kind, len(of_kind) // 3)}
    order = rng.sample(sorted(gone), len(gone))                  # the ids come in any order
    opts = dict(mode=mode, force_shift=shift)

    a = _engine(nv, f0, **opts)
    a.assume_units(units)
    root = _root(a)
    a.update_clauses(remove=order, add=add)
    kept = [c for i, c in enumerate(f0) if i not in gone]
    sets = _sets(rng, nv, 200)
    b = _rebuilt(nv, kept + add, root, **opts)
    _assert_same(a, b, sets)
    if kind != "unit":          # a removed unit stays fixed by the baseline: nothing to see
        lits, off = _flat(sets)
        whole = _rebuilt(nv, f0 + add, root, **opts)
        assert any(not np.array_equal(x, y) for x, y in
                   zip(b.check_sets(lits, off)[:2], whole.check_sets(lits, off)[:2]))


def test_ids_never_change_and_are_never_given_again():
    """Over twelve rounds of adds, removals and both, the engine's ids are those of a dict kept
    beside it that hands out the next number to every new clause and never one twice; they are
    ascending; and they are the order of gpap_sat_rows' columns: each column holds the count of
    its own clause's literals that the baseline has not falsified. The last formula is compared
    whole with a rebuild."""
    rng = random.Random(21)
    nv = 60
    model = _model(rng, nv)
    f0 = _planted(rng, nv, 120, [1, 2, 3, 3, 4], model)
    a = _engine(nv, f0)
    book, following = dict(enumerate(f0)), len(f0)
    assert a.clause_ids().tolist() == list(range(len(f0))) and a.next_clause_id == following
    for step in range(12):
        new = [] if step % 4 == 2 else _planted(rng, nv, rng.randint(1, 25), [1, 2, 3, 4], model)
        out = [] if step % 4 == 0 else rng.sample(sorted(book), rng.randint(1, 30))
        if out:
            a.update_clauses(remove=out, add=new)
        else:
            a.add_clauses(new)
        for i in out:
            del book[i]
        for c in new:
            book[following] = c
            following += 1
        assert a.clause_ids().tolist() == sorted(book), f"round {step}"
        assert (a.next_clause_id, a.num_clauses) == (following, len(book)), f"round {step}"
        root = set(_root(a))
        a.reset(1)
        want = [sum(-lit not in root for lit in book[i]) for i in sorted(book)]
        assert a.sat_rows([0])[0].tolist() == want, f"round {step}"
    assert len(book) < following, "precondition: ids were retired"
    _assert_same(a, _rebuilt(nv, [book[i] for i in sorted(book)], sorted(root)),
                 _sets(rng, nv, 150))


@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_one_long_clause_in_anothers_place_leaves_no_stale_words(mode):
    """A check that restores its rows leaves the engine claiming that they hold the baseline's
    words. A long clause in another's place keeps the rows' size, so only the update itself can
    drop that claim. Fails if it does not: the check after it reads the old clause's words and
    misses the conflict."""
    e = _engine(8, [[1, 2, 3], [4, 5, 6]], mode=mode)
    e.assume_units(np.array([-7], np.int32))
    lits, off = _flat([[-1, -2]])
    assert not e.check_sets(lits, off, chunk=1, assignments=True)[0].any()
    e.update_clauses(remove=[0], add=[[1, 2, 7]])
    assert e.check_sets(lits, off, chunk=1, assignments=True)[0].all()


def test_an_engine_can_lose_every_clause_and_take_new_ones():
    """With no clause left the engine propagates nothing but its baseline, and the clauses added
    next get the ids after the removed ones, not the first positions again. A removed id stays
    refused, though the engine then has no list of ids to look in."""
    rng = random.Random(22)
    nv = 40
    model = _model(rng, nv)
    f0 = _planted(rng, nv, 80, [2, 3, 4], model)
    a = _engine(nv, f0)
    root = _root(a)
    a.update_clauses(remove=range(len(f0)))
    assert (a.num_clauses, a.num_long, a.clause_ids().size) == (0, 0, 0)
    assert a.next_clause_id == len(f0)
    with pytest.raises(_core.GpapError, match="id 0 was removed before"):
        a.update_clauses(remove=[0])
    sets = _sets(rng, nv, 60)
    assert not a.check_sets(*_flat(sets))[0].any()
    new = _planted(rng, nv, 50, [2, 3, 4], model)
    a.add_clauses(new)
    assert a.clause_ids().tolist() == list(range(len(f0), len(f0) + len(new)))
    _assert_same(a, _rebuilt(nv, new, root), sets)


def _refused(case, n):
    """(remove, add, what the message says) for an engine of `n` clauses that lost clause 5."""
    return {"never_given": ([3, n], [], f"no clause has the id {n}"),
            "negative": ([-1], [], "no clause has the id -1"),
            "already_removed": ([3, 5], [[1, 2]], "id 5 was removed before"),
            "twice": ([3, 7, 3], [], "id 3 is listed twice"),
            "bad_literal": ([3], [[1, 2], [1, 61]], "literal 61 out of range")}[case]


@pytest.mark.parametrize("case", ["never_given", "negative", "already_removed", "twice",
                                  "bad_literal"])
def test_a_refused_update_changes_nothing(case):
    """An id no clause has, or one listed twice, and a literal the formula cannot hold are refused
    by name before anything moves: neither half of the update happens, and the rows stay."""
    rng = random.Random(23)
    nv = 60
    f0 = _planted(rng, nv, 150, [1, 2, 3, 4], _model(rng, nv))
    a = _engine(nv, f0)
    root = _root(a)
    a.update_clauses(remove=[5])
    a.reset(4)
    ids = a.clause_ids().tolist()
    remove, add, why = _refused(case, len(f0))
    with pytest.raises(_core.GpapError, match=f"gpap_engine_update_clauses.*{why}"):
        a.update_clauses(remove=remove, add=add)
    assert a.K == 4, "a refused update must not take the rows"
    assert (a.clause_ids().tolist(), a.next_clause_id) == (ids, len(f0))
    _assert_same(a, _rebuilt(nv, [c for i, c in enumerate(f0) if i != 5], root),
                 _sets(rng, nv, 100))


def test_a_clause_too_long_for_the_word_refuses_the_removals_too():
    """The add half is refused as gpap_engine_add_clauses refuses it (GPAP_ERR_ENVELOPE), and
    then the clause to remove stays."""
    rng = random.Random(24)
    nv = 400
    f0 = _planted(rng, nv, 300, [2, 3], _model(rng, nv))
    a = _engine(nv, f0, force_shift=8)
    with pytest.raises(_core.EnvelopeError, match="gpap_engine_update_clauses.*packed word"):
        a.update_clauses(remove=[0], add=[list(range(1, 301))])
    assert a.clause_ids().tolist() == list(range(len(f0)))


def test_the_c_call_checks_its_pointers_and_counts():
    """The raw call: nothing to remove and nothing to add is a no-op that keeps the rows; a
    negative count, a count with no array, and a NULL engine are GPAP_ERR_ARG; and
    gpap_engine_clause_ids fills either output alone."""
    rng = random.Random(25)
    nv = 40
    f0 = _planted(rng, nv, 80, [2, 3], _model(rng, nv))
    a = _engine(nv, f0)
    a.reset(4)
    lib = _core.load()
    one = (ctypes.c_int64 * 1)(0)
    update = lib.gpap_engine_update_clauses
    assert update(a._h, None, 0, None, None, 0) == 0
    for args in ((a._h, None, 1, None, None, 0), (a._h, one, -1, None, None, 0),
                 (a._h, one, 1, None, None, 1), (a._h, one, 1, None, None, -1),
                 (None, one, 1, None, None, 0)):
        assert update(*args) == 1, args
        assert b"gpap_engine_update_clauses" in lib.gpap_last_error()
    assert (a.K, a.num_clauses) == (4, len(f0))
    following = ctypes.c_int64(-1)
    ids = (ctypes.c_int64 * len(f0))()
    assert lib.gpap_engine_clause_ids(a._h, None, ctypes.byref(following)) == 0
    assert lib.gpap_engine_clause_ids(a._h, ids, None) == 0
    assert (following.value, list(ids)) == (len(f0), list(range(len(f0))))
    assert lib.gpap_engine_clause_ids(None, None, None) == 1


def test_an_empty_clause_gets_no_id_and_an_unsat_formula_stays_unsat():
    """An empty clause makes the formula unsat and, as in the counts, is not one of its clauses:
    the clause after it takes the next id. Removing clauses does not bring the formula back,
    neither from an empty clause nor from two contradictory units that are both removed: the
    baseline keeps what it had."""
    rng = random.Random(26)
    nv = 40
    f0 = _planted(rng, nv, 80, [2, 3], _model(rng, nv))
    a = _engine(nv, f0)
    a.update_clauses(remove=[0], add=[[1, 2], [], [3, 4]])
    n = len(f0)
    assert a.flush_conflict and a.next_clause_id == n + 2
    assert a.clause_ids().tolist() == [*range(1, n), n, n + 1]
    b = _engine(nv, f0)
    b.update_clauses(add=[[1], [-1]])
    assert b.flush_conflict
    b.update_clauses(remove=[n, n + 1])
    assert b.flush_conflict and b.num_clauses == n
    b.reset(4)
    assert b.flags()[1].all()


@pytest.mark.parametrize("room", ["none", "no_row"])
def test_an_update_that_does_not_fit_keeps_the_old_formula_and_its_ids(room):
    """The new formula is built beside the old one, so under a limit that leaves no room for it
    (`none`), or room for it but not for a row of it (`no_row`, a failure after the swap), the
    update fails with GPAP_ERR_MEMORY: the old formula stays, nothing of the new one stays
    counted, and the ids are the old ones, so the same update goes through once there is room."""
    rng = random.Random(27)
    nv = 600
    model = _model(rng, nv)
    f0 = _planted(rng, nv, 4000, [2, 3, 4], model)
    add = _planted(rng, nv, 600, [3, 4], model)
    gone = rng.sample(range(len(f0)), 100)
    kept = [c for i, c in enumerate(f0) if i not in set(gone)]
    gc.collect()
    twin = _engine(nv, f0)
    twin.update_clauses(remove=gone, add=add)
    grown = twin.mem_held_formula
    del twin
    gc.collect()
    a = _engine(nv, f0)
    root = _root(a)
    a.trim()
    held = _core.mem_held(0)
    _core.set_mem_limit(f"{held + (grown if room == 'no_row' else grown // 2)}B", 0)
    with pytest.raises(_core.GpapMemoryError):
        a.update_clauses(remove=gone, add=add)
    assert _core.mem_held(0) == held, "nothing of the new formula may stay counted"
    _core.set_mem_limit(None, 0)
    assert (a.K, a.next_clause_id) == (0, len(f0))
    assert a.clause_ids().tolist() == list(range(len(f0)))
    sets = _sets(rng, nv, 100)
    _assert_same(a, _engine(nv, f0), sets)
    a.update_clauses(remove=gone, add=add)
    _assert_same(a, _rebuilt(nv, kept + add, root), sets)


def test_an_engine_that_replaces_clauses_does_not_grow():
    """Sixty rounds that each put two clauses in place of two: after every one the device holds
    this engine's bytes and nothing else, and at the end no more than a fresh engine on the same
    clauses holds, whose packed initial words, read by a first flush only, an update leaves out."""
    rng = random.Random(28)
    nv = 80
    model = _model(rng, nv)
    f0 = _planted(rng, nv, 200, [2, 3, 4], model)
    gc.collect()
    base = _core.mem_held(0)
    a = _engine(nv, f0)
    book = dict(enumerate(f0))
    for _ in range(60):
        out = rng.sample(sorted(book), 2)
        new = _planted(rng, nv, 2, [2, 3, 4], model)
        first = a.next_clause_id
        a.update_clauses(remove=out, add=new)
        for i in out:
            del book[i]
        book.update({first + j: c for j, c in enumerate(new)})
        assert _core.mem_held(0) - base == a.mem_held
    fresh = _engine(nv, [book[i] for i in sorted(book)])
    word = 8 if fresh.shift == 32 else 4               # the packed word ($GPAP_SHIFT pins it)
    assert a.mem_held_formula == fresh.mem_held_formula - word * fresh.num_long


def test_the_probe_follows_an_update():
    """LiteralProbe.update_clauses refreshes the probe's facts as its add_clauses does: here the
    removal takes back an implication, so a literal that failed no longer does, and the unit
    added with it leaves the free literals."""
    clauses = [[-1, 2], [-1, -2], [3, 4, 5]]
    p = LiteralProbe(5, clauses)
    assert p.probe(size=1).conflicting.tolist() == [[1]]
    p.update_clauses(remove=[1], add=[[3]])
    assert p.clause_ids().tolist() == [0, 2, 3] and p.next_clause_id == 4
    assert p.clause_ids(1).tolist() == [2, 3] and p.clause_ids(4).size == 0
    assert p.num_clauses == 3 and 3 not in p.free_variables().tolist()
    assert len(p.probe(size=1)) == 0


@pytest.mark.gpu             # the sampler's trajectory kernel is CUDA's
def test_a_sampler_refuses_after_its_engine_lost_a_clause():
    """A sampler set itself up for the formula it was made on, so a removal alone stops it, as an
    add does; one made afterwards runs."""
    rng = random.Random(29)
    nv = 60
    a = _engine(nv, _planted(rng, nv, 150, [2, 3, 4], _model(rng, nv)))
    s = _core.Sampler(a, seed=1)
    s.run(10, [(0, 8)], max_chunks=1)
    a.update_clauses(remove=[0])
    with pytest.raises(_core.GpapError, match="gpap_engine_update_clauses"):
        s.run(10, [(0, 8)], max_chunks=1)
    del s
    a.set_mode("auto")
    _core.Sampler(a, seed=1).run(10, [(0, 8)], max_chunks=1)
