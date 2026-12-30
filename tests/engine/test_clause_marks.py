"""Clause marks (`gpap_vivify_options::mark`, `gpap_engine_clause_marks`): which clauses of 3 or
more literals a vivify call used, for a caller that drops the ones no call uses any more.

A call used a clause when, in one of its propagations, the clause was the first to set a literal,
or it conflicted. Which of two clauses that would set the same literal comes first is a matter of
the kernel's order, so no test here asks for one of them by name; what holds in every order is that
the marked clauses are enough for everything the call found, and that each of them could act.
"""
import os
import random

import numpy as np
import pytest

from gpap.engine import _core
from tests.engine.test_add_clauses import _engine, _flat
from tests.engine.test_add_clauses import _no_limit  # noqa: F401  (an autouse fixture)
from tests.engine.test_vivify import _chain, _or_skip_without_a_clock, _run
from tests.reference.bcp import lit_idx, ref_bcp
from tests.support import implied_clauses, random_cnf

pytestmark = pytest.mark.engine

NONE = _core.MARK_NONE


def _marked(engine, lits, off, rule, mark):
    """`_run` with a mark: `rule` 0 is the plain walk, w > 0 the walk with window w, -1 the prefix
    rule."""
    if rule < 0:
        return engine.vivify(lits, off, prefix=True, mark=mark)
    return engine.vivify(lits, off, window=rule if rule > 0 else 1, mark=mark)


def _two_chains(rng, links):
    """Two chains (tests.engine.test_vivify._chain) over their own variables, and around them long
    clauses that no test below can use: some touch a chain's variables and hold two free literals
    besides, some touch nothing. Returns (nv, formula, clause of each chain, positions of each
    chain's long clauses): a chain's clause is its resolvent and one literal too many, which only
    the whole chain takes off."""
    nv, formula, clauses, longs = 0, [], [], []
    for _ in range(2):
        n, chain, a, _, pad = _chain(rng, links, 1)
        move = [[l + nv if l > 0 else l - nv for l in c] for c in chain]
        clauses.append([l + nv if l > 0 else l - nv for l in pad + a])
        longs.append([len(formula) + i for i, c in enumerate(move) if len(c) > 2])
        formula += move
        nv += n
    free = list(range(nv + 1, nv + 41))
    for _ in range(60):
        formula.append([-rng.choice(rng.choice(clauses))] + rng.sample(free, 2))
        formula.append(rng.sample(free, 3))
    return nv + 40, formula, clauses, longs


@pytest.mark.parametrize("rule", [0, 8, -1])
@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_a_call_marks_the_clauses_it_used_with_its_number(mode, rule):
    """Marks are exact where every clause used is needed: shortening a chain's clause takes the
    whole chain, so its long clauses carry the call's number and no other clause a mark, whether
    the propagation visited it or not. A later call on the other chain marks that one and leaves
    the first marks as they were; a call without a mark changes none; and the last call's number
    stands, a smaller one too. Clauses of two literals read MARK_NONE throughout."""
    nv, formula, clauses, longs = _two_chains(random.Random(f"marks-{mode}"), 40)
    e = _engine(nv, formula, mode=mode)
    want = np.array([0 if len(c) > 2 else NONE for c in formula], dtype=np.int32)
    assert np.array_equal(e.clause_marks(), want)
    for chain, mark in ((0, 3), (1, 7), (0, 0), (0, 2)):
        lits, off = _flat([clauses[chain]])
        keep, _ = _marked(e, lits, off, rule, mark)
        assert keep.all() if rule < 0 else (~keep).tolist() == [True] + [False] * 40
        if mark:
            want[longs[chain]] = mark
        assert np.array_equal(e.clause_marks(), want), (chain, mark)


def _case(seed, rule):
    rng = random.Random(seed)
    nv = 60
    formula = random_cnf(rng, nv, 110 if rule < 0 else 150, kmin=2, kmax=4)
    return nv, formula, implied_clauses(rng, formula, nv, 60)


@pytest.mark.parametrize("stops", [False, True])
@pytest.mark.parametrize("shift", [0, 32])
@pytest.mark.parametrize("rule", [0, 3, -1])
@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_the_marked_clauses_are_enough_for_what_the_call_found(monkeypatch, mode, rule, shift,
                                                               stops):
    """With every long clause the call did not mark removed, the same call gives the same flags:
    each literal a propagation set, and each conflict, came from a marked clause or one of two
    literals. In both modes, on both word types, in the plain builds and in those that stop at a
    deadline (here after every clause). The window is 3 because on these inputs one of 4 also
    passes with a base that marks nothing. The control: with the marked ones removed instead, it
    does not."""
    monkeypatch.delenv("GPAP_SHIFT", raising=False)
    nv, formula, clauses = _case(21, rule)
    lits, off = _flat(clauses)
    opts = dict(mode=mode, force_shift=shift)
    e, other = _engine(nv, formula, **opts), _engine(nv, formula, **opts)
    if stops:
        monkeypatch.setenv("GPAP_QUEUE_CLOCK", "1")
        monkeypatch.setenv("GPAP_QUEUE_WATCHDOG", "1")
        monkeypatch.setenv("GPAP_QUEUE_SLICE", "0")
    keep, _ = _or_skip_without_a_clock(e, lambda: _marked(e, lits, off, rule, 1))
    assert np.array_equal(keep, _run(other, lits, off, rule)[0]), "marking changed a flag"
    ids, marks = e.clause_ids(), e.clause_marks()
    used, unused = ids[marks == 1], ids[marks == 0]
    assert used.size > 5 and unused.size > 5 and set(np.unique(marks)) == {0, 1, NONE}
    e.update_clauses(remove=unused)
    assert np.array_equal(_run(e, lits, off, rule)[0], keep)
    other.update_clauses(remove=used)
    assert not np.array_equal(_run(other, lits, off, rule)[0], keep)


@pytest.mark.parametrize("stop", ["clock", "between"])
def test_the_marks_of_a_cut_call_are_enough_for_the_clauses_it_walked(monkeypatch, stop):
    """A call its budget cuts has marked what the clauses it finished needed: with every other long
    clause removed, those clauses get the same flags. Each needs a whole chain, so one finished
    clause tells. Under both stopping rules
    (tests.engine.test_vivify.test_vivify_budget_ends_with_the_clauses_that_finished)."""
    if os.environ.get("OCLGRIND_LOG"):
        pytest.skip("10,000 clauses are past what Oclgrind simulates in a laptop's memory")
    nv, formula, two, _ = _two_chains(random.Random("cut"), 20)
    clauses = [two[i % 2] for i in range(10000)]
    lits, off = _flat(clauses)
    e = _engine(nv, formula)
    _run(e, lits, off, 4)                                       # sized, and its kernels loaded
    monkeypatch.setenv("GPAP_QUEUE_CLOCK", "1" if stop == "clock" else "0")
    keep, st = _or_skip_without_a_clock(e, lambda: e.vivify(lits, off, window=4, mark=1,
                                                            seconds=1e-6))
    assert st.stop == 2 and 0 < st.walked < len(clauses) and not keep.all()
    done = sorted(range(len(clauses)), key=lambda i: off[i] - off[i + 1])[:st.walked]
    unused = e.clause_ids()[e.clause_marks() == 0]
    assert unused.size > 5
    e.update_clauses(remove=unused)
    again, _ = _run(e, *_flat([clauses[i] for i in done]), 4)
    assert np.array_equal(again, np.concatenate([keep[off[i]:off[i + 1]] for i in done]))


def _can_act(formula, assumed):
    """The clauses that could set a literal or conflict in some order of propagating `assumed`: the
    closure goes on past conflicts, so it holds whatever a run that stops at one had set."""
    index = [[lit_idx(l) for l in c] for c in formula]
    true, grew = set(assumed), True
    while grew:
        grew = False
        for c in index:
            for l in c:
                if l not in true and all(x ^ 1 in true for x in c if x != l):
                    true.add(l)
                    grew = True
    return {i for i, c in enumerate(index) if sum(l ^ 1 not in true for l in c) <= 1}


@pytest.mark.parametrize("rule", [0, 4])
@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_a_marked_clause_could_act(mode, rule):
    """No clause is marked for being visited alone: each marked one had at most one literal not
    false in some state one of the call's tests can reach, by a reference that takes every order
    into account. The formula is loose, so many clauses that lose a literal never get there."""
    rng = random.Random(5)
    nv = 60
    formula = random_cnf(rng, nv, 90, kmin=2, kmax=5)
    clauses = implied_clauses(rng, formula, nv, 8)
    act, visited = set(), set()
    for clause in clauses:
        cur, p = list(clause), 0
        while p < len(cur) >= 2:
            test = [lit_idx(l if j == p else -l) for j, l in enumerate(cur)]
            act |= _can_act(formula, test)
            conflict, true = ref_bcp(formula, test)
            visited |= {i for i, c in enumerate(formula) if any(lit_idx(l) ^ 1 in true for l in c)}
            if conflict:
                del cur[p]
            else:
                p += 1
    e = _engine(nv, formula, mode=mode)
    lits, off = _flat(clauses)
    _marked(e, lits, off, rule, 9)
    marked = set(np.flatnonzero(e.clause_marks() == 9).tolist())
    assert marked and marked <= act
    assert len({i for i in visited if len(formula[i]) > 2} - act) >= 5, "every visited one can act"


def test_a_mark_follows_its_clause_through_changes_of_the_formula():
    """Over eight rounds of removals and adds with a marking call after each, every clause that
    stays keeps its mark under its id, a new clause starts at 0, and one of two literals reads
    MARK_NONE; so do an add alone, a trim and units assumed in between."""
    rng = random.Random(33)
    nv = 60
    formula = random_cnf(rng, nv, 150, kmin=2, kmax=4)
    lits, off = _flat(implied_clauses(rng, formula, nv, 40))
    e = _engine(nv, formula)
    keep, _ = e.vivify(lits, off, mark=1)
    marks = dict(zip(e.clause_ids().tolist(), e.clause_marks().tolist()))
    moved = 0
    for turn in range(2, 10):
        gone = rng.sample(sorted(marks), 9) if turn != 5 else []
        new = random_cnf(rng, nv, 12, kmin=2, kmax=4)
        first = e.next_clause_id
        if gone:
            e.update_clauses(remove=gone, add=new)
        else:
            e.add_clauses(new)
        for i in gone:
            del marks[i]
        marks |= {first + k: 0 if len(set(c)) > 2 else NONE for k, c in enumerate(new)}
        assert not e.flush_conflict, "the inputs must leave the formula open at the root"
        e.trim()
        assert dict(zip(e.clause_ids().tolist(), e.clause_marks().tolist())) == marks, turn
        e.vivify(lits, off, mark=turn)
        now = dict(zip(e.clause_ids().tolist(), e.clause_marks().tolist()))
        assert all(now[i] in (m, turn) for i, m in marks.items())
        moved += sum(0 < m < turn for m in now.values())
        marks = now
    assert moved > 0, "no older mark was ever carried"


def test_marks_take_memory_from_the_first_call_that_marks():
    """An engine that never marks holds no byte for marks, and reads 0 for every long clause; the
    first marking call takes 4 bytes a long clause, on the formula's side, and later ones no
    more. A formula with no long clause has nothing to mark, and the call runs."""
    rng = random.Random(4)
    nv = 40
    formula = random_cnf(rng, nv, 120, kmin=2, kmax=3)
    e = _engine(nv, formula)
    lits, off = _flat(implied_clauses(rng, formula, nv, 50))
    held = e.mem_held_formula
    e.vivify(lits, off)
    assert e.mem_held_formula == held
    assert set(np.unique(e.clause_marks())) == {0, NONE}
    for mark in (1, 2):
        e.vivify(lits, off, mark=mark)
        assert e.mem_held_formula == held + 4 * e.num_long
    short = _engine(3, [[1, 2], [-2, 3]])
    keep, _ = short.vivify(*_flat([[1, 3]]), mark=1)
    assert keep.all() and short.clause_marks().tolist() == [NONE, NONE]


@pytest.mark.parametrize("mark", [-1, NONE])
def test_a_mark_out_of_range_is_refused(mark):
    """A negative number, and the one that says "carries no mark", are refused with
    GPAP_ERR_ARG."""
    e = _engine(3, [[1, 2, 3], [-2, 3]])
    with pytest.raises(_core.GpapError, match="mark must be") as err:
        e.vivify(*_flat([[1, 3]]), mark=mark)
    assert err.value.status == 1


def test_the_marks_are_counted_before_the_rows_are_sized():
    """Under a limit with room for a quarter of the marks beside the 24 rows a reset left, a
    marking call runs, gives the flags of an unlimited one, and GPAP's peak stays under the limit:
    its sizing counts the marks and takes them once it has given back the rows that do not fit
    beside them. A sizing that forgot them, or took them first, is refused here."""
    rng = random.Random(8)
    nv = 2000
    some = [rng.sample(range(1, nv + 1), 3) for _ in range(4000)]
    e = _engine(nv, some * 100, force_shift=16)
    lits, off = _flat([[1, 2, 3, 4]] * 64)
    want, _ = e.vivify(lits, off)
    e.trim()
    e.reset(24)
    _core.set_mem_limit(_core.mem_held(0) + e.num_long, 0)
    _core.mem_reset_peak(0)
    keep, st = e.vivify(lits, off, mark=1)
    assert np.array_equal(keep, want) and st.walked == 64 and 2 <= e.K <= 24
    assert _core.mem_peak(0) <= _core.mem_limit(0)
