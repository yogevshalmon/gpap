"""gpap_probe_fixpoint (cpp/src/fixpoint.cpp): the width-1 failed-literal fixpoint in the core.

The root it reaches is unique, so every comparison here is against a reference that reaches it
another way: today's rounds on the engine (probe every free literal, fold the failed ones with
gpap_assume_units, repeat) and, on small formulas, the pure-Python reference BCP. Which literals
fail depends on the schedule, so the failed list is checked for what it must be (entailed, and
nothing left to fail), never against a list.
"""
import random

import numpy as np
import pytest

from gpap.engine import _core
from gpap.engine.probe import LiteralProbe, ProbeBudget
from tests.reference.bcp import ref_bcp

pytestmark = pytest.mark.engine


@pytest.fixture(autouse=True)
def _no_limit(monkeypatch):
    """A memory limit and the reserve are process state: no test here may inherit one."""
    monkeypatch.delenv("GPAP_MEM_LIMIT", raising=False)
    monkeypatch.delenv("GPAP_MEM_RESERVE", raising=False)
    monkeypatch.delenv("GPAP_VRAM_BUDGET_MIB", raising=False)
    yield
    if _core.available():
        _core.set_mem_limit(None, 0)
        _core.set_mem_reserve(None, 0)


def _engine(nv, clauses, **kw):
    return _core.Engine(_core.Formula.from_clauses(nv, clauses), **kw)


def _model(rng, nv):
    return {v: rng.random() < 0.5 for v in range(1, nv + 1)}


def _planted(rng, nv, n, lens, model, among=None):
    """`n` random clauses of the given lengths over `among` (default every variable), each
    satisfied by `model`."""
    among = list(among) if among is not None else list(range(1, nv + 1))
    out = []
    while len(out) < n:
        vs = rng.sample(among, rng.choice(lens))
        c = [v if rng.random() < 0.5 else -v for v in vs]
        if any((lit > 0) == model[abs(lit)] for lit in c):
            out.append(c)
    return out


def _chain(rng, links, noise):
    """A chain of failed literals no single round finds more than one link of: p_0 fails at the
    root, and p_i fails only once ~p_{i-1} holds, through (p_{i-1} | ~p_i | q_i) and
    (p_{i-1} | ~p_i | ~q_i). The variables are shuffled, so a pass in index order does not
    follow the chain by luck, and `noise` planted clauses on other variables surround it (on
    the chain's own they would let a link fail early, through another path)."""
    nv = 2 * links + 40
    perm = list(range(1, nv + 1))
    rng.shuffle(perm)
    p = perm[:links]
    q = perm[links:2 * links]
    clauses = [[-p[0], q[0]], [-p[0], -q[0]]]
    for i in range(1, links):
        clauses += [[p[i - 1], -p[i], q[i]], [p[i - 1], -p[i], -q[i]]]
    model = _model(rng, nv)
    for v in p:
        model[v] = False
    clauses += _planted(rng, nv, noise, [2, 3, 4], model, among=perm[2 * links:])
    rng.shuffle(clauses)
    return nv, clauses, p


def _rounds_root(nv, clauses, **kw):
    """Today's fixpoint on the engine: probe every free literal, fold every failed one, repeat."""
    e = _engine(nv, clauses, **kw)
    rounds = 0
    while not e.flush_conflict:
        with e.probe_combinations(None, 1) as s:
            failed = s.conflicts().reshape(-1)
        rounds += 1
        if len(failed) == 0:
            break
        e.assume_units((-failed).astype(np.int32))
    return (None if e.flush_conflict else e.flushed_assignment()), rounds


def _fixpoint(nv, clauses, engine_kw=None, **kw):
    e = _engine(nv, clauses, **(engine_kw or {}))
    with e.probe_fixpoint(**kw) as s:
        failed = s.conflicts().reshape(-1).copy()
        stats, fx = s.stats, s.fixpoint_stats()
        rec = dict(failed=failed, probed=int(stats.probed), total=int(stats.total),
                   conflicts=int(stats.conflicts), exhausted=bool(stats.exhausted),
                   stop=_core.PROBE_STOP[int(stats.stop)], passes=int(fx.passes),
                   folds=int(fx.folds), chased=int(fx.chased), launches=int(fx.launches))
    return e, rec


def _root(e):
    return None if e.flush_conflict else e.flushed_assignment()


def _ref_root(nv, clauses):
    """The fixpoint by the pure-Python reference BCP: the set of root-true literal indices, or
    None when the folded units conflict."""
    units = []
    while True:
        base = clauses + [[u] for u in units]
        conflict, root = ref_bcp(base, [])
        if conflict:
            return None
        found = [l for l in range(2 * nv)
                 if l not in root and (l ^ 1) not in root and ref_bcp(base, [l])[0]]
        if not found:
            return root
        units += [(l // 2 + 1) * (-1 if l % 2 == 0 else 1) for l in found]   # ~l in DIMACS


def _as_set(assignment):
    return frozenset(int(i) for i in np.flatnonzero(assignment))


# ------------------------------------------------------------------------------- the root

@pytest.mark.parametrize("seed", range(8))
def test_the_root_is_the_one_todays_rounds_reach(seed):
    """On random formulas with planted models and both clause kinds, the call's root is the root
    of today's rounds, on the queue (a pinned batch makes it engage on a small formula) and in
    chunks."""
    rng = random.Random(seed)
    nv = rng.choice([60, 120, 300])
    model = _model(rng, nv)
    clauses = _planted(rng, nv, int(nv * rng.choice([2.0, 3.0, 4.0])), [2, 2, 3, 3, 4], model)
    want, _ = _rounds_root(nv, clauses)
    for kw in ({"batch": 16}, {}):
        e, rec = _fixpoint(nv, clauses, **kw)
        assert rec["exhausted"] and rec["stop"] == "", rec
        assert np.array_equal(_root(e), want), kw


def test_a_formula_without_long_clauses_folds_on_the_queue():
    """A 2-CNF has no packed words (M = 0): a fold moves only the bitmap, and the root is still
    the rounds' root, on the queue."""
    rng = random.Random(21)
    nv = 300
    model = _model(rng, nv)
    clauses = _planted(rng, nv, 700, [2], model)
    for v in rng.sample(range(1, nv + 1), 30):          # make some literal fail: v -> w, v -> ~w
        w = rng.choice([u for u in range(1, nv + 1) if u != v])
        lit = v if not model[v] else -v                  # false in the model, so it may fail
        clauses += [[-lit, w], [-lit, -w]]
    want, _ = _rounds_root(nv, clauses)
    e, rec = _fixpoint(nv, clauses, batch=16)
    assert e.num_long == 0 and rec["folds"] >= 1 and e.queue_stats()[0] > 0
    assert np.array_equal(_root(e), want)


@pytest.mark.parametrize("seed", range(6))
def test_the_root_is_the_python_references(seed):
    """On small formulas, the root is the pure-Python reference BCP's fixpoint, an oracle that
    shares no code with the engine."""
    rng = random.Random(100 + seed)
    nv = 24
    model = _model(rng, nv)
    clauses = _planted(rng, nv, 70, [2, 3, 3], model)
    want = _ref_root(nv, clauses)
    e, rec = _fixpoint(nv, clauses, batch=4)
    assert _as_set(_root(e)) == want


def test_a_chain_is_followed_without_a_round_per_link():
    """The chase: after each fold the literals it can have made fail are probed first, so a
    chain of 40 failed literals, each failing only after the last is folded, is followed inside
    one pass and verified by a second, where today's loop needs a round per link. The root is
    the rounds' root."""
    rng = random.Random(7)
    nv, clauses, p = _chain(rng, links=40, noise=300)
    want, rounds = _rounds_root(nv, clauses)
    assert rounds > 40, "precondition: the chain takes a round per link"
    e, rec = _fixpoint(nv, clauses, batch=16)
    assert np.array_equal(_root(e), want)
    assert rec["passes"] <= 3, rec
    assert rec["folds"] >= 40 and rec["chased"] > 0, rec
    root = _as_set(_root(e))
    assert all(2 * (v - 1) + 1 in root for v in p), "every p_i is false at the root"


# ------------------------------------------------------------------- what the result says

def test_every_failed_literal_is_entailed_and_none_is_left():
    """Sound and complete: the negation of every failed literal is true at the final root, and
    probing every literal still free from that root finds no conflict. The stats say what was
    done: total = probed, conflicts = failed literals, launches counted."""
    rng = random.Random(3)
    nv, clauses, _ = _chain(rng, links=12, noise=200)
    e, rec = _fixpoint(nv, clauses, batch=8)
    root = _as_set(_root(e))
    assert len(rec["failed"]) > 0
    for lit in rec["failed"]:
        idx = 2 * (abs(int(lit)) - 1) + (1 if lit < 0 else 0)
        assert idx ^ 1 in root, f"~{lit} is not at the root"
    with e.probe_combinations(None, 1) as s:
        assert s.stats.conflicts == 0, "a free literal still fails"
    assert rec["total"] == rec["probed"] and rec["conflicts"] == len(rec["failed"])
    assert rec["launches"] >= 1 and rec["passes"] >= 1


def test_the_failed_literals_are_each_listed_once():
    """A literal fails at most once: its variable is settled by the fold that follows."""
    rng = random.Random(11)
    nv, clauses, _ = _chain(rng, links=25, noise=250)
    for kw in ({"batch": 16}, {}):
        _, rec = _fixpoint(nv, clauses, **kw)
        failed = [int(x) for x in rec["failed"]]
        assert len(set(abs(x) for x in failed)) == len(failed), kw


def test_folded_units_that_conflict_end_unsat():
    """x1 fails and so does ~x1: folding both makes the root conflict, which ends the call with
    stop "unsat" and leaves the engine's flush conflicting, as gpap_assume_units would."""
    clauses = [[-1, 2], [-1, -2], [1, 3], [1, -3], [4, 5, 6], [-4, 5, -6]]
    for kw in ({"batch": 2}, {}):
        e, rec = _fixpoint(6, clauses, **kw)
        assert rec["stop"] == "unsat" and not rec["exhausted"], (kw, rec)
        assert e.flush_conflict, kw


def test_a_formula_whose_units_conflict_is_reported_without_probing():
    e, rec = _fixpoint(3, [[1], [-1, 2], [-2], [1, 2, 3]])
    assert rec["stop"] == "unsat" and rec["probed"] == 0


def test_a_formula_with_nothing_free_is_its_own_fixpoint():
    e, rec = _fixpoint(3, [[1], [-1, 2], [-2, 3]])
    assert rec["exhausted"] and rec["probed"] == 0 and len(rec["failed"]) == 0


# ------------------------------------------------------------------------------ budgets

def test_a_work_budget_stops_it_with_sound_units():
    """`max_tuples` bounds the probes over every pass: the call stops there, says so, does not
    claim the fixpoint, and every unit it found is entailed: it is at the root of the whole
    fixpoint, which today's rounds reach."""
    rng = random.Random(5)
    nv, clauses, _ = _chain(rng, links=30, noise=200)
    e, rec = _fixpoint(nv, clauses, batch=8, max_tuples=40)
    assert rec["stop"] == "max_tuples" and not rec["exhausted"], rec
    assert rec["probed"] <= 40 and len(rec["failed"]) > 0
    full = _as_set(_rounds_root(nv, clauses)[0])
    for lit in rec["failed"]:
        idx = 2 * (abs(int(lit)) - 1) + (1 if lit < 0 else 0)
        assert idx ^ 1 in full, f"~{lit} is not entailed"


def test_a_deadline_stops_it_between_launches():
    rng = random.Random(6)
    nv, clauses, _ = _chain(rng, links=30, noise=200)
    _, rec = _fixpoint(nv, clauses, batch=8, seconds=1e-9)
    assert rec["stop"] == "deadline" and not rec["exhausted"], rec


# ---------------------------------------------------------- the ways it runs, the same root

@pytest.mark.parametrize("env", [{"GPAP_QUEUE": "0"}, {"GPAP_CLEAN": "0"}])
def test_chunks_reach_the_same_root(monkeypatch, env):
    """Where the queue is off (GPAP_QUEUE=0, or GPAP_CLEAN=0, whose queued rows could not restore
    themselves) the same schedule runs in chunks, folding with gpap_assume_units: same root."""
    rng = random.Random(9)
    nv, clauses, _ = _chain(rng, links=20, noise=300)
    want, _ = _rounds_root(nv, clauses)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    e, rec = _fixpoint(nv, clauses, batch=16)
    assert e.queue_stats()[0] == 0, "the call ran on the queue"
    assert np.array_equal(_root(e), want) and rec["exhausted"]


@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_a_pinned_kernel_reaches_the_same_root(mode):
    rng = random.Random(10)
    nv, clauses, _ = _chain(rng, links=20, noise=300)
    want, _ = _rounds_root(nv, clauses)
    e, rec = _fixpoint(nv, clauses, engine_kw={"mode": mode}, batch=16)
    assert e.queue_stats()[0] > 0, "the call did not run on the queue"
    assert np.array_equal(_root(e), want)


@pytest.mark.parametrize("seed", range(3))
def test_the_failed_list_is_the_same_on_any_rows(monkeypatch, seed):
    """The schedule's blocks are fixed counts, never the rows, the batch or a time, and folds
    happen only between blocks: the failed literals and their order are the same on the queue
    with 4 rows or 64, on the queue sized by memory, and in chunks of 8 or of what fits."""
    rng = random.Random(12 + seed)
    nv, clauses, _ = _chain(rng, links=30, noise=400)
    runs = [_fixpoint(nv, clauses, **kw)[1] for kw in ({"batch": 4}, {"batch": 64}, {})]
    monkeypatch.setenv("GPAP_QUEUE", "0")
    runs += [_fixpoint(nv, clauses, **kw)[1] for kw in ({"batch": 8}, {})]
    a = runs[0]
    for b in runs[1:]:
        assert np.array_equal(a["failed"], b["failed"])
        assert (a["probed"], a["folds"], a["passes"]) == (b["probed"], b["folds"], b["passes"])


# -------------------------------------------------------------------- the engine afterwards

def _deep_fold(rng):
    """A formula one fold settles almost entirely: ~x1 forces x2 .. x120 through binary clauses,
    and every long clause holds the negation of one of them, so the fold's trail reaches every
    packed word (the rebase's streaming branch)."""
    n = 120
    clauses = [[-1, 121], [-1, -121]]                  # x1 fails at the root
    clauses += [[1, 2]] + [[-i, i + 1] for i in range(2, n)]
    model = {v: True for v in range(1, 200)}
    model[1] = False
    for _ in range(400):
        a, b = rng.sample(range(2, n + 1), 2)
        c = rng.randrange(n + 2, 200)
        clauses.append([-a, b, c if rng.random() < 0.5 else -c])
    clauses += _planted(rng, 199, 200, [3], model)
    return 199, clauses


@pytest.mark.parametrize("which", ["chain", "deep"])
def test_every_queued_row_is_at_the_new_baseline(which):
    """After folds on the queue, every one of the call's rows holds the new baseline's packed
    words: the rebase rewrote exactly what each fold changed. Compared against an engine that
    reached the same root by gpap_assume_units and a reset (a broadcast), word for word, with a
    shallow chain of folds and with one fold deep enough to take the streaming branch."""
    rng = random.Random(13)
    if which == "chain":
        nv, clauses, _ = _chain(rng, links=20, noise=300)
    else:
        nv, clauses = _deep_fold(rng)
    e, rec = _fixpoint(nv, clauses, batch=16)
    assert rec["folds"] >= 1 and e.queue_stats()[0] > 0
    root = e.flushed_assignment()
    ref = _engine(nv, clauses)
    idx = np.flatnonzero(root)
    ref.assume_units(np.where(idx % 2 == 0, idx // 2 + 1, -(idx // 2 + 1)).astype(np.int32))
    assert np.array_equal(ref.flushed_assignment(), root)
    ref.reset(1)
    want = ref.packed_rows([0])[0]
    got = e.packed_rows(list(range(e.K)))
    assert all(np.array_equal(row, want) for row in got), "a row is not at the baseline"


def test_the_engine_answers_afterwards_as_one_with_the_units_assumed():
    """After the call, sweeps and checks on the engine answer as on an engine that assumed the
    same units, and a recache and a readout are allowed."""
    rng = random.Random(14)
    nv, clauses, _ = _chain(rng, links=15, noise=300)
    e, rec = _fixpoint(nv, clauses, batch=16)
    ref = _engine(nv, clauses)
    ref.assume_units((-rec["failed"]).astype(np.int32))
    assert np.array_equal(ref.flushed_assignment(), e.flushed_assignment())
    with e.probe_combinations(None, 2, max_tuples=50_000) as a, \
            ref.probe_combinations(None, 2, max_tuples=50_000) as b:
        assert np.array_equal(a.conflicts(), b.conflicts())
    sets = [[v if rng.random() < 0.5 else -v for v in rng.sample(range(1, nv + 1), 3)]
            for _ in range(300)]
    lits = np.array([x for s in sets for x in s], np.int32)
    off = np.cumsum([0] + [3] * len(sets)).astype(np.int64)
    assert np.array_equal(e.check_sets(lits, off)[0], ref.check_sets(lits, off)[0])
    e.reset(4)
    e.recache_flush()


# ---------------------------------------------------------------------------- the faces

def test_the_python_face_folds_the_units_into_the_probe():
    """LiteralProbe.fixpoint returns the failed literals and their units, and the probe's free
    literals afterwards are the root's, so a later sweep runs on the narrowed formula."""
    rng = random.Random(15)
    nv, clauses, p = _chain(rng, links=10, noise=200)
    probe = LiteralProbe(nv, clauses)
    before = probe.free_literals().size
    r = probe.fixpoint()
    assert r.exhausted and len(r) > 0 and r.passes >= 1
    assert np.array_equal(r.units, -r.failed)
    assert probe.free_literals().size < before
    assert all(-v in probe.assigned_literals() for v in p)
    cut = LiteralProbe(nv, clauses).fixpoint(budget=ProbeBudget(max_tuples=5))
    assert not cut.exhausted and cut.stopped == "max_tuples"
