"""gpap_probe_fixpoint (cpp/src/fixpoint.cpp): the width-1 failed-literal fixpoint in the core.

The root it reaches is unique, so every comparison here is against a reference that reaches it
another way: today's rounds on the engine (probe every free literal, fold the failed ones with
gpap_assume_units, repeat) and, on small formulas, the pure-Python reference BCP. Which literals
fail depends on the schedule, so the failed list is checked for what it must be (entailed, and
nothing left to fail), never against a list.
"""
import os
import random

import numpy as np
import pytest

from gpap.engine import _core
from gpap.engine.probe import LiteralProbe, ProbeBudget
from tests.reference.bcp import ref_bcp
from tests.support import deep_fold, failed_chain, planted_clauses, planted_model, use_backend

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


@pytest.fixture(autouse=True)
def _queue_switches_unset(monkeypatch):
    """The queue's stop and its slice as the library sets them, unless a test sets them."""
    monkeypatch.delenv("GPAP_QUEUE_CLOCK", raising=False)
    monkeypatch.delenv("GPAP_QUEUE_SLICE", raising=False)


def _engine(nv, clauses, **kw):
    return _core.Engine(_core.Formula.from_clauses(nv, clauses), **kw)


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
                   folds=int(fx.folds), chased=int(fx.chased), launches=int(fx.launches),
                   marked=int(fx.marked), props=int(e.counters().props))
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
    model = planted_model(rng, nv)
    clauses = planted_clauses(rng, nv, int(nv * rng.choice([2.0, 3.0, 4.0])), [2, 2, 3, 3, 4],
                              model)
    want, _ = _rounds_root(nv, clauses)
    for kw in ({"batch": 16}, {}):
        e, rec = _fixpoint(nv, clauses, **kw)
        assert rec["exhausted"] and rec["stop"] == "", rec
        assert np.array_equal(_root(e), want), kw


def test_a_formula_without_long_clauses_folds_on_the_queue():
    """A 2-CNF has no packed words (M = 0): a fold moves only the bitmap, so every queued row's
    assignment ends as the root, and the root is still the rounds' root, on the queue."""
    rng = random.Random(21)
    nv = 300
    model = planted_model(rng, nv)
    clauses = planted_clauses(rng, nv, 700, [2], model)
    for v in rng.sample(range(1, nv + 1), 30):          # make some literal fail: v -> w, v -> ~w
        w = rng.choice([u for u in range(1, nv + 1) if u != v])
        lit = v if not model[v] else -v                  # false in the model, so it may fail
        clauses += [[-lit, w], [-lit, -w]]
    want, _ = _rounds_root(nv, clauses)
    e, rec = _fixpoint(nv, clauses, batch=16)
    assert e.num_long == 0 and rec["folds"] >= 1 and e.queue_stats()[0] > 0
    assert np.array_equal(_root(e), want)
    rows = e.rows_assignment(np.arange(e.K, dtype=np.int32))
    assert all(np.array_equal(row, want) for row in rows), "a row's bitmap is not at the baseline"


@pytest.mark.parametrize("seed", range(6))
def test_the_root_is_the_python_references(seed):
    """On small formulas, the root is the pure-Python reference BCP's fixpoint, an oracle that
    shares no code with the engine."""
    rng = random.Random(100 + seed)
    nv = 24
    model = planted_model(rng, nv)
    clauses = planted_clauses(rng, nv, 70, [2, 3, 3], model)
    want = _ref_root(nv, clauses)
    e, rec = _fixpoint(nv, clauses, batch=4)
    assert _as_set(_root(e)) == want


def test_a_chain_is_followed_without_a_round_per_link():
    """The chase: after each fold the literals it can have made fail are probed first, so a
    chain of 40 failed literals, each failing only after the last is folded, is followed inside
    one pass and verified by a second, where today's loop needs a round per link. The root is
    the rounds' root."""
    rng = random.Random(7)
    nv, clauses, p = failed_chain(rng, links=40, noise=300)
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
    nv, clauses, _ = failed_chain(rng, links=12, noise=200)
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
    nv, clauses, _ = failed_chain(rng, links=25, noise=250)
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
    nv, clauses, _ = failed_chain(rng, links=30, noise=200)
    e, rec = _fixpoint(nv, clauses, batch=8, max_tuples=40)
    assert rec["stop"] == "max_tuples" and not rec["exhausted"], rec
    assert rec["probed"] <= 40 and len(rec["failed"]) > 0
    full = _as_set(_rounds_root(nv, clauses)[0])
    for lit in rec["failed"]:
        idx = 2 * (abs(int(lit)) - 1) + (1 if lit < 0 else 0)
        assert idx ^ 1 in full, f"~{lit} is not entailed"


def test_a_deadline_stops_it_between_blocks():
    """A deadline already past stops the call before its first block, and it claims no
    fixpoint."""
    rng = random.Random(6)
    nv, clauses, _ = failed_chain(rng, links=30, noise=200)
    _, rec = _fixpoint(nv, clauses, batch=8, seconds=1e-9)
    assert rec["stop"] == "deadline" and not rec["exhausted"], rec


def test_a_budget_splits_no_block(monkeypatch):
    """A deadline the call never nears sizes no launch: with no watchdog, a call under a budget
    it never reaches runs a block a launch, the same launches as a call with no budget, where
    launches sized by the clock would only add launches."""
    monkeypatch.setenv("GPAP_QUEUE_WATCHDOG", "0")
    rng = random.Random(14)
    nv, clauses, _ = failed_chain(rng, links=30, noise=400)
    a = _fixpoint(nv, clauses, batch=4)[1]
    b = _fixpoint(nv, clauses, batch=4, seconds=3600.0)[1]
    assert np.array_equal(a["failed"], b["failed"])
    assert a["exhausted"] and b["exhausted"] and b["launches"] == a["launches"], (a, b)


def _block_bound():
    """y implies x, and x fails: probed in one block, both fail; with a block boundary between
    them, x's fold settles y before its probe. 600,000 literals, so the pass takes several
    blocks."""
    x, y, z, nv = 200_000, 290_000, 295_000, 300_000
    return nv, [[-x, z], [-x, -z], [-y, x]]


def test_a_deadline_that_does_not_cut_the_call_moves_no_fold():
    """The clock may split a block into launches, never move a fold: every call under a
    deadline that reaches the fixpoint reports the failed list of a call without one. Deadlines
    of 0.95 to 1.2 times the call's own time, where the next block would not fit before the
    deadline, and three that leave room to finish. A rule that holds a block back there moves a
    fold (y then never fails), and one of these calls then reaches the fixpoint with the
    shorter list. Timed from the call alone, after the engine is built."""
    import time
    nv, clauses = _block_bound()

    def timed(**kw):
        e = _engine(nv, clauses)
        t0 = time.perf_counter()
        with e.probe_fixpoint(**kw) as s:
            failed, exhausted = s.conflicts().reshape(-1).tolist(), bool(s.stats.exhausted)
        return failed, exhausted, time.perf_counter() - t0

    timed()                                            # warm the kernels
    ref, done, _ = timed()
    assert done and ref == [200_000, 290_000], ref
    wall = min(timed()[2] for _ in range(3))
    reached = 0                                        # the last three leave room to finish
    for f in np.concatenate([np.repeat(np.linspace(0.95, 1.2, 10), 3), [1.5, 2.0, 3.0]]):
        failed, done, _ = timed(seconds=float(f * wall))
        if done:
            reached += 1
            assert failed == ref, (f, failed)
    assert reached > 0, "no call under a deadline reached the fixpoint"


def test_a_call_whose_last_block_ran_is_complete_whatever_its_budget():
    """A probe budget the call needs exactly is not a cut: the schedule is asked first, so a
    call whose last block ran reports the fixpoint, not the budget. One probe fewer is a cut."""
    nv, clauses = _block_bound()
    _, ref = _fixpoint(nv, clauses)
    _, rec = _fixpoint(nv, clauses, max_tuples=ref["probed"])
    assert rec["exhausted"] and rec["stop"] not in ("max_tuples", "deadline"), rec
    assert rec["failed"].tolist() == ref["failed"].tolist() and rec["passes"] == ref["passes"]
    _, cut = _fixpoint(nv, clauses, max_tuples=ref["probed"] - 1)
    assert not cut["exhausted"] and cut["stop"] == "max_tuples", cut


@pytest.mark.parametrize("chunks", [False, True])
def test_a_probe_budget_that_cuts_a_block_cuts_the_call(monkeypatch, chunks):
    """A probe budget ends a block early, and that is a cut: x1 fails, and so would ~x2 and ~x3
    in the same block, but a budget of one probe folds x1 alone, which settles every variable.
    The call then reports the budget and no fixpoint, never the fixpoint with a list that a
    shorter block made. On the queue and in chunks."""
    if chunks:
        monkeypatch.setenv("GPAP_QUEUE", "0")
    clauses = [[-1, 2], [-1, -2], [1, 3], [1, 2]]
    _, ref = _fixpoint(3, clauses)
    assert ref["exhausted"] and ref["failed"].tolist() == [1, -2, -3], ref
    for budget in (1, 2):
        e, rec = _fixpoint(3, clauses, max_tuples=budget, batch=1)
        assert (e.queue_stats()[0] > 0) != chunks, "the call ran on the wrong path"
        assert rec["stop"] == "max_tuples" and not rec["exhausted"], (budget, rec)
        assert rec["failed"].tolist() == [1] and rec["probed"] == budget, (budget, rec)
        assert rec["folds"] == 1, "the fold of a call that ends with it counts"
        want, _ = _rounds_root(3, clauses)
        assert np.array_equal(_root(e), want)


# ---------------------------------------------------------- the ways it runs, the same root

@pytest.mark.parametrize("env", [{"GPAP_QUEUE": "0"}, {"GPAP_CLEAN": "0"}])
def test_chunks_reach_the_same_root(monkeypatch, env):
    """Where the queue is off (GPAP_QUEUE=0, or GPAP_CLEAN=0, whose queued rows could not restore
    themselves) the same schedule runs in chunks, folding with gpap_assume_units: same root."""
    rng = random.Random(9)
    nv, clauses, _ = failed_chain(rng, links=20, noise=300)
    want, _ = _rounds_root(nv, clauses)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    e, rec = _fixpoint(nv, clauses, batch=16)
    assert e.queue_stats()[0] == 0, "the call ran on the queue"
    assert np.array_equal(_root(e), want) and rec["exhausted"]


@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_a_pinned_kernel_reaches_the_same_root(mode):
    rng = random.Random(10)
    nv, clauses, _ = failed_chain(rng, links=20, noise=300)
    want, _ = _rounds_root(nv, clauses)
    e, rec = _fixpoint(nv, clauses, engine_kw={"mode": mode}, batch=16)
    assert e.queue_stats()[0] > 0, "the call did not run on the queue"
    assert np.array_equal(_root(e), want)


@pytest.mark.parametrize("seed", range(3))
def test_the_failed_list_is_the_same_on_any_rows(monkeypatch, seed):
    """The schedule's blocks are fixed counts, never the rows, the batch or a time, and folds
    happen only between blocks: the failed literals and their order are the same on the queue
    with 4 rows or 64, on the queue sized by memory, with a block a launch or the clock's
    launches (a watchdog's rule for launches that cannot stop, which splits a block across
    launches), and in chunks of 8 or of what fits."""
    rng = random.Random(12 + seed)
    nv, clauses, _ = failed_chain(rng, links=30, noise=400)
    monkeypatch.setenv("GPAP_QUEUE_CLOCK", "0")
    runs = []
    for watchdog in ("0", "1"):
        monkeypatch.setenv("GPAP_QUEUE_WATCHDOG", watchdog)
        runs += [_fixpoint(nv, clauses, **kw)[1] for kw in ({"batch": 4}, {"batch": 64}, {})]
    assert runs[3]["launches"] > runs[0]["launches"]  # the clock's first launch is the chunk
    monkeypatch.setenv("GPAP_QUEUE", "0")
    runs += [_fixpoint(nv, clauses, **kw)[1] for kw in ({"batch": 8}, {})]
    a = runs[0]
    for b in runs[1:]:
        assert np.array_equal(a["failed"], b["failed"])
        assert (a["probed"], a["folds"], a["passes"]) == (b["probed"], b["folds"], b["passes"])


@pytest.mark.gpu
@pytest.mark.opencl
@pytest.mark.parametrize("which", ["chain", "deep"])
@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_opencl_folds_on_the_queue_and_fails_what_cuda_fails(mode, which):
    """Both plugs have the rebase and the probe kernel: the fixpoint folds on the queue's rows
    and its probes mark. Its blocks are fixed counts and a mark changes no verdict, so the failed
    literals in order, the schedule's counts and the root are the same on both, on a chain of
    folds and on a fold that takes the rebase's streaming branch, with either kernel pinned;
    which probes a mark answers is a race, so only that both mark is checked."""
    rng = random.Random(16)
    nv, clauses = failed_chain(rng, links=20, noise=300)[:2] if which == "chain" else deep_fold(rng)
    runs = {}
    for backend in ("cuda", "opencl"):
        with use_backend(backend):
            e, rec = _fixpoint(nv, clauses, engine_kw={"mode": mode}, batch=16)
            runs[backend] = rec, _root(e), e.queue_stats()[0]
    (a, root_a, queued_a), (b, root_b, queued_b) = runs["cuda"], runs["opencl"]
    assert queued_a > 0 and queued_b > 0 and b["folds"] >= 1, (queued_a, queued_b, b)
    assert a["marked"] > 0 and b["marked"] > 0, (a["marked"], b["marked"])
    assert np.array_equal(a["failed"], b["failed"])
    counts = ("probed", "folds", "passes", "chased")
    assert [a[k] for k in counts] == [b[k] for k in counts], (a, b)
    assert np.array_equal(root_a, root_b)


@pytest.mark.gpu
@pytest.mark.opencl
@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_one_row_marks_and_keeps_states_as_cuda_does(monkeypatch, mode):
    """On one row, with full blocks, every job runs in order, so the literals a probe stamps, how
    a state's budget grows and which probes restore the row are a function of the formula: the
    probes a mark answers are CUDA's on OpenCL with either kernel, and with the scalar kernel,
    whose propagation order is fixed too, so are the literals set. Fails if OpenCL's budget
    rule, its restores or the trail range it stamps differ from bcp.py's."""
    monkeypatch.setenv("GPAP_QUEUE_WATCHDOG", "0")
    rng = random.Random(16)
    nv, clauses = failed_chain(rng, links=20, noise=300)[:2]
    runs = {}
    for backend in ("cuda", "opencl"):
        with use_backend(backend):
            e, rec = _fixpoint(nv, clauses, engine_kw={"mode": mode}, batch=1)
            assert e.queue_stats()[0] > 0, (backend, "the call did not run on the queue")
            runs[backend] = rec
    a, b = runs["cuda"], runs["opencl"]
    assert a["marked"] > 0 and a["marked"] == b["marked"], (a["marked"], b["marked"])
    assert np.array_equal(a["failed"], b["failed"])
    if mode == "scalar":
        assert a["props"] == b["props"], (a["props"], b["props"])


# ------------------------------------------------- marks and kept states: time, no verdict

def _implication_chain(links):
    """a_1 -> a_2 -> ... -> a_links by binary clauses: nothing fails, and the probe of a_1
    leaves every later a_i true in a state that did not conflict."""
    return links, [[-i, i + 1] for i in range(1, links)]


def _clash_gadgets(n):
    """n gadgets of five variables x, y, a, b, c: ~x forces a, y forces b, and a with b is a
    conflict, through (~a | ~b | c) and (~a | ~b | ~c). No literal fails alone. One row probes
    x, ~x, y in that order, so y is set on a state that holds ~x, and conflicts with it."""
    clauses = []
    for g in range(n):
        x, y, a, b, c = (5 * g + i for i in range(1, 6))
        clauses += [[x, a], [-y, b], [-a, -b, c], [-a, -b, -c]]
    return 5 * n, clauses


def _hub(roots, cone):
    """`roots` literals that each force h, and h forces `cone` more: every root's probe
    propagates the same cone. Variable 1, x, comes first and forces every root's negation, so
    its probe marks them and a row is handed the roots one after another with nothing between
    them that a kept state must drop (a root's negation is one). Nothing fails."""
    h = roots + 2
    clauses = [[-1, -r] for r in range(2, roots + 2)]
    clauses += [[-r, h] for r in range(2, roots + 2)]
    clauses += [[-h, h + j] for j in range(1, cone + 1)]
    return roots + 2 + cone, clauses


@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_a_mark_answers_a_literal_another_probe_implied(monkeypatch, mode):
    """A probe that does not conflict marks every literal it made true, and a marked literal is
    answered without a propagation: on one row, in index order, the probe of a_1 answers a_2 to
    a_40, with either kernel. With GPAP_MARKS=0 every literal is probed; the result is the
    same."""
    nv, clauses = _implication_chain(40)
    e, rec = _fixpoint(nv, clauses, engine_kw={"mode": mode}, batch=1)
    assert e.queue_stats()[0] > 0, "the call did not run on the queue"
    assert rec["marked"] >= 39 and len(rec["failed"]) == 0 and rec["exhausted"], rec
    monkeypatch.setenv("GPAP_MARKS", "0")
    e0, rec0 = _fixpoint(nv, clauses, engine_kw={"mode": mode}, batch=1)
    assert rec0["marked"] == 0, rec0
    assert np.array_equal(_root(e), _root(e0)) and rec["probed"] == rec0["probed"]


@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_a_probe_that_conflicts_marks_nothing(monkeypatch, mode):
    """x forces y, and y fails on its own, so x fails too, and its trail holds y. A probe that
    conflicts marks nothing: marked from x's trail, y would be answered "does not fail" in the
    block that probes it, and found only after another fold. The schedule's counts are those of
    a run without marks, with either kernel."""
    clauses = []
    for g in range(30):
        x, y, z = (3 * g + i for i in range(1, 4))
        clauses += [[-x, y], [-y, z], [-y, -z]]
    e, rec = _fixpoint(90, clauses, engine_kw={"mode": mode}, batch=1)
    assert e.queue_stats()[0] > 0, "the call did not run on the queue"
    monkeypatch.setenv("GPAP_MARKS", "0")
    e0, rec0 = _fixpoint(90, clauses, engine_kw={"mode": mode}, batch=1)
    assert rec0["conflicts"] == 60, "precondition: every x and every y fails"
    assert np.array_equal(rec["failed"], rec0["failed"])
    assert (rec["probed"], rec["folds"], rec["passes"]) == \
        (rec0["probed"], rec0["folds"], rec0["passes"])
    assert np.array_equal(_root(e), _root(e0))


@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_a_conflict_on_a_kept_state_is_not_the_literals_own(mode):
    """A row that keeps its state sets the next literal on top of it, and a conflict there says
    nothing about the literal alone: it is probed again from the baseline. Here y conflicts
    with the state that holds ~x and does not fail alone, so the fixpoint has no failed literal,
    with either kernel. Fails if a conflict on a kept state is reported as the literal's."""
    nv, clauses = _clash_gadgets(40)
    want, rounds = _rounds_root(nv, clauses)
    assert rounds == 1, "precondition: no literal fails"
    e, rec = _fixpoint(nv, clauses, engine_kw={"mode": mode}, batch=1)
    assert e.queue_stats()[0] > 0, "the call did not run on the queue"
    assert len(rec["failed"]) == 0 and rec["exhausted"], rec
    assert np.array_equal(_root(e), want)


@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_a_literal_whose_negation_the_state_holds_is_probed_from_the_baseline(mode):
    """A kept state that holds ~l never takes l on top: both would sit in one state, and a probe
    set on it could then imply both polarities of a variable without a conflict, each push
    finding its literal already true. Twenty variables without clauses grow the one row's
    budget, so the state that holds p is still kept when ~p comes; z implies both p and ~p, so z
    fails, and on a state holding p and ~p its probe would pass. Fails if the scalar kernel sets
    a literal on a state that holds its negation. The WAVE kernel's push looks at a literal's
    negation before asking whether it is already true, so there such a state conflicts on z's
    push and z is probed again from the baseline: that half shows only the same answer."""
    clauses = [[-22, 21], [-22, -21]]
    e, rec = _fixpoint(22, clauses, engine_kw={"mode": mode}, batch=1)
    assert e.queue_stats()[0] > 0, "the call did not run on the queue"
    assert rec["failed"].tolist() == [22], rec
    want, _ = _rounds_root(22, clauses)
    assert np.array_equal(_root(e), want)


@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_kept_states_propagate_what_probes_share_once(monkeypatch, mode):
    """40,000 literals each force the same 50: probed one by one from the baseline, each
    propagates them again; a row that keeps its state propagates them once per state. The
    first pass launch tests it, a quarter of the rows as the control, and those after it keep
    states: with either kernel the literals set fall by more than half, and the result is the
    same as with GPAP_PACK=0. Its 32 rows are one work group of the OpenCL plug's scalar
    kernels, which PoCL on a CPU runs one row after another, so there the control takes every
    job of the test launch and one row takes every job after it: the test cannot compare and
    must keep states all the same, and the formula's marks let that one row share the cone."""
    if os.environ.get("OCLGRIND_LOG"):
        pytest.skip("80,000 probes of a 50-literal cone are past what Oclgrind simulates in a "
                    "test's time; the kept states it checks run on every other device")
    nv, clauses = _hub(40_000, 50)
    e, rec = _fixpoint(nv, clauses, engine_kw={"mode": mode}, batch=32)
    assert e.queue_stats()[0] > 0, "the call did not run on the queue"
    monkeypatch.setenv("GPAP_PACK", "0")
    e0, rec0 = _fixpoint(nv, clauses, engine_kw={"mode": mode}, batch=32)
    assert rec0["props"] > 40_000 * 50, "precondition: without kept states every root pays the cone"
    assert 2 * rec["props"] < rec0["props"], (rec["props"], rec0["props"])
    assert len(rec["failed"]) == 0 and len(rec0["failed"]) == 0
    assert np.array_equal(_root(e), _root(e0))


@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("env", [{"GPAP_MARKS": "0"}, {"GPAP_PACK": "0"}])
@pytest.mark.parametrize("seed", range(4))
def test_marks_and_kept_states_change_no_result(monkeypatch, env, seed, mode):
    """Marks and kept states change how long a block takes, never a verdict: with either
    switched off, the failed literals, their order and the schedule's counts are the same, on a
    chain with noise and on a random formula, with rows few enough that states are kept, with
    either kernel."""
    rng = random.Random(40 + seed)
    nv = 200
    model = planted_model(rng, nv)
    formulas = [failed_chain(rng, links=30, noise=400)[:2],
                (nv, planted_clauses(rng, nv, 500, [2, 3], model))]
    kw = {"mode": mode}
    runs = [_fixpoint(n, c, engine_kw=kw, batch=2) for n, c in formulas]
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    for (n, c), (e, a) in zip(formulas, runs):
        e0, b = _fixpoint(n, c, engine_kw=kw, batch=2)
        assert np.array_equal(a["failed"], b["failed"])
        assert (a["probed"], a["folds"], a["passes"]) == (b["probed"], b["folds"], b["passes"])
        assert np.array_equal(_root(e), _root(e0))


# -------------------------------------------------------------------- the engine afterwards

@pytest.mark.parametrize("shift", [0, 32])
@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("which", ["chain", "deep"])
def test_every_queued_row_is_at_the_new_baseline(monkeypatch, which, mode, shift):
    """After folds on the queue, every one of the call's rows holds the new baseline's packed
    words and bitmap: the rebase rewrote exactly what each fold changed, and the probe kernel
    left every row it ran at the baseline. Compared against an engine that reached the same root
    by gpap_assume_units and a reset (a broadcast), word for word, with a shallow chain of folds
    and with one fold deep enough to take the streaming branch, with either kernel, on the
    formula's own split and on the int64 word (shift 32), whose probe and rebase kernels are
    built apart and whose root must be the int32 word's."""
    monkeypatch.delenv("GPAP_SHIFT", raising=False)
    rng = random.Random(13)
    if which == "chain":
        nv, clauses, _ = failed_chain(rng, links=20, noise=300)
    else:
        nv, clauses = deep_fold(rng)
    e, rec = _fixpoint(nv, clauses, engine_kw={"mode": mode, "force_shift": shift}, batch=16)
    assert rec["folds"] >= 1 and e.queue_stats()[0] > 0
    root = e.flushed_assignment()
    if shift:
        assert e.shift == shift
        own, _ = _fixpoint(nv, clauses, engine_kw={"mode": mode}, batch=16)
        assert own.shift != shift and np.array_equal(own.flushed_assignment(), root), \
            "the int64 word reached another root"
    ref = _engine(nv, clauses, force_shift=shift)
    idx = np.flatnonzero(root)
    ref.assume_units(np.where(idx % 2 == 0, idx // 2 + 1, -(idx // 2 + 1)).astype(np.int32))
    assert np.array_equal(ref.flushed_assignment(), root)
    ref.reset(1)
    want = ref.packed_rows([0])[0]
    got = e.packed_rows(list(range(e.K)))
    assert all(np.array_equal(row, want) for row in got), "a row is not at the baseline"
    bits = e.rows_assignment(np.arange(e.K, dtype=np.int32))
    assert all(np.array_equal(row, root) for row in bits), "a row's bitmap is not at the baseline"


def test_the_engine_answers_afterwards_as_one_with_the_units_assumed():
    """After the call, sweeps and checks on the engine answer as on an engine that assumed the
    same units, and a recache and a readout are allowed."""
    rng = random.Random(14)
    nv, clauses, _ = failed_chain(rng, links=15, noise=300)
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
    nv, clauses, p = failed_chain(rng, links=10, noise=200)
    probe = LiteralProbe(nv, clauses)
    before = probe.free_literals().size
    r = probe.fixpoint()
    assert r.exhausted and len(r) > 0 and r.passes >= 1
    assert np.array_equal(r.units, -r.failed)
    assert probe.free_literals().size < before
    assert all(-v in probe.assigned_literals() for v in p)
    cut = LiteralProbe(nv, clauses).fixpoint(budget=ProbeBudget(max_tuples=5))
    assert not cut.exhausted and cut.stopped == "max_tuples"


# ---------------------------------------------------------------- launches that stop themselves

def _failing_chain(n):
    """x1 -> x2 -> ... -> xn, and xn implies both a and -a (a = n + 1): every x_i fails, each
    after it propagates the rest of the chain, so its probe takes long however wide the device.
    2n + 2 literals, under a pass's first block (kPassFirst = 32768) for n up to 16382, so the
    whole first pass is one block, and on the queue one launch."""
    a = n + 1
    return a, [[-i, i + 1] for i in range(1, n)] + [[-n, a], [-n, -a]]


def test_a_deadline_inside_a_launch_folds_a_sound_prefix(monkeypatch):
    """Where launches stop themselves, a deadline that falls inside a block stops its launch
    there: the call reports the failed literals of the probes that finished, a prefix of the
    block, which is a prefix of what the call without a deadline reports, and folds them, so
    the root holds the negation of every literal it reports, and the call ends within a probe
    or two of its deadline instead of at the block's end. Deadlines at 0.4 and 0.6 of the
    call's own time on 64 pinned rows, where the one block is most of that time: at least one
    of them falls inside it."""
    import time
    monkeypatch.setenv("GPAP_QUEUE_CLOCK", "1")
    monkeypatch.setenv("GPAP_QUEUE_WATCHDOG", "0")
    n = 12000
    _, clauses = _failing_chain(n)
    nv = n + 1

    def timed(**kw):
        e = _engine(nv, clauses)
        t0 = time.perf_counter()
        with e.probe_fixpoint(batch=64, **kw) as s:
            failed = s.conflicts().reshape(-1).tolist()
            got = (failed, int(s.stats.probed), _core.PROBE_STOP[int(s.stats.stop)])
        return got, time.perf_counter() - t0, e

    try:
        timed()                                        # warm the kernels
    except _core.GpapError as err:
        if "GPAP_QUEUE_CLOCK" in str(err) and not _stops_by_name(_engine(nv, clauses)):
            pytest.skip("this device has no clock a queued launch can stop at")
        raise
    (ref, ref_probed, ref_stop), wall, _ = timed()
    assert ref_stop == "" and sorted(ref) == list(range(1, n + 1)), (ref_stop, len(ref))
    inside = 0
    for f in (0.4, 0.6):
        (failed, probed, stop), took, e = timed(seconds=f * wall)
        if stop != "deadline":
            continue
        assert failed == ref[:len(failed)], f
        root = e.flushed_assignment()
        assert all(root[2 * (lit - 1) + 1] for lit in failed), f   # ~x_i at the root
        assert took < f * wall + 0.25 * wall + 0.05, (f, took, wall)
        inside += probed < 2 * nv                      # stopped inside the first block
    assert inside > 0, "no deadline stopped a launch inside the block"


def _stops_by_name(e) -> bool:
    """Whether this device must have a clock its launches stop at (test_queue._must_stop)."""
    name = e.device_name
    return e.backend == "cuda" or ("CUDA" in name and "PoCL" not in name)


@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("shift", [0, 32])
def test_a_slice_of_zero_moves_no_fold(monkeypatch, shift, mode):
    """A watchdog's slice stops a block's launch and the next launch resumes it, inside the
    block, so no fold moves: with a slice of 0, one probe a launch, the failed literals in order,
    the folds and the passes are those of the call that runs a block a launch. With either probe
    kernel pinned (the queue runs WAVE unless one is) and on both words, so each of the four
    probe builds that stop runs: only a launch with a deadline or a slice reaches them."""
    monkeypatch.delenv("GPAP_SHIFT", raising=False)
    rng = random.Random(14)
    nv, clauses, _ = failed_chain(rng, links=30, noise=400)
    kw = {"force_shift": shift, "mode": mode}
    monkeypatch.setenv("GPAP_QUEUE_WATCHDOG", "0")
    e0, a = _fixpoint(nv, clauses, engine_kw=kw, batch=4)
    monkeypatch.setenv("GPAP_QUEUE_CLOCK", "1")
    monkeypatch.setenv("GPAP_QUEUE_WATCHDOG", "1")
    monkeypatch.setenv("GPAP_QUEUE_SLICE", "0")
    try:
        e1, b = _fixpoint(nv, clauses, engine_kw=kw, batch=4)
    except _core.GpapError as err:
        if "GPAP_QUEUE_CLOCK" in str(err) and not _stops_by_name(e0):
            pytest.skip("this device has no clock a queued launch can stop at")
        raise
    assert np.array_equal(a["failed"], b["failed"])
    assert (a["probed"], a["folds"], a["passes"]) == (b["probed"], b["folds"], b["passes"])
    assert e1.queue_stats()[:2] == (b["probed"], b["probed"]), "one probe a launch"
    assert e0.queue_stats()[0] < e1.queue_stats()[0]
    assert e1.queue_mode() == mode

