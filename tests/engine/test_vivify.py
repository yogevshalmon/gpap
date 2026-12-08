"""Batched vivification (`gpap_vivify`, cpp/kernels/bcp.py `_bcp_vivify_kernel` and
`_bcp_vivify_win_kernel`): the walk over each clause's literals, in order, on the clause as it
stands. A literal goes when "it true, every other literal still in the clause false" propagates
to a conflict.

What the tests prove:
* the flags are exactly the walk's, computed here with the pure-Python reference BCP, for the
  plain kernel and for every window of the windowed one (which shares a base per window), in
  both modes, scalar and WAVE (a queued call runs WAVE unless the engine pins scalar);
* every shortened clause is implied: on satisfiable formulas it holds in every model, found by
  enumeration, and the check is seen to fail on clauses with one literal too many removed;
* the engine is at its baseline afterwards: a check gives what it gave before;
* the prefix rule (`prefix=True`, `_bcp_vivify_prefix_kernel`) gives exactly the reference's
  clauses in both modes, each implied, and leaves the baseline too;
* the options, the stats and the budget do what gpap.h says, and a call split into several
  launches gives the walk's flags.
Every test runs on the backend the suite runs on (`engine`), so `GPAP_BACKEND=opencl` holds the
OpenCL kernels (`cpp/kernels/bcp.cl`) to the same reference.
"""
import itertools
import os
import random

import numpy as np
import pytest

from gpap.engine import _core
from tests.reference.bcp import lit_idx, ref_bcp
from tests.support import random_cnf

pytestmark = pytest.mark.engine


def _or_skip_without_a_clock(engine, fn):
    """fn(), or a skip where the call asked for launches that stop themselves
    ($GPAP_QUEUE_CLOCK=1) and the device has no clock to stop at, which only a device that need
    not have one may say (test_queue._must_stop: every CUDA device and NVIDIA's own OpenCL
    driver must). Elsewhere the refusal fails the test."""
    try:
        return fn()
    except _core.GpapError as err:
        name = engine.device_name
        must = engine.backend == "cuda" or ("CUDA" in name and "PoCL" not in name)
        if "GPAP_QUEUE_CLOCK" not in str(err) or must:
            raise
        pytest.skip(f"{name} has no clock a queued launch can stop at")


def _flat(clauses):
    lits = np.array([l for c in clauses for l in c], dtype=np.int32)
    off = np.zeros(len(clauses) + 1, dtype=np.int64)
    off[1:] = np.cumsum([len(c) for c in clauses])
    return lits, off


def _ref_walk(formula, clause):
    """The walk on one clause with the reference BCP: the shortened clause, and its tests (one
    per literal tested)."""
    cur = list(clause)
    p = tests = 0
    while p < len(cur):
        if len(cur) < 2:
            break
        test = [lit_idx(cur[p])] + [lit_idx(-l) for j, l in enumerate(cur) if j != p]
        conflict, _ = ref_bcp(formula, test)
        tests += 1
        if conflict:
            del cur[p]
        else:
            p += 1
    return cur, tests


def _ref_prefix(formula, clause):
    """The prefix rule on one clause with the reference BCP: the literals go false one at a
    time on top of the kept ones before; one already false goes, one already true or a conflict
    ends the clause there. A clause keeps its first literal when every literal goes. Returns the
    shortened clause and its tests: one per literal set false and propagated, the kept ones."""
    kept = []
    for l in clause:
        conflict, asg = ref_bcp(formula, [lit_idx(-x) for x in kept])
        assert not conflict
        if lit_idx(l) in asg:
            return kept + [l], len(kept)
        if lit_idx(-l) in asg:
            continue
        kept.append(l)
        if ref_bcp(formula, [lit_idx(-x) for x in kept])[0]:
            return kept, len(kept)
    return (kept or list(clause[:1])), len(kept)


def _implied_clauses(rng, formula, nv, n):
    """Clauses the formula implies, with literals to spare: a formula clause padded with other
    literals (a superset of an implied clause is implied), and the negation of an assumption set
    that propagates to a conflict."""
    out = []
    while len(out) < n:
        if rng.random() < 0.5:
            base = list(rng.choice(formula))
            pad = [v if rng.random() < 0.5 else -v for v in rng.sample(range(1, nv + 1), 4)
                   if v not in {abs(x) for x in base}]
            c = base + pad
            rng.shuffle(c)
            out.append(c)
        else:
            s = [v if rng.random() < 0.5 else -v for v in rng.sample(range(1, nv + 1), 6)]
            conflict, _ = ref_bcp(formula, [lit_idx(l) for l in s])
            if conflict:
                out.append([-l for l in s])
    return out


def _run(engine, lits, off, rule):
    """One call in this file's shorthand: `rule` 0 is the plain walk (window 1), w > 0 the walk
    with window w, -1 the prefix rule. Returns (keep, stats)."""
    if rule < 0:
        return engine.vivify(lits, off, prefix=True)
    return engine.vivify(lits, off, window=rule if rule > 0 else 1)


def _kept(lits, off, keep):
    return [lits[off[i]:off[i + 1]][keep[off[i]:off[i + 1]]].tolist() for i in range(len(off) - 1)]


@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_vivify_flags_are_the_walks(seed, mode):
    """Proves the flags are the walk's, computed with the reference BCP, and `tests` its count,
    one per literal tested, at every window and in both modes: a window's shared base is no test,
    and a base that conflicts counts a test for each literal it removes."""
    rng = random.Random(seed)
    nv = 40
    formula = random_cnf(rng, nv, 120, kmin=2, kmax=3)
    clauses = _implied_clauses(rng, formula, nv, 300)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula), mode=mode)
    lits, off = _flat(clauses)
    ref = [_ref_walk(formula, c) for c in clauses]
    want = [w for w, _ in ref]
    tests = sum(t for _, t in ref)
    removed = sum(len(c) for c in clauses) - sum(len(c) for c in want)
    assert removed > 0, "the inputs must leave the walk something to remove"
    for window in (0, 2, 4, 8):
        keep, st = _run(engine, lits, off, window)
        assert _kept(lits, off, keep) == want, f"window {window}"
        assert st.tests == tests, f"window {window}"
    assert engine.queue_mode() == mode


def _models(formula, nv):
    for bits in itertools.product((False, True), repeat=nv):
        if all(any((l > 0) == bits[abs(l) - 1] for l in c) for c in formula):
            yield bits


def _holds(clause, model):
    return any((l > 0) == model[abs(l) - 1] for l in clause)


def test_vivify_keeps_every_clause_implied():
    rng = random.Random(7)
    nv = 14
    formula, models = None, []
    # A formula with many models: few short clauses hold in all of them, so a clause shortened
    # one literal too far is caught. (With a handful of models nearly every short clause is
    # implied, and the check below would pass whatever the kernel kept.)
    for _ in range(50):
        f = random_cnf(rng, nv, 24, kmin=2, kmax=3)
        models = list(_models(f, nv))
        if len(models) >= 100:
            formula = f
            break
    assert formula is not None
    clauses = _implied_clauses(rng, formula, nv, 200)
    for c in clauses:                        # the inputs are implied: they hold in every model
        assert all(_holds(c, m) for m in models)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula))
    lits, off = _flat(clauses)
    caught = 0
    for window in (0, 4):
        keep, _ = _run(engine, lits, off, window)
        for c in _kept(lits, off, keep):
            assert c and all(_holds(c, m) for m in models), (window, c)
            # The control: one literal more removed must break some clause, or the model check
            # could not tell an unsound result from a sound one.
            if len(c) >= 2 and not all(_holds(c[1:], m) for m in models):
                caught += 1
    assert caught > 0


def test_vivify_leaves_the_engine_at_its_baseline():
    rng = random.Random(3)
    nv = 40
    formula = random_cnf(rng, nv, 120, kmin=2, kmax=3)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula))
    sets = [[v if rng.random() < 0.5 else -v for v in rng.sample(range(1, nv + 1), 3)]
            for _ in range(500)]
    s_lits, s_off = _flat(sets)
    before = engine.check_sets(s_lits, s_off)[0]
    lits, off = _flat(_implied_clauses(rng, formula, nv, 300))
    _run(engine, lits, off, 0)
    _run(engine, lits, off, 4)
    after = engine.check_sets(s_lits, s_off)[0]
    assert np.array_equal(before, after)


@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_prefix_flags_are_the_references(seed, mode):
    """Proves the prefix kernel's flags are the prefix rule's, computed with the reference BCP,
    and `tests` its count, one per literal set false and propagated, in both modes; and that all
    three of its cases (a literal forced false, forced true, a conflict) occur."""
    rng = random.Random(seed)
    nv = 40
    # Looser than the walk's formula: at 120 clauses nearly every literal fails on its own, and
    # every clause would end at its first literal.
    formula = random_cnf(rng, nv, 70, kmin=2, kmax=3)
    clauses = _implied_clauses(rng, formula, nv, 300)
    # The forced-false case, by construction: with (a | b) in the formula, "a false" forces b,
    # so -b goes from [a, -b, ...]; the rest keeps the clause implied.
    for (a, b), c in zip([f for f in formula if len(f) == 2], clauses[:40]):
        if abs(a) != abs(b) and not {abs(a), abs(b)} & {abs(x) for x in c}:
            clauses.append([a, -b] + c)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula), mode=mode)
    lits, off = _flat(clauses)
    ref = [_ref_prefix(formula, c) for c in clauses]
    want = [w for w, _ in ref]
    cut = sum(w == c[:len(w)] and len(w) < len(c) for w, c in zip(want, clauses))
    dropped = sum(w != c[:len(w)] for w, c in zip(want, clauses))
    assert cut > 0 and dropped > 0, "the inputs must end some clauses early and drop inner literals"
    keep, st = _run(engine, lits, off, -1)
    assert _kept(lits, off, keep) == want
    assert st.tests == sum(t for _, t in ref)
    assert engine.queue_mode() == mode


def test_prefix_keeps_every_clause_implied_and_the_baseline():
    """Proves every clause the prefix kernel returns holds in every model of the formula (the
    control: one more literal removed breaks some), and that the engine is at its baseline
    afterwards."""
    rng = random.Random(7)
    nv = 14
    formula, models = None, []
    for _ in range(50):
        f = random_cnf(rng, nv, 24, kmin=2, kmax=3)
        models = list(_models(f, nv))
        if len(models) >= 100:
            formula = f
            break
    assert formula is not None
    clauses = _implied_clauses(rng, formula, nv, 200)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula))
    sets = [[v if rng.random() < 0.5 else -v for v in rng.sample(range(1, nv + 1), 3)]
            for _ in range(300)]
    s_lits, s_off = _flat(sets)
    before = engine.check_sets(s_lits, s_off)[0]
    lits, off = _flat(clauses)
    keep, _ = _run(engine, lits, off, -1)
    caught = 0
    for c in _kept(lits, off, keep):
        assert c and all(_holds(c, m) for m in models), c
        if len(c) >= 2 and not all(_holds(c[1:], m) for m in models):
            caught += 1
    assert caught > 0
    assert np.array_equal(before, engine.check_sets(s_lits, s_off)[0])


def test_vivify_rejects_a_bad_literal():
    engine = _core.Engine(_core.Formula.from_clauses(3, [[1, 2], [-2, 3]]))
    lits, off = _flat([[1, 4]])
    with pytest.raises(_core.GpapError):
        engine.vivify(lits, off)


@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("window", [0, 4, -1])
def test_vivify_stopping_builds_resume_to_the_plain_builds_flags(monkeypatch, window, mode):
    """Proves each kernel's stopping build (`*_stop`, which a launch with a deadline runs) gives
    the plain build's flags, in both modes: with a watchdog's slice of 0 every launch stops after one clause and
    the queue resumes it (QueuedCall::run_jobs), so every resumed launch's first clause is
    checked too. Fails if the stopping build does not run, or resumes from the wrong clause."""
    rng = random.Random(5)
    nv = 40
    formula = random_cnf(rng, nv, 120, kmin=2, kmax=3)
    clauses = _implied_clauses(rng, formula, nv, 150)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula), mode=mode)
    lits, off = _flat(clauses)
    monkeypatch.setenv("GPAP_QUEUE_CLOCK", "0")
    monkeypatch.setenv("GPAP_QUEUE_WATCHDOG", "0")
    want, _ = _run(engine, lits, off, window)
    monkeypatch.setenv("GPAP_QUEUE_CLOCK", "1")
    monkeypatch.setenv("GPAP_QUEUE_WATCHDOG", "1")
    monkeypatch.setenv("GPAP_QUEUE_SLICE", "0")
    before = engine.queue_stats()[0]
    got, _ = _or_skip_without_a_clock(engine, lambda: _run(engine, lits, off, window))
    assert engine.queue_stats()[0] - before > 1, "the call did not stop and resume"
    assert np.array_equal(got, want)
    assert engine.queue_mode() == mode


def test_vivify_null_options_and_stats_are_the_defaults():
    """Proves `opts` and `stats_out` are optional: gpap_vivify with NULL for both gives the
    flags of `{0}` options, which are the walk's, not the prefix rule's (they differ on these
    inputs). Which window ran the flags cannot show: they are the same at every window."""
    rng = random.Random(4)
    nv = 40
    formula = random_cnf(rng, nv, 120, kmin=2, kmax=3)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula))
    lits, off = _flat(_implied_clauses(rng, formula, nv, 50))
    want, _ = engine.vivify(lits, off, window=8)
    zero, _ = engine.vivify(lits, off)
    keep = np.ones(int(off[-1]), dtype=np.int8)
    _core.check(_core.load().gpap_vivify(engine._h, _core._p(lits, _core.c_int32),
                                         _core._p(off, _core.c_int64), len(off) - 1, None,
                                         _core._p(keep, _core.c_int8), None), "gpap_vivify")
    assert np.array_equal(keep.astype(bool), want)
    assert np.array_equal(zero, want)
    assert not np.array_equal(engine.vivify(lits, off, prefix=True)[0], want)


@pytest.mark.parametrize("window", [2, 8])
def test_vivify_window_on_one_clause_gives_the_walks_flags(window):
    """Proves the windowed kernel's flags are the walk's on a call of one clause, the fewest rows
    a call takes (the windowed kernel runs two rows a clause)."""
    rng = random.Random(6)
    nv = 40
    formula = random_cnf(rng, nv, 120, kmin=2, kmax=3)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula))
    clauses = [c for c in _implied_clauses(rng, formula, nv, 40)
               if len(_ref_walk(formula, c)[0]) < len(c)][:5]
    assert clauses, "the inputs must leave the walk something to remove"
    for c in clauses:
        lits, off = _flat([c])
        keep, _ = _run(engine, lits, off, window)
        assert _kept(lits, off, keep) == [_ref_walk(formula, c)[0]]


@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_every_rule_keeps_a_literal_when_every_literal_is_false_at_the_root(mode):
    """Proves a clause keeps at least one literal, as gpap_vivify promises, in both modes, when
    every literal is false at the root: only an unsatisfiable formula implies such a clause, here one whose
    conflict unit propagation does not reach, so the root is consistent and the call runs.
    Fails if the prefix rule drops every literal it finds false."""
    formula = [[-1], [-2], [3, 4], [3, -4], [-3, 4], [-3, -4]]
    engine = _core.Engine(_core.Formula.from_clauses(4, formula), mode=mode)
    lits, off = _flat([[1, 2]])
    for window in (-1, 0, 4):
        keep, _ = _run(engine, lits, off, window)
        assert keep.sum() >= 1, f"window {window} emptied the clause"
    keep, _ = _run(engine, lits, off, -1)
    assert _kept(lits, off, keep) == [_ref_prefix(formula, [1, 2])[0]]
    assert engine.queue_mode() == mode


def test_vivify_reports_a_memory_refusal_as_one():
    """Proves a call that the memory limit leaves no row for fails with GPAP_ERR_MEMORY and the
    sizing's reason, as gpap_check_sets does, not as a missing kernel."""
    rng = random.Random(8)
    nv = 40
    formula = random_cnf(rng, nv, 120, kmin=2, kmax=3)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula))
    lits, off = _flat(_implied_clauses(rng, formula, nv, 200))
    _core.set_mem_limit(4096, 0)             # not one row beside what the engine holds
    try:
        with pytest.raises(_core.GpapMemoryError, match="not even one row fits"):
            engine.vivify(lits, off)
    finally:
        _core.set_mem_limit(None, 0)


@pytest.mark.parametrize("bad", [dict(window=-1), dict(prefix=2), dict(seconds=-1.0),
                                 dict(seconds=float("nan"))])
def test_vivify_refuses_options_out_of_range(bad):
    """Proves a negative window, a prefix switch other than 0 or 1, and a negative or NaN budget
    are refused with GPAP_ERR_ARG."""
    engine = _core.Engine(_core.Formula.from_clauses(3, [[1, 2], [-2, 3]]))
    lits, off = _flat([[1, 2, 3]])
    with pytest.raises(_core.GpapError) as e:
        engine.vivify(lits, off, **bad)
    assert e.value.status == 1                                  # GPAP_ERR_ARG


@pytest.mark.parametrize("rule", [8, 1, -1])
def test_vivify_stats_count_what_the_flags_show(rule):
    """Proves the stats: every clause walked, `removed` the literals whose flag is 0,
    `shortened` the clauses with one, tests run, the call complete, its time measured."""
    rng = random.Random(9)
    nv = 40
    formula = random_cnf(rng, nv, 120, kmin=2, kmax=3)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula))
    clauses = _implied_clauses(rng, formula, nv, 200)
    lits, off = _flat(clauses)
    keep, st = _run(engine, lits, off, rule)
    assert st.clauses == len(clauses) and st.walked == len(clauses)
    assert st.removed == int((~keep).sum()) > 0
    assert st.shortened == sum(1 for i in range(len(clauses)) if not keep[off[i]:off[i + 1]].all())
    assert st.tests > 0 and st.stop == 0 and st.seconds > 0             # GPAP_PROBE_COMPLETE


def test_vivify_over_several_launches_gives_the_walks_flags(monkeypatch):
    """Proves a call split into several launches gives the walk's flags and stats, computed with
    the reference BCP: under a budget it does not reach, with launches that cannot stop
    ($GPAP_QUEUE_CLOCK=0), the queue's block rule (cpp/src/queue_blocks.hpp) hands out 4,096
    clauses and then the rest (a buffer limit, $GPAP_OPENCL_MAX_BUFFER, cuts more launches), so
    later launches' flags come from blocks that start past the first clause. Fails if a block's
    flags are read from the wrong place, or the budget ends a call it does not cut."""
    if os.environ.get("OCLGRIND_LOG"):
        pytest.skip("20,000 clauses are past what Oclgrind simulates in a laptop's memory; the "
                    "launches' blocks are checked on every other device")
    rng = random.Random(12)
    nv = 40
    formula = random_cnf(rng, nv, 120, kmin=2, kmax=3)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula))
    base = _implied_clauses(rng, formula, nv, 400)
    ref = [_ref_walk(formula, c) for c in base]
    clauses = [base[i % len(base)] for i in range(20000)]
    want = [ref[i % len(base)][0] for i in range(len(clauses))]
    lits, off = _flat(clauses)
    monkeypatch.setenv("GPAP_QUEUE_CLOCK", "0")
    before = engine.queue_stats()[0]
    keep, st = engine.vivify(lits, off, seconds=1000.0)
    assert engine.queue_stats()[0] - before >= 2, "the call ran in one launch"
    assert _kept(lits, off, keep) == want
    assert st.stop == 0 and st.walked == st.clauses == len(clauses)   # GPAP_PROBE_COMPLETE
    assert st.tests == sum(ref[i % len(base)][1] for i in range(len(clauses)))
    assert st.removed == sum(len(c) - len(w) for c, w in zip(clauses, want))
    assert st.shortened == sum(len(w) < len(c) for c, w in zip(clauses, want))


def _longest_first(off):
    lens = np.diff(off)
    return sorted(range(len(lens)), key=lambda i: -lens[i])            # stable, as the call's


@pytest.mark.parametrize("rule", ["clock", "between"])
def test_vivify_budget_ends_with_the_clauses_that_finished(monkeypatch, rule):
    """Proves the time budget: a call cut by it reports DEADLINE and walked < clauses, the
    clauses it walked are the first ones longest first and carry the flags an uncut call gives
    them, and every other clause keeps every literal. Under both stopping rules: a launch that
    stops itself on the device clock, and one checked between launches ($GPAP_QUEUE_CLOCK=0).
    Fails if a stopped launch's clauses are read past what it finished."""
    if os.environ.get("OCLGRIND_LOG"):
        pytest.skip("20,000 clauses are past what Oclgrind simulates in a laptop's memory; the "
                    "budget's stops are checked on every other device")
    rng = random.Random(10)
    nv = 40
    formula = random_cnf(rng, nv, 120, kmin=2, kmax=3)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula))
    base = _implied_clauses(rng, formula, nv, 400)
    clauses = [base[i % len(base)] for i in range(20000)]
    lits, off = _flat(clauses)
    want, full = engine.vivify(lits, off)
    assert full.walked == len(clauses)
    monkeypatch.setenv("GPAP_QUEUE_CLOCK", "1" if rule == "clock" else "0")
    keep, st = _or_skip_without_a_clock(engine, lambda: engine.vivify(lits, off, seconds=1e-6))
    assert st.stop == 2 and 0 < st.walked < len(clauses)               # GPAP_PROBE_DEADLINE
    order = _longest_first(off)
    for rank, i in enumerate(order):
        got = keep[off[i]:off[i + 1]]
        if rank < st.walked:
            assert np.array_equal(got, want[off[i]:off[i + 1]]), (rank, i)
        else:
            assert got.all(), (rank, i)
