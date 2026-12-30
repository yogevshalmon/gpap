"""Batched vivification (`gpap_vivify`, cpp/kernels/bcp.py `_bcp_vivify_kernel` and
`_bcp_vivify_win_kernel`): the walk over each clause's literals, in order, on the clause as it
stands. A literal goes when "it true, every other literal still in the clause false" propagates
to a conflict.

What the tests prove:
* the flags are exactly the walk's, computed with the pure-Python reference
  (tests/reference/vivify.py), for the plain kernel and for every window of the windowed one
  (which shares a base per window), in both modes, scalar and WAVE (a queued call runs WAVE
  unless the engine pins scalar);
* every shortened clause is implied: on satisfiable formulas it holds in every model, found by
  enumeration, and the check is seen to fail on clauses with one literal too many removed;
* the engine is at its baseline afterwards: a check gives what it gave before;
* the prefix rule (`prefix=True`, `_bcp_vivify_prefix_kernel`) gives exactly the reference's
  clauses in both modes, each implied, and leaves the baseline too;
* the options, the stats and the budget do what gpap.h says, and a call split into several
  launches gives the walk's flags;
* the same holds where most tests do not conflict: on clauses of 20 to 60 literals that mostly
  stay, and on one of 300 literals whose result is known by construction;
* and where the clauses to shorten are also clauses of the engine's formula, as a solver's
  learned clauses are;
* the call is refused, by name, where the queue cannot engage;
* the public Python face, `BCPEngine.vivify`, gives the same clauses with the core's defaults.
Every test runs on the backend the suite runs on (`engine`), so `GPAP_BACKEND=opencl` holds the
OpenCL kernels (`cpp/kernels/bcp.cl`) to the same reference.
"""
import functools
import itertools
import os
import random

import numpy as np
import pytest

from gpap.engine import BCPEngine, CnfFormula, VivifyStats, _core
from tests.reference.vivify import ref_assumed, ref_prefix, ref_walk
from tests.support import implied_clauses, long_implied_clauses, random_cnf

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


def _run(engine, lits, off, rule):
    """One call in this file's shorthand: `rule` 0 is the plain walk (window 1), w > 0 the walk
    with window w, -1 the prefix rule. Returns (keep, stats)."""
    if rule < 0:
        return engine.vivify(lits, off, prefix=True)
    return engine.vivify(lits, off, window=rule if rule > 0 else 1)


def _kept(lits, off, keep):
    return [lits[off[i]:off[i + 1]][keep[off[i]:off[i + 1]]].tolist() for i in range(len(off) - 1)]


@pytest.mark.parametrize("shift", [0, 32])
@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_vivify_flags_are_the_walks(monkeypatch, seed, mode, shift):
    """Proves the flags are the walk's, computed with the reference BCP, and `tests` and `assumed`
    its counts, one test per literal tested and the literals the tests and the bases set by
    assumption, at every window and in both modes, on the formula's own split and on
    the int64 word: a window's shared base is no test, and a base that conflicts counts a test
    for each literal it removes."""
    monkeypatch.delenv("GPAP_SHIFT", raising=False)
    rng = random.Random(seed)
    nv = 40
    formula = random_cnf(rng, nv, 120, kmin=2, kmax=3)
    clauses = implied_clauses(rng, formula, nv, 300)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula), mode=mode, force_shift=shift)
    lits, off = _flat(clauses)
    ref = [ref_walk(formula, c) for c in clauses]
    want = [w for w, _ in ref]
    tests = sum(t for _, t in ref)
    removed = sum(len(c) for c in clauses) - sum(len(c) for c in want)
    assert removed > 0, "the inputs must leave the walk something to remove"
    for window in (0, 2, 4, 8):
        keep, st = _run(engine, lits, off, window)
        assert _kept(lits, off, keep) == want, f"window {window}"
        assert st.tests == tests, f"window {window}"
        assert st.assumed == sum(ref_assumed(formula, c, window) for c in clauses), window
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
    clauses = implied_clauses(rng, formula, nv, 200)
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
    lits, off = _flat(implied_clauses(rng, formula, nv, 300))
    _run(engine, lits, off, 0)
    _run(engine, lits, off, 4)
    after = engine.check_sets(s_lits, s_off)[0]
    assert np.array_equal(before, after)


@pytest.mark.parametrize("shift", [0, 32])
@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_prefix_flags_are_the_references(monkeypatch, seed, mode, shift):
    """Proves the prefix kernel's flags are the prefix rule's, computed with the reference BCP,
    and `tests` its count, one per literal set false and propagated, in both modes, on the
    formula's own split and on the int64 word; and that all three of its cases (a literal forced
    false, forced true, a conflict) occur."""
    monkeypatch.delenv("GPAP_SHIFT", raising=False)
    rng = random.Random(seed)
    nv = 40
    # Looser than the walk's formula: at 120 clauses nearly every literal fails on its own, and
    # every clause would end at its first literal.
    formula = random_cnf(rng, nv, 70, kmin=2, kmax=3)
    clauses = implied_clauses(rng, formula, nv, 300)
    # The forced-false case, by construction: with (a | b) in the formula, "a false" forces b,
    # so -b goes from [a, -b, ...]; the rest keeps the clause implied.
    for (a, b), c in zip([f for f in formula if len(f) == 2], clauses[:40]):
        if abs(a) != abs(b) and not {abs(a), abs(b)} & {abs(x) for x in c}:
            clauses.append([a, -b] + c)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula), mode=mode, force_shift=shift)
    lits, off = _flat(clauses)
    ref = [ref_prefix(formula, c) for c in clauses]
    want = [w for w, _ in ref]
    cut = sum(w == c[:len(w)] and len(w) < len(c) for w, c in zip(want, clauses))
    dropped = sum(w != c[:len(w)] for w, c in zip(want, clauses))
    assert cut > 0 and dropped > 0, "the inputs must end some clauses early and drop inner literals"
    keep, st = _run(engine, lits, off, -1)
    assert _kept(lits, off, keep) == want
    assert st.tests == st.assumed == sum(t for _, t in ref)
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
    clauses = implied_clauses(rng, formula, nv, 200)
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


@pytest.mark.parametrize("shift", [0, 32])
@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("window", [0, 4, -1])
def test_vivify_stopping_builds_resume_to_the_plain_builds_flags(monkeypatch, window, mode, shift):
    """Proves each kernel's stopping build (`*_stop`, which a launch with a deadline runs) gives
    the plain build's flags, in both modes, on the formula's own split and on the int64 word (a
    build of its own): with a watchdog's slice of 0 every launch stops after one clause and
    the queue resumes it (QueuedCall::run_jobs), so every resumed launch's first clause is
    checked too. Fails if the stopping build does not run, or resumes from the wrong clause."""
    monkeypatch.delenv("GPAP_SHIFT", raising=False)
    rng = random.Random(5)
    nv = 40
    # The prefix rule's formula is looser, as in test_prefix_flags_are_the_references: at 120
    # clauses most of these clauses end at their first literal, which a build that misreads the
    # long clauses' words still finds.
    formula = random_cnf(rng, nv, 70 if window < 0 else 120, kmin=2, kmax=3)
    clauses = implied_clauses(rng, formula, nv, 150)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula), mode=mode, force_shift=shift)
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
    lits, off = _flat(implied_clauses(rng, formula, nv, 50))
    want, _ = engine.vivify(lits, off, window=8)
    zero, _ = engine.vivify(lits, off)
    keep = np.ones(int(off[-1]), dtype=np.int8)
    _core.check(_core.load().gpap_vivify(engine._h, _core._p(lits, _core.c_int32),
                                         _core._p(off, _core.c_int64), len(off) - 1, None,
                                         _core._p(keep, _core.c_int8), None), "gpap_vivify")
    assert np.array_equal(keep.astype(bool), want)
    assert np.array_equal(zero, want)
    assert not np.array_equal(engine.vivify(lits, off, prefix=True)[0], want)


@pytest.mark.parametrize("window", [2, 4])
def test_vivify_window_on_one_clause_gives_the_walks_flags(window):
    """Proves the windowed kernel's flags are the walk's on a call of one clause, the fewest rows
    a call takes: two, which only the windowed kernel does, so the clause is longer than the
    window."""
    rng = random.Random(6)
    nv = 40
    formula = random_cnf(rng, nv, 120, kmin=2, kmax=3)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula))
    clauses = [c for c in implied_clauses(rng, formula, nv, 40)
               if len(ref_walk(formula, c)[0]) < len(c)][:5]
    assert clauses, "the inputs must leave the walk something to remove"
    for c in clauses:
        lits, off = _flat([c])
        keep, _ = _run(engine, lits, off, window)
        assert engine.K == 2, "the plain walk ran"
        assert _kept(lits, off, keep) == [ref_walk(formula, c)[0]]


@pytest.mark.parametrize("shift", [0, 32])
@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_a_clause_that_fits_the_window_shares_nothing(mode, shift):
    """Proves that clauses no longer than the window get the walk's flags, tests and assumed
    literals, alone and beside longer ones. A call of such clauses alone takes one row a clause, so
    it runs with no shared base. In a call that holds longer ones too the windowed kernel runs both
    kinds, two rows a clause, and that it skips the short ones' empty base step shows in its time
    alone; it has more clauses than rows, so one program runs a long one and then short ones, and
    the rows it leaves are at the baseline: a second call on them, the plain walk's, gives the same
    flags."""
    rng = random.Random(12)
    nv = 40
    formula = random_cnf(rng, nv, 120, kmin=2, kmax=3)
    clauses = implied_clauses(rng, formula, nv, 300)
    window = 6
    short = [c for c in clauses if len(c) <= window]
    long = [c for c in clauses if len(c) > window]
    assert len(short) > 40 and len(long) > 40, "precondition: both kinds"
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula), mode=mode, force_shift=shift)
    for call, many, rows in ((short, 1, 1), (long + short, 1, 2), (long + short, 100, 2)):
        ref = [ref_walk(formula, c) for c in call]
        flat = _flat(call * many)
        keep, st = _run(engine, *flat, window)
        assert _kept(*flat, keep) == [w for w, _ in ref] * many
        assert st.tests == many * sum(t for _, t in ref) and st.removed > 0
        assert st.assumed == many * sum(ref_assumed(formula, c, window) for c in call)
        jobs = len(call) * many
        assert engine.K == rows * jobs if many == 1 else engine.K < 2 * jobs, "the rows of a clause"
        assert np.array_equal(_run(engine, *flat, 1)[0], keep)


@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_every_rule_keeps_a_literal_when_every_literal_is_false_at_the_root(mode):
    """Proves a clause keeps at least one literal, as gpap_vivify promises, in both modes, when
    every literal is false at the root: only an unsatisfiable formula implies such a clause, here
    one whose conflict unit propagation does not reach, so the root is consistent and the call
    runs. At window 2 the clause of three has a base, which the windowed kernel runs. Fails if
    the prefix rule drops every literal it finds false."""
    formula = [[-1], [-2], [-5], [3, 4], [3, -4], [-3, 4], [-3, -4]]
    engine = _core.Engine(_core.Formula.from_clauses(5, formula), mode=mode)
    for clause in ([1, 2], [1, 2, 5]):
        lits, off = _flat([clause])
        for window in (-1, 0, 2):
            keep, _ = _run(engine, lits, off, window)
            assert keep.sum() >= 1, f"window {window} emptied the clause"
            assert engine.K == (2 if window == 2 and len(clause) == 3 else 1)
        keep, _ = _run(engine, lits, off, -1)
        assert _kept(lits, off, keep) == [ref_prefix(formula, clause)[0]]
    assert engine.queue_mode() == mode


def test_vivify_reports_a_memory_refusal_as_one():
    """Proves a call that the memory limit leaves no row for fails with GPAP_ERR_MEMORY and the
    sizing's reason, as gpap_check_sets does, not as a missing kernel."""
    rng = random.Random(8)
    nv = 40
    formula = random_cnf(rng, nv, 120, kmin=2, kmax=3)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula))
    lits, off = _flat(implied_clauses(rng, formula, nv, 200))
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


@pytest.mark.parametrize("rule", [4, 1, -1])
def test_vivify_stats_count_what_the_flags_show(rule):
    """Proves the stats: every clause walked, `removed` the literals whose flag is 0,
    `shortened` the clauses with one, tests run, the call complete, its time measured."""
    rng = random.Random(9)
    nv = 40
    formula = random_cnf(rng, nv, 120, kmin=2, kmax=3)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula))
    clauses = implied_clauses(rng, formula, nv, 200)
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
    later launches' flags come from blocks that start past the first clause. Clauses go longest
    first, so the first launch runs on the windowed kernel, two rows a clause, and the next, whose
    clauses all fit the window, on the plain one, on the same rows. Fails if a block's flags
    are read from the wrong place, or the budget ends a call it does not cut."""
    if os.environ.get("OCLGRIND_LOG"):
        pytest.skip("16,000 clauses are past what Oclgrind simulates in a laptop's memory; the "
                    "launches' blocks are checked on every other device")
    rng = random.Random(12)
    nv = 40
    formula = random_cnf(rng, nv, 120, kmin=2, kmax=3)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula))
    base = implied_clauses(rng, formula, nv, 400)
    ref = [ref_walk(formula, c) for c in base]
    clauses = [base[i % len(base)] for i in range(16000)]
    want = [ref[i % len(base)][0] for i in range(len(clauses))]
    lits, off = _flat(clauses)
    monkeypatch.setenv("GPAP_QUEUE_CLOCK", "0")
    before, window = engine.queue_stats()[0], 6
    longer = sum(len(c) > window for c in clauses)
    assert 0 < longer <= 4096 < len(clauses), "precondition: the first launch takes every long one"
    keep, st = engine.vivify(lits, off, seconds=1000.0, window=window)
    assert engine.queue_stats()[0] - before >= 2, "the call ran in one launch"
    assert _kept(lits, off, keep) == want
    assert st.stop == 0 and st.walked == st.clauses == len(clauses)   # GPAP_PROBE_COMPLETE
    assert st.tests == sum(ref[i % len(base)][1] for i in range(len(clauses)))
    assumed = [ref_assumed(formula, c, window) for c in base]
    assert st.assumed == sum(assumed[i % len(base)] for i in range(len(clauses)))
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
    base = implied_clauses(rng, formula, nv, 400)
    clauses = [base[i % len(base)] for i in range(20000)]
    lits, off = _flat(clauses)
    want, full = engine.vivify(lits, off, window=4)                     # the windowed kernel
    assert full.walked == len(clauses) and max(map(len, base)) > 4
    monkeypatch.setenv("GPAP_QUEUE_CLOCK", "1" if rule == "clock" else "0")
    keep, st = _or_skip_without_a_clock(
        engine, lambda: engine.vivify(lits, off, seconds=1e-6, window=4))
    assert st.stop == 2 and 0 < st.walked < len(clauses)               # GPAP_PROBE_DEADLINE
    order = _longest_first(off)
    for rank, i in enumerate(order):
        got = keep[off[i]:off[i + 1]]
        if rank < st.walked:
            assert np.array_equal(got, want[off[i]:off[i + 1]]), (rank, i)
        else:
            assert got.all(), (rank, i)


# ------------------------------------------------- long clauses, most of whose literals stay

@functools.lru_cache(maxsize=None)
def _long_case(seed):
    """A sparse formula, 20 clauses of 20 to 60 literals it implies which mostly stay under
    vivification (tests.support.long_implied_clauses), and both references on them:
    (nv, formula, clauses, walk, prefix). Cached: the references are this file's slow part, and
    the tests of both kernel modes and of the public face share them. Read only."""
    rng = random.Random(seed)
    nv = 500
    formula = random_cnf(rng, nv, 300, kmin=3, kmax=4)
    clauses = long_implied_clauses(rng, formula, nv, 20)
    return (nv, formula, clauses, [ref_walk(formula, c) for c in clauses],
            [ref_prefix(formula, c) for c in clauses])


@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("seed", [0, 1])
def test_long_clauses_that_mostly_stay_get_the_references_flags(seed, mode):
    """Proves the flags, and each rule's `tests`, are the reference's on clauses of 20 to 60
    literals most of whose tests do not conflict: the walk at windows 0 (the core's default), 1,
    4 and 64 (wider than any clause), and the prefix rule, in both modes. A test that does not
    conflict runs its propagation to the fixpoint and restores the row for the next test, dozens
    of times a clause. The short clauses above hardly ask for that: nearly every test of theirs
    conflicts, and nearly every clause ends at one literal. The floors keep these inputs from
    going the same way: at least three tests in four do not conflict, and both rules still
    remove literals, the prefix rule by ending clauses early and by dropping inner literals."""
    nv, formula, clauses, walk, prefix = _long_case(seed)
    assert all(20 <= len(c) <= 60 for c in clauses)
    tests = sum(t for _, t in walk)
    removed = sum(len(c) - len(w) for c, (w, _) in zip(clauses, walk))
    # A test that conflicts removes its literal, so the tests that did not are the rest.
    assert removed > 0 and tests - removed >= 0.75 * tests, (tests, removed)
    cut = sum(w == c[:len(w)] and len(w) < len(c) for (w, _), c in zip(prefix, clauses))
    dropped = sum(w != c[:len(w)] for (w, _), c in zip(prefix, clauses))
    assert cut > 0 and dropped > 0, "the inputs must end some clauses early and drop inner literals"
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula), mode=mode)
    lits, off = _flat(clauses)
    for window in (0, 1, 4, 64):
        keep, st = engine.vivify(lits, off, window=window)
        assert _kept(lits, off, keep) == [w for w, _ in walk], f"window {window}"
        assert (st.tests, st.removed) == (tests, removed), f"window {window}"
    keep, st = engine.vivify(lits, off, prefix=True)
    assert _kept(lits, off, keep) == [w for w, _ in prefix]
    assert st.tests == sum(t for _, t in prefix)
    assert engine.queue_mode() == mode


def _chain(rng, links, pads):
    """A formula that is one chain of `links` clauses of at most three literals,
    (a1 | x1), (~x1 | a2 | x2), ..., (~x_n-1 | a_n), over shuffled names and signs, its clauses
    shuffled too. Returns (nv, formula, a, x, pad): `a` and `x` in chain order, and `pad`,
    literals over `pads` variables the formula does not use."""
    nv = 2 * links - 1 + pads
    lit = [v if rng.random() < 0.5 else -v for v in rng.sample(range(1, nv + 1), nv)]
    a, x, pad = lit[:links], lit[links:2 * links - 1], lit[2 * links - 1:]
    formula = ([[a[0], x[0]]] + [[-x[t - 1], a[t], x[t]] for t in range(1, links - 1)]
               + [[-x[-1], a[-1]]])
    rng.shuffle(formula)
    return nv, formula, a, x, pad


@functools.lru_cache(maxsize=None)
def _chain_case():
    """A chain of 270 clauses (_chain) and one clause of 300 literals over it: the chain's 270
    a's and 25 pads in a shuffled order, then 5 more pads. Returns (nv, formula, a, x, pad,
    clause, walk, prefix), the last two the references on the clause. Cached for both kernel
    modes. Read only."""
    rng = random.Random(11)
    nv, formula, a, x, pad = _chain(rng, 270, 30)
    clause = a + pad[:25]
    rng.shuffle(clause)
    clause += pad[25:]
    return nv, formula, a, x, pad, clause, ref_walk(formula, clause), ref_prefix(formula, clause)


@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_a_clause_of_300_literals_keeps_what_its_construction_says(mode):
    """Proves the kernels on a clause of 300 literals, whose result follows from how it is built
    and is the reference's too. The formula is one chain of 270 clauses of at most three
    literals, (a1 | x1), (~x1 | a2 | x2), ..., (~x269 | a270); it implies their resolvent,
    (a1 | ... | a270). The clause holds every a, and 30 pads over variables the formula does not
    use.
    * The walk keeps exactly the a's, in 300 tests. Testing an a: the a's before it in the
      chain, false, force the x's true up to its clause, the a's after it force the x's false
      down to it, and its own clause holds, so nothing conflicts. Testing a pad: every a is
      false, the x's are forced true along the whole chain, and the last clause is falsified.
    * The prefix rule keeps every literal up to the last a, pads included: each is free at its
      turn, until the other a's, all false, force the last one true and end the clause. Only
      the pads after it go.
    A test of an a propagates along the whole chain, some 270 literals each forced by the one
    before, where the tests above settle in a few steps. The clause keeps the same literals
    among short clauses in one call, where a launch pads every clause to the longest."""
    nv, formula, a, x, pad, clause, walk, prefix = _chain_case()
    assert len(clause) == 300 and max(len(c) for c in formula) == 3
    want = [l for l in clause if l in a]
    last = max(i for i, l in enumerate(clause) if l in a)        # the last a: pads follow it
    assert len(want) == 270 and last < 295
    assert walk == (want, 300) and prefix == (clause[:last + 1], last)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula), mode=mode)
    lits, off = _flat([clause])
    for window in (0, 1, 4, 64):
        keep, st = engine.vivify(lits, off, window=window)
        assert _kept(lits, off, keep) == [want], f"window {window}"
        assert (st.walked, st.tests, st.removed, st.shortened) == (1, 300, 30, 1), window
        assert st.assumed == ref_assumed(formula, clause, window or 8), window
    keep, st = engine.vivify(lits, off, prefix=True)
    assert _kept(lits, off, keep) == [clause[:last + 1]]
    assert (st.tests, st.removed) == (last, 299 - last)
    # Among short clauses: three resolvents of a stretch of the chain, a pad in each. By the
    # same forcing each loses its pad and nothing else, and the reference agrees.
    short = [[-x[i - 1]] + a[i:j + 1] + [x[j]] for i, j in ((3, 9), (120, 124), (200, 230))]
    mixed = [short[0][:4] + [pad[0]] + short[0][4:], clause, [pad[1]] + short[1],
             short[2] + [pad[2]]]
    assert [ref_walk(formula, c)[0] for c in (mixed[0], mixed[2], mixed[3])] == short
    lits, off = _flat(mixed)
    keep, st = engine.vivify(lits, off)
    assert _kept(lits, off, keep) == [short[0], want, short[1], short[2]]
    assert (st.walked, st.removed, st.shortened) == (4, 33, 4)
    assert engine.queue_mode() == mode


# ------------------------------------------------- clauses that are also in the formula

@functools.lru_cache(maxsize=None)
def _learned_case():
    """A formula and clauses a solver could have learned from it, built so that it matters
    whether the engine's formula holds them. Returns (nv, formula, learned, walk, prefix,
    apart): the references on the formula WITH the learned clauses, and on how many clauses
    each reference without them gives another result. Cached for the tests that share it.
    Read only."""
    rng = random.Random(0)
    nv = base = 40                 # the random part's variables; each pair below adds three
    formula = random_cnf(rng, base, 70, kmin=2, kmax=3)
    learned = []
    for _ in range(12):
        # (p | q) follows from these four clauses by branching on c, and unit propagation
        # does not find it: with p and q false each of the four still has two free literals.
        pq = [v if rng.random() < 0.5 else -v for v in rng.sample(range(1, base + 1), 2)]
        c, d, e = nv + 1, nv + 2, nv + 3
        nv += 3
        formula += [pq + [c, d], pq + [c, -d], pq + [-c, e], pq + [-c, -e]]
        # (p | q | four more literals) is implied with it. Only a loaded (p | q) lets the
        # walk take the four off: testing one, p and q are false, and (p | q) is falsified.
        others = [v for v in range(1, base + 1) if v not in {abs(l) for l in pq}]
        more = [v if rng.random() < 0.5 else -v for v in rng.sample(others, 4)]
        wide = pq + more
        rng.shuffle(wide)
        learned += [pq, wide]
    rng.shuffle(formula)
    learned += implied_clauses(rng, formula, nv, 60)
    rng.shuffle(learned)
    full = formula + learned
    walk = [ref_walk(full, c) for c in learned]
    prefix = [ref_prefix(full, c) for c in learned]
    apart = (sum(ref_walk(formula, c)[0] != w for c, (w, _) in zip(learned, walk)),
             sum(ref_prefix(formula, c)[0] != w for c, (w, _) in zip(learned, prefix)))
    return nv, formula, learned, walk, prefix, apart


@pytest.mark.parametrize("how", ["built", "added", "updated"])
@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_clauses_that_are_in_the_formula_get_the_references_flags(how, mode):
    """Proves vivification where the clauses to shorten are also clauses of the engine's
    formula, as a solver's learned clauses are, whether the engine was built on them or took
    them since (gpap_engine_add_clauses), or took them in place of others
    (gpap_engine_update_clauses, here of the first two literals of each, which would change
    the flags if they stayed): the flags and `tests` are the reference's on the
    formula with them, for the walk at windows 0, 1 and 4 and for the prefix rule, in both
    modes. The inputs make the loading matter: some clauses follow from the formula only by
    case analysis, so that the loaded clause alone lets the walk shorten its supersets, and
    the reference without the learned clauses gives another result on at least one clause in
    seven. A run on a formula that lacked them would not pass."""
    nv, formula, learned, walk, prefix, apart = _learned_case()
    assert min(apart) >= len(learned) // 7, apart
    full = formula + learned
    if how == "built":
        engine = _core.Engine(_core.Formula.from_clauses(nv, full), mode=mode)
    elif how == "updated":
        stronger = [c[:2] for c in learned]
        engine = _core.Engine(_core.Formula.from_clauses(nv, stronger + formula), mode=mode)
        engine.update_clauses(remove=range(len(stronger)), add=learned)
    else:
        engine = _core.Engine(_core.Formula.from_clauses(nv, formula), mode=mode)
        engine.add_clauses(learned)
    assert engine.num_clauses == len(full)
    lits, off = _flat(learned)
    for window in (0, 1, 4):
        keep, st = engine.vivify(lits, off, window=window)
        assert _kept(lits, off, keep) == [w for w, _ in walk], f"window {window}"
        assert st.tests == sum(t for _, t in walk), f"window {window}"
    keep, st = engine.vivify(lits, off, prefix=True)
    assert _kept(lits, off, keep) == [w for w, _ in prefix]
    assert st.tests == sum(t for _, t in prefix)
    assert engine.queue_mode() == mode


# ------------------------------------------------- the refusals

@pytest.mark.parametrize("cause", ["GPAP_QUEUE", "GPAP_CLEAN", "units"])
def test_vivify_is_refused_where_the_queue_cannot_engage(monkeypatch, cause):
    """Proves gpap_vivify, which has no path but the queue, refuses the call where the queue
    does not engage: under GPAP_QUEUE=0 and under GPAP_CLEAN=0 (both read when the engine is
    created), and on a formula whose own units conflict. The status is GPAP_ERR_KERNEL and the
    message names the cause that applied, and neither of the others. The control: the same call
    runs on an engine made without the cause. A refused call changes nothing: the engine still
    checks."""
    monkeypatch.delenv("GPAP_QUEUE", raising=False)
    monkeypatch.delenv("GPAP_CLEAN", raising=False)
    formula = [[1, 2, 3], [-1, 2], [-2, 3], [3, 4], [-4, 5, 6]]
    lits, off = _flat([[1, 2, 3], [2, 3]])
    control = _core.Engine(_core.Formula.from_clauses(6, formula))
    keep, st = control.vivify(lits, off)
    assert st.walked == 2 and _kept(lits, off, keep) == [[3], [3]]
    if cause == "units":
        formula = formula + [[5], [-5]]
    else:
        monkeypatch.setenv(cause, "0")
    engine = _core.Engine(_core.Formula.from_clauses(6, formula))
    assert engine.flush_conflict == (cause == "units")
    with pytest.raises(_core.GpapError) as e:
        engine.vivify(lits, off)
    assert e.value.status == 5                                          # GPAP_ERR_KERNEL
    causes = {"GPAP_QUEUE": "$GPAP_QUEUE=0", "GPAP_CLEAN": "$GPAP_CLEAN=0",
              "units": "the formula's own units conflict"}
    assert "gpap_vivify: the queue did not engage" in str(e.value), str(e.value)
    assert [phrase in str(e.value) for phrase in causes.values()] == \
        [key == cause for key in causes], str(e.value)
    conflict = engine.check_sets(lits, off)[0]
    assert conflict.tolist() == [cause == "units"] * 2


@pytest.mark.parametrize("options", [{}, dict(window=1), dict(prefix=True)], ids=str)
def test_the_engines_counters_split_a_calls_literals(options):
    """Proves a vivify call adds the literals it assumed to the engine's decisions, as a check
    adds its sets', so the literals implied are the assigned ones less those: on a chain whose
    resolvent keeps every literal, each test ends with every variable of the chain set."""
    links = 30
    nv, formula, a, _, _ = _chain(random.Random(2), links, 0)
    engine = _core.Engine(_core.Formula.from_clauses(nv, formula))
    lits, off = _flat([a])
    before = engine.counters()
    keep, st = engine.vivify(lits, off, **options)
    after = engine.counters()
    assert after.decs - before.decs == st.assumed
    implied = (after.props - before.props) - st.assumed
    if options == dict(window=1):
        assert keep.all() and st.assumed == links * links and implied == links * (links - 1)
    else:
        assert 0 < implied and st.assumed < links * links


def test_an_unpinned_call_reports_its_work_as_the_bound():
    """Proves the batch bound a call reports (`Engine.batch_bound`, docs/ENGINE.md §7): on an
    engine nobody pinned, a call whose clauses use fewer rows than fit says "work", as a
    flags-only check of as few sets does. gpap_vivify asks the queue for the rows its clauses can
    use, which caps the batch by its work and is not a pin."""
    engine = _core.Engine(_core.Formula.from_clauses(6, [[1, 2, 3], [-1, 2], [-2, 3], [3, 4]]))
    lits, off = _flat([[1, 2, 3], [2, 3]])
    for options in ({}, {"window": 1}, {"prefix": True}):
        engine.vivify(lits, off, **options)
        assert engine.batch_bound == "work", options


# ------------------------------------------------- the public Python face

def _public_engine(nv, clauses, mode=None):
    """A `BCPEngine`, the public Python face, on device 0 of the backend the suite runs on."""
    formula = CnfFormula()
    formula.init_formula(nv, clauses)
    return BCPEngine(formula, mode=mode)


@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_the_public_engine_vivifies_as_the_reference(mode):
    """Proves `BCPEngine.vivify`, the public Python face of gpap_vivify, through what
    `gpap.engine` exports and nothing private: for each option it takes, the kept literals are
    the reference's (the walk's with no option, at windows 0, 1 and 4, and under a budget the
    call does not reach; the prefix rule's with `prefix=True`), on the long clauses that mostly
    stay. Its second result is a `VivifyStats`: the counts are the reference's, and `stopped`
    is empty for a call that walked every clause."""
    nv, formula, clauses, walk, prefix = _long_case(0)
    engine = _public_engine(nv, formula, mode)
    lits, off = _flat(clauses)
    counts = (len(clauses), len(clauses), sum(t for _, t in walk),
              sum(len(c) - len(w) for c, (w, _) in zip(clauses, walk)),
              sum(len(w) < len(c) for c, (w, _) in zip(clauses, walk)), "")
    for options in ({}, dict(window=0), dict(window=1), dict(window=4), dict(seconds=1000.0)):
        keep, st = engine.vivify(lits, off, **options)
        assert keep.dtype == bool and keep.shape == lits.shape, options
        assert _kept(lits, off, keep) == [w for w, _ in walk], options
        assert isinstance(st, VivifyStats) and st.seconds > 0, options
        assert (st.clauses, st.walked, st.tests, st.removed, st.shortened,
                st.stopped) == counts, options
    keep, st = engine.vivify(lits, off, prefix=True)
    assert _kept(lits, off, keep) == [w for w, _ in prefix]
    assert (st.walked, st.tests, st.stopped) == (len(clauses), sum(t for _, t in prefix), "")
    assert engine.mode == mode


def test_the_public_engine_passes_the_cores_defaults():
    """Proves a `BCPEngine.vivify` call with no option is the core's default call: the walk and
    not the prefix rule (their clauses differ on these inputs); with a shared window, which
    takes two rows a clause where `window=1` and the prefix rule take one (`K` is the rows the
    call ran on); and with no budget, every clause walked. A face with a default of its own
    would show in one of the three. tests/cli/test_cli_contracts.py holds the signatures."""
    nv, formula, clauses, walk, prefix = _long_case(0)
    pick = [i for i in range(len(clauses)) if walk[i][0] != prefix[i][0]][:3]
    assert len(pick) == 3, "the inputs must tell the two rules apart"
    lits, off = _flat([clauses[i] for i in pick])
    engine = _public_engine(nv, formula)
    keep, st = engine.vivify(lits, off)
    assert _kept(lits, off, keep) == [walk[i][0] for i in pick]
    assert engine.K == 6 and (st.walked, st.stopped) == (3, "")
    keep, _ = engine.vivify(lits, off, window=1)
    assert _kept(lits, off, keep) == [walk[i][0] for i in pick] and engine.K == 3
    keep, _ = engine.vivify(lits, off, prefix=True)
    assert _kept(lits, off, keep) == [prefix[i][0] for i in pick] and engine.K == 3


def test_the_public_engines_budget_cuts_the_call_and_says_so():
    """Proves `seconds` reaches the core through `BCPEngine.vivify`: a budget too small for
    20,000 clauses cuts the call, on a device whose launches stop at a clock and on one where
    the budget is checked between launches alike. `stopped` then reads "deadline", fewer
    clauses are walked than asked, and the result is sound: a literal goes only where the
    uncut call removes it, and `removed` counts the flags cleared."""
    if os.environ.get("OCLGRIND_LOG"):
        pytest.skip("20,000 clauses are past what Oclgrind simulates in a laptop's memory; the "
                    "budget's stops are checked on every other device")
    rng = random.Random(13)
    nv = 40
    formula = random_cnf(rng, nv, 120, kmin=2, kmax=3)
    base = implied_clauses(rng, formula, nv, 400)
    clauses = [base[i % len(base)] for i in range(20000)]
    lits, off = _flat(clauses)
    engine = _public_engine(nv, formula)
    full, whole = engine.vivify(lits, off)
    assert (whole.walked, whole.stopped) == (len(clauses), "") and whole.removed > 0
    keep, st = engine.vivify(lits, off, seconds=1e-6)
    assert st.stopped == "deadline" and 0 < st.walked < st.clauses == len(clauses)
    assert not (full & ~keep).any(), "a cut call removed a literal the whole call keeps"
    assert st.removed == int((~keep).sum())
