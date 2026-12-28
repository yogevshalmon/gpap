"""The job queue (docs/ENGINE.md, "The queue"): entry point 1 for many sets on few rows.

A queued launch gives every set the conflict flag and the implied count a launch of its own
gives, and leaves every row at the post-flush baseline, packed words and bitmap. The sweeps that
run on it (`gpap_probe_*`, and `gpap_check_sets` when it returns flags only) report what the
chunked sweeps report, in the same order. `GPAP_QUEUE=0` is the chunked sweep.

Each test also asserts that the queue ran (`queue_stats`): two chunked sweeps agree trivially.
"""
import itertools
import os
import random
import subprocess

import numpy as np
import pytest

from gpap.engine import _core
from tests.reference.bcp import lit_idx, ref_bcp
from tests.support import example_binary, need_binary, random_cnf

pytestmark = pytest.mark.engine


@pytest.fixture(autouse=True)
def _no_watchdog(monkeypatch):
    """A device whose long kernels a watchdog kills (a display GPU, WSL) splits queued launches
    by the clock, so the launches these tests count would depend on the machine: every test
    runs as on a device without one unless it sets $GPAP_QUEUE_WATCHDOG itself, and with the
    stop and its slice as the library sets them unless it sets $GPAP_QUEUE_CLOCK or
    $GPAP_QUEUE_SLICE."""
    monkeypatch.setenv("GPAP_QUEUE_WATCHDOG", "0")
    monkeypatch.delenv("GPAP_QUEUE_CLOCK", raising=False)
    monkeypatch.delenv("GPAP_QUEUE_SLICE", raising=False)


@pytest.fixture(params=["0", "1"], ids=["full", "clock"])
def either_rule(request, monkeypatch):
    """Both block rules of launches that cannot stop themselves ($GPAP_QUEUE_CLOCK=0), for a test
    of answers: full launches ("0"), and the clock's rule ("1", as on a watchdog device, or
    under a budget, without a device clock), which pages a call across several launches, so
    every launch after the first, its offsets and its order are checked too."""
    monkeypatch.setenv("GPAP_QUEUE_WATCHDOG", request.param)
    monkeypatch.setenv("GPAP_QUEUE_CLOCK", "0")
    return request.param


@pytest.fixture(params=["full", "clock", "slice0"])
def any_rule(request, monkeypatch):
    """Every way a call's launches run, for a test of answers: the two of `either_rule`, and
    launches that stop themselves after one set each and are resumed ("slice0": a watchdog's
    slice of 0 is a deadline already past at every launch), so every resumed launch's first
    set, its counter readback and its readbacks are checked too."""
    if request.param == "full":
        monkeypatch.setenv("GPAP_QUEUE_CLOCK", "0")
    elif request.param == "clock":
        monkeypatch.setenv("GPAP_QUEUE_WATCHDOG", "1")
        monkeypatch.setenv("GPAP_QUEUE_CLOCK", "0")
    else:
        _stopping(monkeypatch, watchdog="1", slice_s="0")
        _clock_or_skip(monkeypatch)
    return request.param


#: Entails -1 (assuming 1 forces 2 and -2), so a width-1 sweep finds a unit to fold in.
UNIT_CLAUSES = [[-1, 2], [-1, -2], [3, 4, 5], [-3, 6], [-6, -4, 7], [2, 5, 8], [-8, -5, 3]]
#: Five sets for four pinned rows: one more than a launch of one set a row.
FIVE = np.array([[1], [2], [3], [-4], [5]], dtype=np.int32)


def _stopping(monkeypatch, watchdog="0", slice_s=None):
    """Launches that must stop themselves ($GPAP_QUEUE_CLOCK=1: a device without a clock refuses
    the call), under a watchdog or not, with a watchdog's slice of `slice_s` seconds."""
    monkeypatch.setenv("GPAP_QUEUE_CLOCK", "1")
    monkeypatch.setenv("GPAP_QUEUE_WATCHDOG", watchdog)
    if slice_s is not None:
        monkeypatch.setenv("GPAP_QUEUE_SLICE", slice_s)


def _must_stop(eng) -> bool:
    """Whether this device has a clock its queued launches stop at: every CUDA device and
    NVIDIA's own OpenCL driver (its devices' version strings say CUDA), whose `%globaltimer`
    counts nanoseconds. No other device has one, since gpap uses a clock only where its rate is
    stated (issue 100): not PoCL's CPU device, another vendor's GPU, PoCL's CUDA driver or
    Oclgrind."""
    name = eng.device_name
    return eng.backend == "cuda" or ("CUDA" in name and "PoCL" not in name)


def _or_skip_without_a_clock(eng, fn):
    """fn(), or a skip where the device has no clock a queued launch can stop at, which only a
    device that need not have one (_must_stop) may: elsewhere the refusal fails the test."""
    try:
        return fn()
    except _core.GpapError as err:
        if "GPAP_QUEUE_CLOCK" not in str(err) or _must_stop(eng):
            raise
        pytest.skip(f"{eng.device_name} has no clock a queued launch can stop at")


def _clock_or_skip(monkeypatch):
    """Skip, as _or_skip_without_a_clock does, unless this device's launches can stop."""
    eng = _engine(monkeypatch, _core.Formula.from_clauses(8, UNIT_CLAUSES), True)

    def run():
        with eng.probe_tuples(FIVE, batch=4):
            pass
    _or_skip_without_a_clock(eng, run)


def _engine(monkeypatch, f, queue, **kw):
    """An engine with the queue on or off. The switch is read when the engine is created."""
    monkeypatch.setenv("GPAP_QUEUE", "1" if queue else "0")
    return _core.Engine(f, **kw)


def _tuples(rng, nv, n, k):
    """`n` tuples of `k` DIMACS literals, some with a repeated literal or an l / ~l pair, the two
    ways a tuple can stop before it propagates anything."""
    out = []
    for _ in range(n):
        t = [v if rng.random() < 0.5 else -v for v in rng.sample(range(1, nv + 1), k)]
        if k >= 2 and rng.random() < 0.15:
            t[1] = t[0]
        elif k >= 2 and rng.random() < 0.15:
            t[1] = -t[0]
        out.append(t)
    return np.array(out, dtype=np.int32)


def _flat(sets):
    lits = np.array([x for s in sets for x in s], dtype=np.int32)
    offsets = np.cumsum([0] + [len(s) for s in sets]).astype(np.int64)
    return lits, offsets


def _baseline(f, rows, **kw):
    """The post-flush state of `rows` rows, read off a fresh engine: packed words, assignment."""
    e = _core.Engine(f, **kw)
    e.reset(rows)
    return e.packed_rows(np.arange(rows)), e.rows_assignment(np.arange(rows))


def _assert_rows_at_baseline(eng, f, what, **kw):
    rows = eng.K
    packed, assign = _baseline(f, rows, **kw)
    post = eng.packed_rows(np.arange(rows))
    assert (post == packed).all(), (what, "packed rows not restored",
                                    np.argwhere(post != packed)[:5].tolist())
    post = eng.rows_assignment(np.arange(rows))
    assert (post == assign).all(), (what, "bitmap not restored",
                                    np.argwhere(post != assign)[:5].tolist())


@pytest.mark.usefixtures("any_rule")
@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("shift", [16, 8, 32])
def test_queued_sweep_reports_the_reference_and_restores_every_row(monkeypatch, mode, shift):
    """On few rows and many tuples (so every row runs several), a queued sweep reports exactly
    the tuples the reference BCP conflicts on, in input order, and afterwards every row equals
    the baseline, conflicted jobs included."""
    rng = random.Random(23)
    launches = 0
    for trial in range(8):
        nv = rng.randint(6, 13)
        clauses = random_cnf(rng, nv, rng.randint(4, 23))    # units included
        f = _core.Formula.from_clauses(nv, clauses)
        if f.info.has_empty_clause:
            continue
        kw = dict(mode=mode, force_shift=shift)
        eng = _engine(monkeypatch, f, True, **kw)
        if eng.flush_conflict:
            continue
        rows = rng.randint(2, 7)
        for k in (1, 2, 3):
            t = _tuples(rng, nv, rng.randint(rows + 1, 60), k)
            with eng.probe_tuples(t, batch=rows) as sweep:
                got = [tuple(x) for x in sweep.conflicts().tolist()]
                assert int(sweep.stats.probed) == len(t)
            want = [tuple(x) for x in t.tolist()
                    if ref_bcp(clauses, [lit_idx(v) for v in x])[0]]
            assert got == want, (mode, shift, trial, k)
            assert eng.K == rows, "a pinned batch is the queue's row count"
            _assert_rows_at_baseline(eng, f, (mode, shift, trial, k), **kw)
        launches += eng.queue_stats()[0]
    assert launches > 0, "no sweep ran on the queue"


def _host_slice_lits() -> int:
    """How many literals the host draws from a sweep's source at a time while it fills a
    queued launch (gpap::kQueueHostSliceLits), read off the block rule's driver. Under Oclgrind
    (docs/OPENCL.md) the tests that need it skip: their launch of two slices' sets takes more
    memory to simulate than a laptop has, and what they check, the slicing, is host code, which
    they check on every other device."""
    if os.environ.get("OCLGRIND_LOG"):
        pytest.skip("a launch of two host slices' sets is past what Oclgrind simulates in a "
                    "laptop's memory; the slicing is host code, checked on every other device")
    driver = example_binary("gpap_test_queue_blocks")
    need_binary(driver)
    out = subprocess.run([str(driver), "--constants"], capture_output=True, text=True,
                         timeout=60, check=True).stdout.split()
    return int(out[1])


@pytest.mark.parametrize("k", [1, 2, 3])
def test_a_launch_filled_over_several_host_slices_reports_the_reference(monkeypatch, either_rule,
                                                                        k):
    """The host fills a queued launch a slice of literals at a time, so a large launch's
    literals never sit in a second, wider host buffer (PROBE_QUEUE_FINDINGS.md §13). Two slices
    and five sets more, drawn from a pool the reference judged, report exactly the conflicting
    tuples in input order: no set is lost, repeated or moved at a slice's edge. Under full
    launches they are one launch."""
    n = 2 * (_host_slice_lits() // k) + 5
    nv = 16
    clauses = random_cnf(random.Random(1), nv, 44, kmin=2, kmax=4)
    f = _core.Formula.from_clauses(nv, clauses)
    eng = _engine(monkeypatch, f, True)
    assert not eng.flush_conflict, "precondition: this seed's formula is not UNSAT at the root"
    pool = _tuples(random.Random(100 + k), nv, 64, k)
    conflicts = np.array([ref_bcp(clauses, [lit_idx(v) for v in t])[0] for t in pool.tolist()],
                         dtype=bool)
    assert 0 < conflicts.sum() < len(pool), "precondition: the pool must mix both answers"
    pick = np.random.default_rng(41).integers(0, len(pool), n)
    t = pool[pick]
    with eng.probe_tuples(t, batch=4) as sweep:
        got = sweep.conflicts().tolist()
        assert int(sweep.stats.probed) == n
    assert got == t[conflicts[pick]].tolist()
    if either_rule == "0":
        assert eng.queue_stats() == (1, n), "one launch over every slice"
    else:
        assert eng.queue_stats()[1] == n


@pytest.mark.parametrize("k", [1, 3])
def test_a_tuple_budget_inside_a_host_slice_stops_on_its_count(monkeypatch, k):
    """A tuple budget that ends inside a host slice of a full launch: the last slice asks its
    source for what is left of the launch, not a whole slice, so the sweep probes exactly the
    budget, the reference's prefix, in one launch, and no tuple past it reaches the matrix."""
    per_slice = _host_slice_lits() // k
    budget = per_slice + per_slice // 3 + 7          # inside the second slice
    n = 2 * per_slice + 5
    nv = 16
    clauses = random_cnf(random.Random(1), nv, 44, kmin=2, kmax=4)
    f = _core.Formula.from_clauses(nv, clauses)
    eng = _engine(monkeypatch, f, True)
    assert not eng.flush_conflict, "precondition: this seed's formula is not UNSAT at the root"
    pool = _tuples(random.Random(200 + k), nv, 64, k)
    conflicts = np.array([ref_bcp(clauses, [lit_idx(v) for v in t])[0] for t in pool.tolist()],
                         dtype=bool)
    assert 0 < conflicts.sum() < len(pool), "precondition: the pool must mix both answers"
    pick = np.random.default_rng(43).integers(0, len(pool), n)
    t = pool[pick]
    with eng.probe_tuples(t, batch=4, max_tuples=budget) as sweep:
        got = sweep.conflicts().tolist()
        assert int(sweep.stats.probed) == budget
        assert int(sweep.stats.exhausted) == 0
    assert got == t[:budget][conflicts[pick[:budget]]].tolist()
    assert eng.queue_stats() == (1, budget), "one full launch, cut at the budget"


@pytest.mark.usefixtures("any_rule")
@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("shift", [16, 8, 32])
def test_flag_checks_on_the_queue_give_the_chunked_answers(monkeypatch, mode, shift):
    """`check_sets` without assignments or sat counts runs on the queue: the same conflict flags
    as the chunked check and, on every set that does not conflict, the same implied count. The
    sets have widths 0 to 5, repeated literals and l / ~l pairs."""
    rng = random.Random(31)
    nv = 24
    clauses = random_cnf(rng, nv, 70, kmin=2, kmax=4)
    sets = []
    for _ in range(300):
        s = [v if rng.random() < 0.5 else -v
             for v in rng.sample(range(1, nv + 1), rng.randint(0, 4))]
        if s and rng.random() < 0.2:
            s.append(s[0])
        elif s and rng.random() < 0.2:
            s.append(-s[0])
        sets.append(s)
    lits, offsets = _flat(sets)
    f = _core.Formula.from_clauses(nv, clauses)
    kw = dict(mode=mode, force_shift=shift)
    queued = _engine(monkeypatch, f, True, **kw)
    if queued.flush_conflict:
        pytest.skip("precondition: this seed's formula must not be UNSAT at the root")
    chunked = _engine(monkeypatch, f, False, **kw)

    cq, pq, _, _ = queued.check_sets(lits, offsets, chunk=5)
    cc, pc, _, _ = chunked.check_sets(lits, offsets, chunk=5)
    np.testing.assert_array_equal(cq, cc)
    ok = ~cc
    assert ok.sum() > 50 and cc.sum() > 5, "precondition: both outcomes must occur"
    np.testing.assert_array_equal(pq[ok], pc[ok])
    assert queued.queue_stats() == (queued.queue_stats()[0], len(sets))
    assert queued.queue_stats()[0] > 0, "the flags-only check did not run on the queue"
    assert chunked.queue_stats() == (0, 0), "GPAP_QUEUE=0 must not launch the queue"
    _assert_rows_at_baseline(queued, f, (mode, shift), **kw)


def test_a_check_that_reads_state_stays_on_chunks(monkeypatch):
    """A queued row is back at the baseline when its job ends, so a check that returns
    assignments or sat counts cannot run on the queue: it keeps its own row per set."""
    f = _core.Formula.from_clauses(8, [[-1, 2], [-2, 3], [3, 4], [-3, -5, 6]])
    eng = _engine(monkeypatch, f, True)
    lits, offsets = _flat([[1], [5], [-3, 1]])
    _, _, assign, _ = eng.check_sets(lits, offsets, assignments=True)
    assert assign[0, lit_idx(3)] == 1, "the assignment of set 0 must hold its implications"
    _, _, _, sat = eng.check_sets(lits, offsets, sat_count=True)
    assert sat is not None and sat.shape == (3, 4)
    assert eng.queue_stats() == (0, 0)


@pytest.mark.usefixtures("either_rule")
@pytest.mark.parametrize("k,budget", [(1, None), (2, None), (2, 37), (3, 101)])
def test_combination_sweeps_agree_with_and_without_a_budget(monkeypatch, k, budget):
    """Queue and chunks enumerate and report alike: the same conflicting tuples in the same
    order, the same probed count under a work budget, the same `exhausted`."""
    rng = random.Random(7)
    nv = 16
    clauses = random_cnf(rng, nv, 44, kmin=2, kmax=4)
    f = _core.Formula.from_clauses(nv, clauses)
    kw = {} if budget is None else {"max_tuples": budget}
    out = []
    for queue in (True, False):
        eng = _engine(monkeypatch, f, queue)
        if eng.flush_conflict:
            pytest.skip("precondition: this seed's formula must not be UNSAT at the root")
        with eng.probe_combinations(None, k, batch=3, **kw) as sweep:
            st = sweep.stats
            out.append((sweep.conflicts().tolist(), int(st.total), int(st.probed),
                        int(st.exhausted), int(st.stop)))
        assert (eng.queue_stats()[0] > 0) == queue
    assert out[0] == out[1]
    assert out[0][2] == (budget if budget is not None else out[0][1])
    assert k == 1 or budget is not None or len(out[0][0]) > 0, \
        "precondition: the full pair sweep must yield real conflicts"


def test_an_expired_deadline_stops_the_queued_sweep_before_its_first_launch(monkeypatch):
    """`seconds` is checked before each launch, as it is before each chunk."""
    f = _core.Formula.from_clauses(8, UNIT_CLAUSES)
    eng = _engine(monkeypatch, f, True)
    with eng.probe_combinations(None, 2, seconds=1e-9) as sweep:
        assert int(sweep.stats.probed) == 0 and int(sweep.stats.exhausted) == 0
        assert _core.PROBE_STOP[int(sweep.stats.stop)] == "deadline"
    assert eng.queue_stats() == (0, 0)


@pytest.mark.usefixtures("either_rule")
def test_the_engine_stays_exact_around_queued_sweeps(monkeypatch):
    """What the miner does to one engine: sweeps on a shrinking and a growing row count, a
    proven unit folded into the baseline, and a plain launch in between. Every sweep agrees with
    a chunked twin put through the same steps, and the rows end at the moved baseline."""
    f = _core.Formula.from_clauses(8, UNIT_CLAUSES)
    eng = _engine(monkeypatch, f, True)
    twin = _engine(monkeypatch, f, False)

    def sweep(e, k, batch):
        with e.probe_combinations(None, k, batch=batch) as s:
            return s.conflicts().tolist()

    for k, batch in ((1, 7), (2, 3), (2, 9)):
        assert sweep(eng, k, batch) == sweep(twin, k, batch), (k, batch)
    assert [1] in sweep(eng, 1, 5), "precondition: literal 1 must fail alone"

    d = np.array([[lit_idx(3)], [lit_idx(-4)], [lit_idx(8)]], dtype=np.int32)
    for e in (eng, twin):
        e.reset(3)
        e.apply(d)                                   # a plain launch dirties rows the queue used
    np.testing.assert_array_equal(eng.flags()[1], twin.flags()[1])
    np.testing.assert_array_equal(eng.num_propagated(), twin.num_propagated())
    # A queued sweep straight after the plain launch: it must find those rows dirty and rebuild
    # them, bitmap included, before any job runs on them.
    assert sweep(eng, 2, 3) == sweep(twin, 2, 3), "after a plain launch"
    _assert_rows_at_baseline(eng, f, "after a plain launch")

    for e in (eng, twin):
        e.assume_units(np.array([-1], dtype=np.int32))   # the baseline moves
    for k, batch in ((1, 4), (2, 6)):
        assert sweep(eng, k, batch) == sweep(twin, k, batch), ("after the unit", k, batch)
    rows = eng.K
    twin.reset(rows)
    assert (eng.packed_rows(np.arange(rows)) == twin.packed_rows(np.arange(rows))).all()
    assert (eng.rows_assignment(np.arange(rows)) == twin.rows_assignment(np.arange(rows))).all()
    assert eng.queue_stats()[0] >= 6 and twin.queue_stats() == (0, 0)


#: Two independent blocks of a 640-variable formula (40 bitmap words a row): UNIT_CLAUSES on
#: variables 1 to 8, and block 2 — a chain on 601 to 608, and 800 all-positive (so satisfiable)
#: three-literal clauses on 609 to 638. A sweep over block 1 assigns at most 16 literals a job,
#: fewer than the row's bitmap words, and does less occurrence work than an eighth of its 805
#: packed words, so each job puts back only the words it touched (past either bound it rewrites
#: the whole row): whatever an earlier launch left in block 2's words is still there afterwards.
B2 = 600
TWO_BLOCKS = (UNIT_CLAUSES
              + [[-(B2 + 1), B2 + 2], [-(B2 + 2), B2 + 3], [-(B2 + 3), B2 + 4],
                 [B2 + 5, B2 + 6, B2 + 7], [-(B2 + 5), B2 + 8]]
              + [list(c) for c in itertools.islice(
                  itertools.combinations(range(B2 + 9, B2 + 39), 3), 800)])
TWO_BLOCKS_NV = 640
BLOCK1 = np.array([s * v for v in range(1, 9) for s in (1, -1)], dtype=np.int32)
BLOCK2_BITS = slice(2 * B2, 2 * (B2 + 8))


def _sweep_conflicts(eng, k, batch):
    """A width-k sweep over block 1, `batch` rows."""
    with eng.probe_combinations(BLOCK1, k, batch=batch) as s:
        return s.conflicts().tolist()


@pytest.mark.cuda_only
def test_a_sweep_after_a_trajectory_rebuilds_its_rows(monkeypatch):
    """A trajectory (the sampler's launch) assigns rows and keeps no record to restore them
    from, so it drops the packed claim. A queued sweep on the same engine afterwards must then
    rebuild every row it uses, packed words and bitmap: the conflicts of a chunked twin, and
    every row back at the baseline, also in the word the sweep never writes."""
    f = _core.Formula.from_clauses(TWO_BLOCKS_NV, TWO_BLOCKS)
    eng = _engine(monkeypatch, f, True)
    twin = _engine(monkeypatch, f, False)
    assert _sweep_conflicts(eng, 2, 4) == _sweep_conflicts(twin, 2, 4)   # raises the claim
    launches = eng.queue_stats()[0]

    eng.reset(8)
    clean_bitmap = eng.rows_assignment(np.arange(4))[:, BLOCK2_BITS]
    clean_packed = eng.packed_rows(np.arange(4))
    eng.trajectory(np.arange(TWO_BLOCKS_NV, dtype=np.int32), n_support=TWO_BLOCKS_NV, B=1, seed=7)
    assert (eng.rows_assignment(np.arange(4))[:, BLOCK2_BITS] != clean_bitmap).any(), \
        "precondition: the trajectory must assign block 2 in the rows the sweep takes"
    assert (eng.packed_rows(np.arange(4)) != clean_packed).sum() > 100, \
        "precondition: the trajectory must move packed words, block 2's among them"

    assert _sweep_conflicts(eng, 2, 4) == _sweep_conflicts(twin, 2, 4), "after a trajectory"
    assert eng.queue_stats()[0] > launches, "the sweep after the trajectory did not queue"
    _assert_rows_at_baseline(eng, f, "after a trajectory")


def test_a_sweep_after_a_clean_launch_rebuilds_the_bitmap(monkeypatch):
    """A CLEAN launch puts the packed words back but leaves each row's bitmap at its fixpoint,
    so it keeps the packed claim, which says nothing of the bitmap. A queued sweep straight
    after it copies the bitmap all the same, as every queued call does at its start: the
    conflicts of a chunked twin, and every row back at the baseline, also in the word the sweep
    never writes."""
    f = _core.Formula.from_clauses(TWO_BLOCKS_NV, TWO_BLOCKS)
    eng = _engine(monkeypatch, f, True)
    twin = _engine(monkeypatch, f, False)
    assert _sweep_conflicts(eng, 2, 4) == _sweep_conflicts(twin, 2, 4)
    launches = eng.queue_stats()[0]

    eng.reset(4)
    clean_bitmap = eng.rows_assignment(np.arange(4))[:, BLOCK2_BITS]
    d = np.array([[lit_idx(B2 + 1)], [lit_idx(-(B2 + 4))], [lit_idx(B2 + 5)], [lit_idx(B2 + 3)]],
                 dtype=np.int32)
    eng.apply_clean(d)
    assert (eng.rows_assignment(np.arange(4))[:, BLOCK2_BITS] != clean_bitmap).any(), \
        "precondition: the CLEAN launch must leave block 2 assigned in the rows the sweep takes"

    assert _sweep_conflicts(eng, 2, 4) == _sweep_conflicts(twin, 2, 4), "after a CLEAN launch"
    assert eng.queue_stats()[0] > launches, "the sweep after the CLEAN launch did not queue"
    _assert_rows_at_baseline(eng, f, "after a CLEAN launch")


@pytest.mark.usefixtures("either_rule")
@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_a_deep_job_takes_the_streaming_restores(monkeypatch, mode):
    """A job that assigns every variable is past both restores' thresholds (more occurrence
    work than M/8, more trail entries than bitmap words), so its row is rewritten whole. That
    arm must leave the baseline too, with shallow jobs before and after it on the same row."""
    nv = 400
    z = nv + 1
    clauses = [[-(v), v + 1, z] for v in range(1, nv)] + [[-z]]   # 1 => 2 => ... => nv
    f = _core.Formula.from_clauses(z, clauses)
    eng = _engine(monkeypatch, f, True, mode=mode)
    sets = [[nv], [1], [nv - 1], [1], [-nv], [1]] * 3
    lits, offsets = _flat(sets)
    conflict, implied, _, _ = eng.check_sets(lits, offsets, chunk=2)
    assert not conflict.any(), "chain probes conflict nothing"
    assert implied.tolist() == [0, nv - 1, 1, nv - 1, nv - 1, nv - 1] * 3
    assert eng.queue_stats()[0] > 0
    _assert_rows_at_baseline(eng, f, mode, mode=mode)


def test_gpap_queue_0_is_the_chunked_sweep(monkeypatch):
    """The switch gives the sweep as it ran before the queue: one tuple per row per launch, so
    a sweep of many chunks resets many times, and the queue never launches."""
    f = _core.Formula.from_clauses(8, UNIT_CLAUSES)
    eng = _engine(monkeypatch, f, False)
    with eng.probe_combinations(None, 2, batch=13) as sweep:
        probed = int(sweep.stats.probed)
    full, lite = eng.reset_stats()
    assert eng.queue_stats() == (0, 0)
    assert full + lite >= -(-probed // 13), "a chunked sweep resets once per chunk"


def test_gpap_clean_0_keeps_the_sweeps_in_chunks(monkeypatch):
    """A queued row restores itself with CLEAN mode's restore, so GPAP_CLEAN=0, the escape hatch
    from that restore, keeps every sweep in chunks on the plain kernel: the queue never launches
    and no reset is lite, which is how a silent fallback to it shows (mining's reset record)."""
    monkeypatch.setenv("GPAP_CLEAN", "0")
    f = _core.Formula.from_clauses(8, UNIT_CLAUSES)
    eng = _engine(monkeypatch, f, True)
    twin = _engine(monkeypatch, f, False)
    with eng.probe_combinations(None, 2, batch=4) as sweep:
        got = sweep.conflicts().tolist()
    with twin.probe_combinations(None, 2, batch=4) as sweep:
        assert got == sweep.conflicts().tolist()
    lits, offsets = _flat([[1], [2, -3], [4], [-5, 6]] * 10)
    eng.check_sets(lits, offsets, chunk=4)
    assert eng.queue_stats() == (0, 0)
    assert eng.reset_stats()[1] == 0


@pytest.mark.parametrize("pin,set_mode,want", [
    (None, None, "wave"), ("scalar", None, "scalar"), (None, "scalar", "scalar")])
def test_the_queue_runs_wave_unless_a_kernel_is_pinned(monkeypatch, pin, set_mode, want):
    """The queue's rows are the warps the device runs at once, and a WAVE row is one warp on
    both backends, so the queue runs WAVE on every formula, also on one so small that a chunk of
    it runs SCALAR. A pin wins: $GPAP_KERNEL, or set_mode(). After the call the engine is as
    after a reset to its rows, so its own kernel is the one the pin or the dispatch rule gives
    for them, whatever the queue ran: WAVE on CUDA, where the queue's rows are at most the
    resident warps, and SCALAR on OpenCL, which cannot count them."""
    rng = random.Random(3)
    nv = 40
    f = _core.Formula.from_clauses(nv, random_cnf(rng, nv, 90, kmin=2, kmax=3))
    assert not _core.dispatch_wave(int(f.info.num_clauses), 1 << 18), \
        "precondition: a full-size chunk of this formula runs SCALAR"
    if pin:
        monkeypatch.setenv("GPAP_KERNEL", pin)
    else:
        monkeypatch.delenv("GPAP_KERNEL", raising=False)
    eng = _engine(monkeypatch, f, True)
    if eng.flush_conflict:
        pytest.skip("precondition: this seed's formula must not be UNSAT at the root")
    if set_mode:
        eng.set_mode(set_mode)
    with eng.probe_combinations(None, 1, batch=4):
        pass
    assert eng.queue_stats()[0] > 0
    assert eng.K == 4
    after = want if (pin or set_mode) else (
        "wave" if _core.dispatch_wave(int(f.info.num_clauses), eng.K) else "scalar")
    assert eng.mode == after, "the engine's kernel after the call: a reset to its rows'"
    assert eng.queue_mode() == want, "the kernel the queued launches ran"


def test_counters_count_the_queued_work(monkeypatch):
    """`counters()` reports the same decisions and the same implications for a queued sweep as
    for the chunked one, on a sweep where nothing conflicts (a conflicted set's counts are not
    specified)."""
    nv = 60
    clauses = [[-v, v + 1, nv + 1] for v in range(1, nv)] + [[-(nv + 1)]]
    f = _core.Formula.from_clauses(nv + 1, clauses)
    pool = np.arange(1, nv + 1, dtype=np.int32)          # positive literals: chains, no conflict
    got = []
    for queue in (True, False):
        eng = _engine(monkeypatch, f, queue)
        c0 = eng.counters()
        with eng.probe_combinations(pool, 1, batch=5) as sweep:
            assert len(sweep.conflicts()) == 0
        c1 = eng.counters()
        assert (eng.queue_stats()[0] > 0) == queue
        got.append((int(c1.decs - c0.decs), int(c1.props - c0.props)))
    assert got[0] == got[1]
    assert got[0][0] == nv and got[0][1] == nv + nv * (nv - 1) // 2


def test_mining_proves_the_same_clauses_on_the_queue(monkeypatch):
    """gpap.mining, the application on top of the sweeps, proves the same clauses whether they
    run on the queue or in chunks; and the probe it is built on does run on the queue."""
    from gpap.engine.probe import LiteralProbe
    from gpap.mining import mine_entailed
    from tests.support import DEV

    clauses = [[-1, 2], [-2, 3], [-1, -3, 4], [-4, 5], [1, 2, 3], [-5, -1, 3]]
    monkeypatch.setenv("GPAP_QUEUE", "1")
    on = mine_entailed(6, clauses, DEV, widths=(1, 2), drop="none")
    probe = LiteralProbe(6, clauses, DEV)
    with probe.engine.probe_combinations(None, 1, batch=3):   # more literals than rows
        pass
    assert probe.engine.queue_stats()[0] > 0, "the miner's engine did not run on the queue"
    monkeypatch.setenv("GPAP_QUEUE", "0")
    off = mine_entailed(6, clauses, DEV, widths=(1, 2), drop="none")
    assert sorted(map(tuple, on.clauses)) == sorted(map(tuple, off.clauses))
    assert len(on.clauses) > 0, "precondition: this formula must entail something"


def test_a_sweep_that_fits_the_rows_stays_a_chunk(monkeypatch):
    """With no more sets than rows, every row would take one set: that is a chunk, which does
    it with less bookkeeping, so the queue does not launch. One row fewer, and it does."""
    f = _core.Formula.from_clauses(8, UNIT_CLAUSES)
    eng = _engine(monkeypatch, f, True)
    t = np.array([[1], [2], [3], [-4], [5]], dtype=np.int32)
    with eng.probe_tuples(t, batch=5) as sweep:
        five = sweep.conflicts().tolist()
    assert eng.queue_stats() == (0, 0), "five sets on five rows must run as one chunk"
    with eng.probe_tuples(t, batch=4) as sweep:
        four = sweep.conflicts().tolist()
    assert eng.queue_stats()[1] == 5, "five sets on four rows must run on the queue"
    assert five == four == [[1]]


def test_without_a_budget_or_a_watchdog_a_call_launches_its_sets_at_once(monkeypatch):
    """Every queued launch pays for its slowest set once (issue 89), so where time does not
    matter a launch takes all the sets one launch may: five sets on four pinned rows are one
    launch, for a sweep and a check alike."""
    f = _core.Formula.from_clauses(8, UNIT_CLAUSES)
    eng = _engine(monkeypatch, f, True)
    t = np.array([[1], [2], [3], [-4], [5]], dtype=np.int32)
    with eng.probe_tuples(t, batch=4) as sweep:
        assert sweep.conflicts().tolist() == [[1]]
    assert eng.queue_stats() == (1, 5), "a sweep: five sets in one launch"
    lits, offsets = _flat(t.tolist())
    conflict, _, _, _ = eng.check_sets(lits, offsets, chunk=4)
    assert conflict.tolist() == [1, 0, 0, 0, 0]
    assert eng.queue_stats() == (2, 10), "a check: five sets in one launch"


def test_on_a_watchdog_gpu_a_pinned_first_launch_takes_one_set_per_row(monkeypatch):
    """On a device whose long kernels a watchdog kills, a queued call whose launches cannot stop
    themselves (no device clock, or $GPAP_QUEUE_CLOCK=0) takes in its first launch the sets a
    chunk would, so it is never longer than the chunk it replaces (a later one grows only
    while launches stay short). With the rows pinned a chunk is one set per row: five sets on
    four rows are two launches, four sets and then one, for a sweep and a check alike."""
    monkeypatch.setenv("GPAP_QUEUE_WATCHDOG", "1")
    monkeypatch.setenv("GPAP_QUEUE_CLOCK", "0")
    f = _core.Formula.from_clauses(8, UNIT_CLAUSES)
    eng = _engine(monkeypatch, f, True)
    t = np.array([[1], [2], [3], [-4], [5]], dtype=np.int32)
    with eng.probe_tuples(t, batch=4) as sweep:
        assert sweep.conflicts().tolist() == [[1]]
    assert eng.queue_stats() == (2, 5), "a sweep: four sets, then one"
    lits, offsets = _flat(t.tolist())
    conflict, _, _, _ = eng.check_sets(lits, offsets, chunk=4)
    assert conflict.tolist() == [1, 0, 0, 0, 0]
    assert eng.queue_stats() == (4, 10), "a check: four sets, then one"


def test_an_opencl_cpu_device_reports_no_watchdog(monkeypatch):
    """Only NVIDIA's OpenCL extension says whether a watchdog kills a device's long kernels. A
    GPU that cannot be asked is taken to have one, since it may drive a display; a device that
    is not a GPU has none. So on PoCL's CPU device (CI), with no override, a call without a
    budget launches its sets at once: five sets on four pinned rows are one launch. The engine
    assumes a watchdog until it asks, so this also shows that it asks the device when it opens
    it."""
    monkeypatch.delenv("GPAP_QUEUE_WATCHDOG", raising=False)
    f = _core.Formula.from_clauses(8, UNIT_CLAUSES)
    eng = _engine(monkeypatch, f, True)
    if eng.backend != "opencl" or not eng.device_name.startswith("cpu"):
        pytest.skip("needs an OpenCL CPU device (PoCL)")
    t = np.array([[1], [2], [3], [-4], [5]], dtype=np.int32)
    with eng.probe_tuples(t, batch=4) as sweep:
        assert sweep.conflicts().tolist() == [[1]]
    assert eng.queue_stats() == (1, 5)


@pytest.mark.parametrize("value", ["true", "yes", "on", "2", "1x", " 1"])
def test_a_malformed_watchdog_override_is_refused(monkeypatch, value):
    """$GPAP_QUEUE_WATCHDOG takes 0 or 1 and nothing else: a value read as "off" by mistake
    would give a display GPU full launches its watchdog kills, so any other value refuses the
    call, naming the variable, before anything on the engine changes: every probe sweep and
    flags-only check, also one that would run in chunks (no more sets than rows)."""
    f = _core.Formula.from_clauses(8, UNIT_CLAUSES)
    eng = _engine(monkeypatch, f, True)
    monkeypatch.setenv("GPAP_QUEUE_WATCHDOG", value)
    t = np.array([[1], [2], [3], [-4], [5]], dtype=np.int32)
    with pytest.raises(_core.GpapError, match="GPAP_QUEUE_WATCHDOG"):
        eng.probe_tuples(t, batch=4)
    with pytest.raises(_core.GpapError, match="GPAP_QUEUE_WATCHDOG"):
        eng.probe_tuples(t[:3], batch=4)
    assert eng.queue_stats() == (0, 0)
    monkeypatch.setenv("GPAP_QUEUE_WATCHDOG", "")    # empty: as if unset, the device decides
    with eng.probe_tuples(t, batch=4) as sweep:
        assert sweep.conflicts().tolist() == [[1]]


def test_with_a_budget_a_pinned_first_launch_takes_one_set_per_row(monkeypatch):
    """A sweep with a time budget whose launches cannot stop themselves ($GPAP_QUEUE_CLOCK=0)
    sizes them as on a watchdog device: the first takes a chunk's sets, one a pinned row, so five
    sets on four rows are four and then one."""
    monkeypatch.setenv("GPAP_QUEUE_CLOCK", "0")
    f = _core.Formula.from_clauses(8, UNIT_CLAUSES)
    eng = _engine(monkeypatch, f, True)
    t = np.array([[1], [2], [3], [-4], [5]], dtype=np.int32)
    with eng.probe_tuples(t, batch=4, seconds=1000.0) as sweep:
        assert sweep.conflicts().tolist() == [[1]]
    assert eng.queue_stats() == (2, 5), "four sets, then one"


def test_the_launch_buffers_leave_a_tiny_formula_its_rows(monkeypatch):
    """The queue's launch buffers come out of the memory budget in bytes, so a formula whose
    rows are a few bytes still gets every row the device runs at once (one per resident warp,
    or 4,096 where the library cannot count them), not one."""
    f = _core.Formula.from_clauses(8, UNIT_CLAUSES)
    eng = _engine(monkeypatch, f, True)
    rng = random.Random(5)
    sets = [[rng.choice((1, -1)) * rng.randint(2, 8)] for _ in range(20000)]
    lits, offsets = _flat(sets)
    eng.check_sets(lits, offsets)
    assert eng.queue_stats()[1] == len(sets)
    assert eng.K == (_core.resident_warps() or 4096)


def test_an_unpinned_first_launch_takes_a_whole_chunk(monkeypatch):
    """Where time matters (a watchdog here) and launches cannot stop themselves, the first
    launch takes a chunk's sets. Unpinned, a chunk is the memory batch, far more sets than the
    queue has rows on a small formula: a whole width-2 sweep is one launch, not one set per row
    and then more launches, each with its fixed cost."""
    monkeypatch.setenv("GPAP_QUEUE_WATCHDOG", "1")
    monkeypatch.setenv("GPAP_QUEUE_CLOCK", "0")
    rng = random.Random(11)
    nv = 90
    f = _core.Formula.from_clauses(nv, random_cnf(rng, nv, 120, kmin=3, kmax=3))
    eng = _engine(monkeypatch, f, True)
    if eng.flush_conflict:
        pytest.skip("precondition: this seed's formula must not be UNSAT at the root")
    with eng.probe_combinations(None, 2) as sweep:
        probed = int(sweep.stats.probed)
    launches, sets = eng.queue_stats()
    assert sets == probed > eng.K, "precondition: more sets than rows, all on the queue"
    assert launches == 1


# Built by the test against the internal header as it stands: no public path reaches the middle
# of a queued call, so the program holds one open and calls the engine from inside it.
_HELD_SRC = r"""
#include "gpap_internal.hpp"
#include <cstdio>
#include <limits>
static void report(const char *what, gpap_status st) {
    std::printf("%s|%d|%s\n", what, (int)st, st == GPAP_OK ? "" : gpap_last_error());
}
int main(int, char **argv) {
    gpap_formula *f = nullptr;
    gpap_engine *e = nullptr;
    if (gpap_formula_from_dimacs(argv[1], &f) != GPAP_OK) return 2;
    if (gpap_engine_create(f, nullptr, &e) != GPAP_OK) return 3;
    {
        gpap::QueuedCall q(e);
        report("begin", q.begin(4, 1 << 16, 1, 4));
        std::printf("engaged|%d|\n", q.engaged() ? 1 : 0);
        const int32_t dec[4] = {0, 2, 4, 6};
        const int32_t order[1] = {0};
        int32_t rounds = 0;
        report("reset", gpap_engine_reset(e, 4));
        report("apply", gpap_engine_apply(e, dec, 1));
        report("apply_clean", gpap_engine_apply_clean(e, dec, 1));
        report("trajectory", gpap_engine_trajectory(e, order, 1, 1, 1, 5, 0, &rounds));
        report("recache_flush", gpap_engine_recache_flush(e));
        report("set_mode", gpap_engine_set_mode(e, GPAP_MODE_SCALAR));
        gpap::QueuedCall nested(e);
        report("nested_begin", nested.begin(4, 1 << 16, 1, 4));
        const int32_t jobs[2] = {0, 2};
        int8_t conflict[2];
        int32_t implied[2];
        int64_t done = 0;
        report("launch", q.launch(jobs, 2, 1, conflict, implied,
                                  std::numeric_limits<double>::infinity(), &done));
    }
    report("reset_after", gpap_engine_reset(e, 4));
    gpap_engine_free(e);
    gpap_formula_free(f);
}
"""

_REFUSED_WHILE_HELD = ["reset", "apply", "apply_clean", "trajectory", "recache_flush",
                       "set_mode", "nested_begin"]


def _run_internal_program(tmp_path, name, src):
    """Compile `src` against the internal header and the library Python loads, run it on a small
    satisfiable formula, and return its `name|status|message` lines as {name: (status, msg)}."""
    import os
    import shlex
    import shutil
    import subprocess
    from pathlib import Path

    cxx = shlex.split(os.environ["CXX"]) if os.environ.get("CXX") else (
        [c] if (c := shutil.which("c++") or shutil.which("g++")) else None)
    if not cxx:
        pytest.skip("no C++ compiler")
    lib = next((c for c in _core._candidates() if c.exists()), None)   # the one Python loads
    if lib is None:
        pytest.skip("libgpap not built (scripts/build_core.sh)")
    root = Path(__file__).parents[2]
    (tmp_path / f"{name}.cpp").write_text(src)
    exe = tmp_path / name
    r = subprocess.run([*cxx, "-std=c++17", "-O1", f"-I{root / 'cpp/include'}",
                        f"-I{root / 'cpp/src'}", str(tmp_path / f"{name}.cpp"), "-o", str(exe),
                        str(lib), f"-Wl,-rpath,{lib.parent}"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    rng = random.Random(3)
    nv = 40
    clauses = random_cnf(rng, nv, 120, kmin=2, kmax=4)
    cnf = tmp_path / "f.cnf"
    cnf.write_text(f"p cnf {nv} {len(clauses)}\n" +
                   "".join(" ".join(map(str, c)) + " 0\n" for c in clauses))
    out = subprocess.run([str(exe), str(cnf)], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    return {n: (int(st), msg) for n, st, msg in
            (line.split("|", 2) for line in out.stdout.splitlines())}


def test_a_queued_call_refuses_every_other_engine_call_until_it_ends(tmp_path):
    """While a queued call holds the rows, the engine calls that would change them or the kernel
    (reset, both applies, a trajectory, recache_flush, set_mode, a second queued call) are
    refused, each naming itself, instead of silently breaking the baseline its launches
    restore to. The call's own launch still runs, and the engine takes calls again once the
    call ends."""
    got = _run_internal_program(tmp_path, "held", _HELD_SRC)
    assert got["begin"][0] == 0 and got["engaged"][0] == 1, ("precondition: the call engaged", got)
    served = {n: got[n] for n in _REFUSED_WHILE_HELD
              if got[n][0] == 0 or "queued call" not in got[n][1]}
    assert not served, ("served while a queued call held the rows", served)
    assert got["launch"][0] == 0, got["launch"]
    assert got["reset_after"][0] == 0, got["reset_after"]


_GROWTH_SRC = r"""
#include "gpap_internal.hpp"
#include <cstdio>
#include <limits>
int main(int, char **argv) {
    gpap_formula *f = nullptr;
    gpap_engine *e = nullptr;
    if (gpap_formula_from_dimacs(argv[1], &f) != GPAP_OK) return 2;
    if (gpap_engine_create(f, nullptr, &e) != GPAP_OK) return 3;
    {
        gpap::QueuedCall q(e);
        const gpap_status st = q.begin(4, 1 << 16, 1, 4);
        std::printf("engaged|%d|\n", st == GPAP_OK && q.engaged() ? 1 : 0);
        const double far = 1e300, none = std::numeric_limits<double>::infinity();
        std::printf("first|%lld|\n", (long long)q.next_block(far));
        std::printf("first_none|%lld|\n", (long long)q.next_block(none));
        const int32_t jobs[2] = {0, 2};
        int8_t conflict[2];
        int32_t implied[2];
        int64_t done = 0;
        std::printf("launch|%d|\n", (int)q.launch(jobs, 2, 1, conflict, implied, far, &done));
        std::printf("ran|%lld|\n", (long long)q.work().last);
        std::printf("timed|%d|\n", q.work().last_s > 0.0 ? 1 : 0);
        std::printf("second|%lld|\n", (long long)q.next_block(far));
        std::printf("second_none|%lld|\n", (long long)q.next_block(none));
    }
    gpap_engine_free(e);
    gpap_formula_free(f);
}
"""


def test_a_block_grows_from_the_launch_that_ran(tmp_path, monkeypatch):
    """Under a deadline, however far, a call whose launches cannot stop themselves
    ($GPAP_QUEUE_CLOCK=0, or a device without a clock) grows its blocks by the clock's rule,
    which judges the launch that ran: when a caller
    launches fewer sets than the block (cut where its matrix would pass kQueueMaxLits), the next
    block is eight times what ran, not eight times a block that never ran, so a check whose cut
    blocks reach narrow sets does not jump to a launch many times longer than any it timed. The
    rule is handed the launch's sets and its seconds: an untimed launch would let blocks grow
    however long launches took. With no deadline (infinity, the only value that means none)
    every block is the cap, before and after a launch."""
    monkeypatch.setenv("GPAP_QUEUE_CLOCK", "0")
    got = _run_internal_program(tmp_path, "growth", _GROWTH_SRC)
    assert got["engaged"][0] == 1, ("precondition: the call engaged", got)
    assert got["first"][0] == 4 and got["launch"][0] == 0, got
    assert got["ran"][0] == 2 and got["timed"][0] == 1, ("the rule sees the launch", got)
    assert got["second"][0] == 16, got
    assert got["first_none"][0] == got["second_none"][0] == 1 << 20, got


# Three queued calls on one engine, its driver table swapped for a copy whose kernel_timeout
# counts the times it is asked.
_WATCHDOG_ASKED_SRC = r"""
#include "gpap_internal.hpp"
#include <cstdio>
static int g_asked = 0;
static const gpap::GpuDriver *g_real = nullptr;
static bool counted(int device) { ++g_asked; return g_real->kernel_timeout(device); }
int main(int, char **argv) {
    gpap_formula *f = nullptr;
    gpap_engine *e = nullptr;
    if (gpap_formula_from_dimacs(argv[1], &f) != GPAP_OK) return 2;
    if (gpap_engine_create(f, nullptr, &e) != GPAP_OK) return 3;
    g_real = e->dev->driver;
    static gpap::GpuDriver counting = *g_real;
    counting.kernel_timeout = counted;
    e->dev->driver = &counting;
    int engaged = 0;
    for (int k = 0; k < 3; ++k) {
        gpap::QueuedCall q(e);
        engaged += q.begin(4, 1 << 16, 1, 4) == GPAP_OK && q.engaged();
    }
    std::printf("engaged|%d|\n", engaged);
    std::printf("asked|%d|\n", g_asked);
    e->dev->driver = g_real;
    gpap_engine_free(e);
    gpap_formula_free(f);
}
"""


def test_the_device_is_asked_for_its_watchdog_once(tmp_path, monkeypatch):
    """Whether a device's watchdog kills long kernels is asked of its driver once, when the
    engine opens it, not by every queued call: the query is a driver call that is not cached,
    which a short call feels (PROBE_QUEUE_FINDINGS.md §13). Three queued calls after the engine
    is open ask nothing; that opening it asks is
    test_an_opencl_cpu_device_reports_no_watchdog's."""
    monkeypatch.delenv("GPAP_QUEUE_WATCHDOG", raising=False)
    got = _run_internal_program(tmp_path, "asked", _WATCHDOG_ASKED_SRC)
    assert got["engaged"][0] == 3, ("precondition: every call engaged", got)
    assert got["asked"][0] == 0, got


def test_the_python_checker_leaves_the_queue_rows_to_the_core(monkeypatch):
    """`AssumptionChecker.check_assumptions` pins no rows, as the C++ face's call does not: the
    core sizes the queue's rows for a flags-only call and the chunks for one that reads row
    state. The face's chunk size is shrunk to 4 here, so a pin from the face would show."""
    from gpap.engine.checker import AssumptionChecker

    monkeypatch.setenv("GPAP_QUEUE", "1")
    rng = random.Random(5)
    nv = 60
    ck = AssumptionChecker.from_clauses(nv, random_cnf(rng, nv, 150, kmin=2, kmax=4))
    monkeypatch.setattr(AssumptionChecker, "chunk_size", lambda self, n, m=1: 4)
    sets = [[v if rng.random() < 0.5 else -v for v in rng.sample(range(1, nv + 1), 3)]
            for _ in range(20000)]
    ck.check_assumptions(sets)
    core = ck.engine._core
    if core.flush_conflict:
        pytest.skip("precondition: this seed's formula must not be UNSAT at the root")
    assert core.queue_stats()[1] == len(sets), "precondition: the call ran on the queue"
    assert core.K == (_core.resident_warps() or 4096)
    ck.check_assumptions(sets[:10], assignments=True)
    assert core.K == 10     # one chunk the core sized; the face's 4 would end on a chunk of 2


# ---------------------------------------------------------------- launches that stop themselves

def test_a_slice_of_zero_runs_one_set_a_launch(monkeypatch):
    """Under a watchdog a launch that can stop runs for a slice, and the next one resumes it. A
    slice of 0 is a deadline already past at every launch, so each launch finishes exactly one
    set, the first, which one row alone may take, and the call resumes until every set ran:
    five sets on four rows are five launches, for a sweep and a check alike, with the answers
    of one launch."""
    _stopping(monkeypatch, watchdog="1", slice_s="0")
    f = _core.Formula.from_clauses(8, UNIT_CLAUSES)
    eng = _engine(monkeypatch, f, True)

    def sweep():
        with eng.probe_tuples(FIVE, batch=4) as s:
            return s.conflicts().tolist(), int(s.stats.probed)
    assert _or_skip_without_a_clock(eng, sweep) == ([[1]], 5)
    assert eng.queue_stats() == (5, 5), "a sweep: one set a launch"
    lits, offsets = _flat(FIVE.tolist())
    conflict, implied, _, _ = eng.check_sets(lits, offsets, chunk=4)
    assert eng.queue_stats() == (10, 10), "a check: one set a launch"
    monkeypatch.setenv("GPAP_QUEUE_CLOCK", "0")     # the same check on the clock's rule: 4 sets, 1
    want_c, want_i, _, _ = eng.check_sets(lits, offsets, chunk=4)
    assert conflict.tolist() == want_c.tolist() == [1, 0, 0, 0, 0]
    assert implied[1:].tolist() == want_i[1:].tolist()


def test_a_call_that_can_stop_takes_the_whole_block(monkeypatch):
    """Where launches stop themselves, neither a watchdog nor a budget sizes a launch: five sets
    on four pinned rows are one launch under a watchdog, whose slice is far longer than the
    call (set long, so a cold kernel cache's first compile cannot end it), and one under a
    budget the call never nears."""
    _stopping(monkeypatch, watchdog="1", slice_s="1000")
    f = _core.Formula.from_clauses(8, UNIT_CLAUSES)
    eng = _engine(monkeypatch, f, True)

    def sweep(**kw):
        with eng.probe_tuples(FIVE, batch=4, **kw) as s:
            return s.conflicts().tolist()
    assert _or_skip_without_a_clock(eng, sweep) == [[1]]
    assert eng.queue_stats() == (1, 5), "under a watchdog: one launch"
    monkeypatch.setenv("GPAP_QUEUE_WATCHDOG", "0")
    assert sweep(seconds=1000.0) == [[1]]
    assert eng.queue_stats() == (2, 10), "under a budget: one launch"


def test_a_slice_resumes_and_a_far_budget_waits(monkeypatch):
    """Under a watchdog and a budget, a launch stops at the earlier of the two deadlines, and the
    one it wrote decides what follows: a slice's stop is resumed, a budget's ends the call. With
    a slice of 0 and a budget far off, every set runs, one a launch, and the sweep is
    complete."""
    _stopping(monkeypatch, watchdog="1", slice_s="0")
    f = _core.Formula.from_clauses(8, UNIT_CLAUSES)
    eng = _engine(monkeypatch, f, True)

    def sweep():
        with eng.probe_tuples(FIVE, batch=4, seconds=1000.0) as s:
            return (s.conflicts().tolist(), int(s.stats.probed),
                    _core.PROBE_STOP[int(s.stats.stop)], bool(s.stats.exhausted))
    assert _or_skip_without_a_clock(eng, sweep) == ([[1]], 5, "", True)
    assert eng.queue_stats() == (5, 5)


@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("shift", [0, 32])
def test_the_builds_that_stop_answer_as_the_plain_builds(monkeypatch, shift, mode):
    """A launch with a deadline runs the queued kernels built to stop (bcp.py, _claim), one with
    none the plain builds. Under a deadline the call never nears, the builds that stop probe
    every tuple with the plain builds' answers, with either kernel, on the formula's own split
    and on the int64 word."""
    _stopping(monkeypatch)
    monkeypatch.delenv("GPAP_SHIFT", raising=False)
    rng = random.Random(23)
    nv = 60
    f = _core.Formula.from_clauses(nv, random_cnf(rng, nv, 240, kmin=3, kmax=4))
    eng = _engine(monkeypatch, f, True, mode=mode, force_shift=shift)
    t = _tuples(rng, nv, 3000, 2)

    def sweep(**kw):
        with eng.probe_tuples(t, batch=64, **kw) as s:
            return sorted(map(tuple, s.conflicts().tolist())), int(s.stats.probed)
    plain = _or_skip_without_a_clock(eng, sweep)
    assert plain[1] == len(t) and len(plain[0]) > 0, "no tuple conflicted: this proves little"
    assert sweep(seconds=1000.0) == plain


def test_a_budget_too_large_for_the_clock_is_no_deadline(monkeypatch):
    """A budget whose deadline in device ticks would pass 64 bits maps to one the clock never
    reaches: every set runs, in one launch, with the answers."""
    _stopping(monkeypatch)
    f = _core.Formula.from_clauses(8, UNIT_CLAUSES)
    eng = _engine(monkeypatch, f, True)

    def sweep():
        with eng.probe_tuples(FIVE, batch=4, seconds=1e300) as s:
            return s.conflicts().tolist(), int(s.stats.probed)
    assert _or_skip_without_a_clock(eng, sweep) == ([[1]], 5)
    assert eng.queue_stats() == (1, 5)


def _chain(n):
    """x1 -> x2 -> ... -> xn: a set with x_i propagates the rest of the chain, a link at a time,
    so a set takes long however wide the device."""
    return [[-i, i + 1] for i in range(1, n)]


def _timed_chain(monkeypatch, n_vars, rows):
    """An engine on _chain(n_vars), its kernels warm, with `tuples(n)`, x_a with x_n (no
    conflict) or with -x_n (a conflict) alternately, `sweep(t, **kw)`, the conflicts, the sets
    probed and the stop of a sweep on `rows` pinned rows, and `per_set`, the time of one set a
    row, every row at once, timed here, so a test sized from it holds on a fast GPU and on a CPU
    alike. Skips where launches cannot stop; time it with a slice longer than the sweep."""
    import time
    eng = _engine(monkeypatch, _core.Formula.from_clauses(n_vars, _chain(n_vars)), True)

    def tuples(n):
        j = np.arange(n)
        return np.stack([1 + j % 7, np.where(j % 2 == 1, n_vars, -n_vars)], axis=1).astype(
            np.int32)

    def sweep(t, **kw):
        with eng.probe_tuples(t, batch=rows, **kw) as s:
            return (s.conflicts().tolist(), int(s.stats.probed),
                    _core.PROBE_STOP[int(s.stats.stop)])
    _or_skip_without_a_clock(eng, lambda: sweep(tuples(4 * rows)))   # warm the kernels
    t0 = time.perf_counter()
    sweep(tuples(4 * rows))
    return eng, tuples, sweep, (time.perf_counter() - t0) / 4


@pytest.mark.parametrize("watchdog", ["0", "1"])
def test_a_budget_stops_the_launch_it_falls_in(monkeypatch, watchdog):
    """A budget that runs out inside a launch stops it there: no row takes a set past the
    deadline, the launch returns the sets it finished, a prefix, and the sweep ends on its
    deadline, with that prefix's conflicts exactly, in one launch, within a few sets' time of
    its budget, where the whole sweep would take ten budgets. Under a watchdog whose slice is
    longer than the budget, the budget's deadline is the one the launch stops at, and it ends
    the call."""
    import time
    _stopping(monkeypatch, watchdog=watchdog, slice_s="1000")
    n_vars, rows = 20000, 16
    eng, tuples, sweep, per_set = _timed_chain(monkeypatch, n_vars, rows)
    budget = max(0.2, 20 * per_set)
    n = min((1 << 20) - 1, int(10 * rows * budget / per_set))
    t = tuples(n)
    launches = eng.queue_stats()[0]
    t0 = time.perf_counter()
    got, probed, stop = sweep(t, seconds=budget)
    wall = time.perf_counter() - t0
    assert stop == "deadline" and 1 <= probed < n, (stop, probed, n)
    assert eng.queue_stats()[0] == launches + 1, "the deadline stopped the call's one launch"
    head = t[:probed]
    assert got == head[head[:, 1] == -n_vars].tolist()
    assert wall < budget + 4 * per_set + 0.25, (wall, budget, per_set)


def test_a_watchdogs_slice_bounds_each_launch_and_the_next_resumes_it(monkeypatch):
    """On a watchdog device a launch stops at its slice, and the next resumes it from the sets
    that finished, so no launch runs much past its slice however long the call: a sweep of
    eight sets a row, with no budget and a slice of two sets' time, runs in several launches,
    each within its slice and a set, to the end, with the answers of one launch."""
    import time
    _stopping(monkeypatch, watchdog="1", slice_s="1000")
    n_vars, rows = 20000, 16
    eng, tuples, sweep, per_set = _timed_chain(monkeypatch, n_vars, rows)
    t = tuples(8 * rows)
    want = sweep(t)
    slice_s = 2 * per_set
    monkeypatch.setenv("GPAP_QUEUE_SLICE", repr(slice_s))
    launches = eng.queue_stats()[0]
    t0 = time.perf_counter()
    got = sweep(t)
    wall = time.perf_counter() - t0
    ran = eng.queue_stats()[0] - launches
    assert got == want and want[1:] == (len(t), ""), (got[1:], want[1:])
    assert 2 <= ran < len(t), ran
    assert wall < ran * (slice_s + per_set) + 0.25, (wall, ran, slice_s, per_set)


def test_a_slice_that_ends_past_the_budget_ends_the_call(monkeypatch):
    """Under a watchdog a launch that stopped at its slice is resumed, unless the caller's
    budget ran out meanwhile: the call then ends with the sets that finished, with no launch
    after it, which would have to run one set past the budget. A slice of 0 makes every launch
    one set, the first, which one row alone takes, however the device schedules its rows. Under
    a budget of half a set the first launch is a slice's and ends past the budget: the sweep
    stops on its deadline with that one set and its conflicts, in that one launch."""
    import time
    _stopping(monkeypatch, watchdog="1", slice_s="1000")
    n_vars, rows = 100000, 16
    eng, tuples, sweep, _ = _timed_chain(monkeypatch, n_vars, rows)
    monkeypatch.setenv("GPAP_QUEUE_SLICE", "0")
    t = tuples(4 * rows)
    one = float("inf")
    for _ in range(2):                  # a launch of one set, timed: the faster of two calls
        launches = eng.queue_stats()[0]
        t0 = time.perf_counter()
        sweep(t[:rows + 1])
        one = min(one, (time.perf_counter() - t0) / (rows + 1))
        assert eng.queue_stats()[0] - launches == rows + 1, "a slice of 0: one set a launch"
    launches = eng.queue_stats()[0]
    got, probed, stop = sweep(t, seconds=0.5 * one)
    assert (stop, probed) == ("deadline", 1), (stop, probed, one)
    assert eng.queue_stats()[0] == launches + 1, "no launch after the budget ran out"
    head = t[:probed]
    assert got == head[head[:, 1] == -n_vars].tolist()


def test_a_budget_shorter_than_a_blocks_fill_leaves_its_launch_time(monkeypatch):
    """A call whose launches stop takes whole blocks, up to 2^24 literals, and the host fills a
    block's sets before it launches them, which takes tens of milliseconds for sets 16 wide. So
    the fill stops once half the time left has passed, and the launch runs in the other half:
    under a budget of 10 ms the sweep probes many sets, a prefix with its conflicts, where a
    fill to the end of the block would pass the deadline and leave its launch one set. The
    warm-up runs the timed sweep on the queue: a first queued call sets up its rows, which can
    take the whole budget. A stall of a few milliseconds (a busy host) can still leave a sweep
    a single set, or none, so the sweep has ten tries (issue 122); a fill to the end leaves
    every try one."""
    import time
    _stopping(monkeypatch)
    n_vars, k = 64, 16
    eng = _engine(monkeypatch, _core.Formula.from_clauses(n_vars, _chain(n_vars)), True)
    rng = np.random.default_rng(3)
    t = (rng.integers(1, n_vars + 1, (1 << 20, k))
         * rng.choice([-1, 1], (1 << 20, k))).astype(np.int32)

    def sweep(t, **kw):
        with eng.probe_tuples(t, **kw) as s:
            return (s.conflicts().tolist(), int(s.stats.probed),
                    _core.PROBE_STOP[int(s.stats.stop)])
    _or_skip_without_a_clock(eng, lambda: sweep(t, seconds=1.0))
    assert eng.queue_stats()[0] > 0, "the warm-up must run on the queue"
    tries = []
    for _ in range(10):
        t0 = time.perf_counter()
        got, probed, stop = sweep(t, seconds=0.01)
        wall = time.perf_counter() - t0
        assert stop == "deadline" and 0 <= probed < len(t), (stop, probed)
        assert wall < 0.01 + 0.25, wall
        tries.append(probed)
        if probed > 1:
            break
    assert probed > 1, f"every try left its launch one set: {tries}"
    assert got == sweep(t[:probed])[0], "the sets it probed are a prefix, with its conflicts"


@pytest.mark.parametrize("name, value",
                         [("GPAP_QUEUE_CLOCK", v) for v in ("true", "2", "1x", " 1")]
                         + [("GPAP_QUEUE_SLICE", v) for v in ("-1", "abc", "nan", "inf", "0.1s")])
def test_a_malformed_clock_or_slice_is_refused(monkeypatch, name, value):
    """$GPAP_QUEUE_CLOCK takes 0 or 1, and $GPAP_QUEUE_SLICE a finite number of seconds, at least
    0: any other value refuses the call, naming the variable, before anything on the engine
    changes, for a sweep on the queue and one that would run in chunks alike."""
    f = _core.Formula.from_clauses(8, UNIT_CLAUSES)
    eng = _engine(monkeypatch, f, True)
    monkeypatch.setenv(name, value)
    with pytest.raises(_core.GpapError, match=name):
        eng.probe_tuples(FIVE, batch=4)
    with pytest.raises(_core.GpapError, match=name):
        eng.probe_tuples(FIVE[:3], batch=4)
    assert eng.queue_stats() == (0, 0)


def test_an_engine_says_whether_its_launches_can_stop(monkeypatch):
    """`Engine.clock_hz` (gpap_engine_clock_hz) is the rate of the clock the engine's queued
    launches stop at: 1e9, the nanoseconds of `%globaltimer`, on every CUDA device and on
    NVIDIA's OpenCL driver, and 0 on any other device, PoCL's CPU device included, which gpap
    gives no clock (issue 100). A call that requires a clock agrees: refused exactly where the
    engine reports 0. Fails if a device listed in _must_stop loses its clock, or another device
    gains one."""
    eng = _engine(monkeypatch, _core.Formula.from_clauses(8, UNIT_CLAUSES), True)
    assert eng.clock_hz == (1e9 if _must_stop(eng) else 0.0), (eng.device_name, eng.clock_hz)
    monkeypatch.setenv("GPAP_QUEUE_CLOCK", "1")
    if eng.clock_hz > 0:
        with eng.probe_tuples(FIVE, batch=4) as sweep:
            assert sweep.conflicts().tolist() == [[1]]
    else:
        with pytest.raises(_core.GpapError, match="GPAP_QUEUE_CLOCK=1"):
            eng.probe_tuples(FIVE, batch=4)


# A device whose clock is the host's steady clock in nanoseconds, and whose N-th launch stalls
# before it reads it, as a busy host stalls a launch; or a clock that counts at the wrong rate.
_CLOCK_CHECK_SRC = r"""
#include "gpap_internal.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
using namespace gpap;
static int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
class FakeGpu final : public Gpu {
  public:
    int stall_at = -1, stall_ms = 0, launches = 0;
    bool stall_odd = false;                   /* stall every other launch: a busy GPU */
    double rate = 1.0;                        /* device ticks a host nanosecond */
    double stated = 1e9;                      /* the rate the plug states: nanoseconds */
    int64_t read = 0;
    double stated_clock_hz() const override { return stated; }
    const char *backend() const override { return "fake"; }
    const char *device_name() const override { return "fake"; }
    gpap_status make_current() override { return GPAP_OK; }
    gpap_status memory(GpuMemory *out) override { *out = GpuMemory{}; return GPAP_OK; }
    gpap_status alloc(size_t, GpuMem *out) override { *out = 1; return GPAP_OK; }
    void free(GpuMem) override {}
    gpap_status zero(GpuMem, size_t) override { return GPAP_OK; }
    gpap_status upload(GpuMem, const void *, size_t) override { return GPAP_OK; }
    gpap_status download(void *dst, GpuMem, size_t, size_t bytes) override {
        std::memcpy(dst, &read, bytes);
        return GPAP_OK;
    }
    gpap_status copy(GpuMem, GpuMem, size_t) override { return GPAP_OK; }
    gpap_status adopt(uintptr_t, GpuMem *) override { return GPAP_ERR_ARG; }
    bool has_kernel(const char *key) const override { return std::strcmp(key, "clock") == 0; }
    gpap_status run(const char *, int64_t, int64_t, std::initializer_list<GpuArg>) override {
        const int i = launches++;
        if (i == stall_at || (stall_odd && i % 2 == 1))
            std::this_thread::sleep_for(std::chrono::milliseconds(stall_ms));
        read = (int64_t)(rate * (double)now_ns());
        return GPAP_OK;
    }
};
int main(int, char **) {
    for (int stall_at = -1; stall_at <= 6; ++stall_at) {
        FakeGpu g;
        g.stall_at = stall_at;
        g.stall_ms = 15;
        std::printf("stall_%d|%d|\n", stall_at, (int)check_clock_hz(&g));
    }
    FakeGpu slow;
    slow.rate = 0.8;
    std::printf("slow|%d|\n", (int)check_clock_hz(&slow));
    FakeGpu stopped;
    stopped.rate = 0.0;
    std::printf("stopped|%d|\n", (int)check_clock_hz(&stopped));
    FakeGpu busy;
    busy.stall_odd = true;
    busy.stall_ms = 3;
    std::printf("busy|%d|\n", (int)check_clock_hz(&busy));
    FakeGpu busy_slow;
    busy_slow.stall_odd = true;
    busy_slow.stall_ms = 3;
    busy_slow.rate = 0.8;
    std::printf("busy_slow|%d|\n", (int)check_clock_hz(&busy_slow));
    FakeGpu unstated;                         /* a clock whose rate the plug does not state */
    unstated.stated = 0.0;
    const int hz_unstated = (int)check_clock_hz(&unstated);
    std::printf("unstated|%d|%d\n", hz_unstated, unstated.launches);
    /* One check per backend, device and process: a second engine on device 0 asks nothing of
     * its plug, whatever its clock does now; device 1, and device 0 of another backend, are
     * checked on their own. */
    static const GpuDriver a{"a", nullptr, nullptr, nullptr, nullptr};
    static const GpuDriver b{"b", nullptr, nullptr, nullptr, nullptr};
    FakeGpu first, again, dev1, other;
    again.rate = dev1.rate = other.rate = 0.0;
    const int hz_first = (int)device_clock_hz(&a, 0, &first);
    const int hz_again = (int)device_clock_hz(&a, 0, &again);
    const int hz_dev1 = (int)device_clock_hz(&a, 1, &dev1);
    const int hz_other = (int)device_clock_hz(&b, 0, &other);
    std::printf("first|%d|\n", hz_first);
    std::printf("again|%d|%d\n", hz_again, again.launches);
    std::printf("dev1|%d|%d\n", hz_dev1, dev1.launches > 0);
    std::printf("other|%d|%d\n", hz_other, other.launches > 0);
}
"""


def test_the_clock_check_survives_stalled_stamps(tmp_path):
    """The core checks a device's clock once per backend, device and process from stamps the
    host times (check_clock_hz, device_clock_hz), and a clock it rejects stops no launch for the
    rest of the process. A busy host or GPU can stall a launch before the device reads its
    clock: one stalled stamp, wherever it falls, and a stall on every other stamp (another
    process holding the GPU) must not cost the process a correct clock. A clock that counts at
    the wrong rate, or not at all, is still rejected, stalls or not, and one whose rate the plug
    does not state is none, unlaunched (issue 100). A second engine on a checked device reuses
    the answer; another device, or another backend's device of the same ordinal, is checked
    on its own."""
    got = _run_internal_program(tmp_path, "clock_check", _CLOCK_CHECK_SRC)
    stalled = {k: v[0] for k, v in got.items() if k.startswith("stall_")}
    assert stalled and all(v == 10 ** 9 for v in stalled.values()), stalled
    assert got["busy"][0] == 10 ** 9, got
    assert got["slow"][0] == 0 and got["stopped"][0] == 0 and got["busy_slow"][0] == 0, got
    assert got["unstated"] == (0, "0"), got["unstated"]
    assert got["first"][0] == 10 ** 9, got["first"]
    assert got["again"] == (10 ** 9, "0"), "a checked device is not checked again"
    assert got["dev1"] == (0, "1") and got["other"] == (0, "1"), (got["dev1"], got["other"])

