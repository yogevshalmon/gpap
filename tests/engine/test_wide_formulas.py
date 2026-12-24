"""Formulas past the sizes 0.5.0 took (8,388,607 variables, 255 literals a clause) run whole.

A CUDA grid takes at most 65,535 programs along y, and five support kernels tile their columns
there: the readout of chosen variables (`var_bits`, 256 columns a program), the byte-a-literal
assignment (`unpack_rows`, 1,024), the reset's broadcast of the baseline row (`bcast_rows`,
1,024 int32: 512 long clauses of the int64 word), and the two that write a changed formula's
lists and their bounds (`splice`, `occ_shift`, 1,024 int32). Each strides over its column blocks
(cpp/kernels/helpers.py), so the CUDA plug launches it on the cap. The first tests build a
formula just past one of those widths, propagate rows whose implications land past it with
both propagate kernels, and read them back: a launch the driver refuses fails a test, and so do
columns past the cap left unwritten, as a kernel that did not stride would leave them. The
OpenCL plug launches on one axis and must give the same answers. The rest take the largest
formula the builder takes, where 2N comes within a block of INT32_MAX; tuples wider than a
queued launch's job matrix; and a check on a formula too large for a 32-row readout slice beside
its rows. Slow: tens of millions of variables or clauses, up to a billion.
"""
from ctypes import POINTER, byref, c_int32, c_void_p

import numpy as np
import pytest

from gpap.engine import _core

from tests.support import decision_matrix

pytestmark = [pytest.mark.engine, pytest.mark.slow]

GRID_Y = 65_535          # programs a CUDA grid takes along y (gpu_cuda.cpp, kGridMaxY)
TOP = (2 ** 31 - 1 - 31) // 2       # kMaxVars (gpap_internal.hpp): the most variables built


def _across(nv: int, b: int):
    """Clauses whose implications land at both ends of [1, nv] and at b, the first variable past
    a cap: binaries, and long clauses whose sums hold the highest literals. Three rows: one that
    forces through every clause, one that forces nothing, one that conflicts at nv. Returns
    (clauses, sets, the variables TRUE in rows 0 and 1)."""
    assert 3 < b and b + 1 < nv - 4
    clauses = [[-1, nv], [-1, -2, nv - 1], [-1, b], [-(nv - 2), -(nv - 3), -b, nv - 4],
               [-2, -(nv - 1), b + 1]]
    sets = [[1, 2, nv - 2, nv - 3], [2, nv - 2], [1, -nv]]
    return clauses, sets, ({1, 2, nv - 3, nv - 2, b, b + 1, nv - 4, nv - 1, nv}, {2, nv - 2})


def _run(nv: int, b: int, mode: str):
    clauses, sets, want = _across(nv, b)
    eng = _core.Engine(_core.Formula.from_clauses(nv, clauses), mode=mode)
    assert eng.mode == mode
    eng.reset(len(sets))
    eng.apply(decision_matrix(sets))
    assert eng.flags()[1].tolist() == [False, False, True], (mode, "conflict flags")
    return eng, want


@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_variables_past_one_launch_read_back(mode):
    """`var_bits` over all 2^24 variables, past the 16,776,960 columns a launch of 65,535
    programs of 256 spans: exactly the variables a row holds TRUE read back, the forced ones
    past the cap included."""
    nv, b = 1 << 24, GRID_Y * 256 + 1
    eng, want = _run(nv, b, mode)
    eng.selection_set(0, [0, 1])
    bits = eng.var_bits(0, np.arange(nv, dtype=np.int32), 2)
    for row in (0, 1):
        assert np.flatnonzero(bits[row]).tolist() == sorted(v - 1 for v in want[row]), (mode, row)


@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_literals_past_one_launch_read_back(mode):
    """`assignment_rows`, a byte a literal, over 2^25 variables: 2N past the 67,107,840 columns
    a launch of 65,535 programs of 1,024 spans, b's positive literal the first column past it.
    Exactly the literals a row holds TRUE read back."""
    nv, b = 1 << 25, GRID_Y * 512 + 1
    eng, want = _run(nv, b, mode)
    asg = eng.rows_assignment([0, 1])
    assert asg.shape == (2, 2 * nv)
    for row in (0, 1):
        assert np.flatnonzero(asg[row]).tolist() == sorted(2 * (v - 1) for v in want[row]), \
            (mode, row)


@pytest.fixture(scope="module")
def wide_int64():
    """1,024 long clauses past the 33,553,920 a launch's broadcast of the int64 word spans:
    filler clauses of three positive literals over variables 11 and up, which the rows never
    assume, so they never propagate (distinct, so the build keeps every one), and last the two
    that do, whose words lie past the cap. Built from arrays: `Formula.from_clauses` loops over
    the clauses in Python, minutes at this size."""
    n_long, span = GRID_Y * 512 + 1024, 1 << 20
    i = np.arange(n_long - 2, dtype=np.int32)
    a, q = i % span, i // span                    # q < 33, so a clause's three are distinct
    fill = np.stack([a, (a + 1 + q) % span, (a + 40 + q) % span], axis=1) + 11
    flat = np.concatenate([fill.reshape(-1), [-1, -2, 3, -3, -4, 5]]).astype(np.int32)
    lens = np.full(n_long, 3, dtype=np.int32)
    h = c_void_p()
    _core.check(_core.load().gpap_formula_from_clauses(
        span + 10, flat.ctypes.data_as(POINTER(c_int32)), lens.ctypes.data_as(POINTER(c_int32)),
        n_long, byref(h)), "build the wide formula")
    return _core.Formula(h), n_long


@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_long_clauses_past_one_launch_propagate(wide_int64, mode, monkeypatch):
    """The int64 word with more long clauses than a launch's broadcast spans: the engine is
    built (its baseline is broadcast to a row), and the last two clauses force and conflict.
    In the second round each row the first dirtied forces through the words it dirtied (row 0
    through [-3, -4, 5], row 1 through [-1, -2, 3], on which it conflicted): a row the reset's
    broadcast left unrestored past the cap would conflict there, or force nothing."""
    monkeypatch.delenv("GPAP_SHIFT", raising=False)
    f, n_long = wide_int64
    eng = _core.Engine(f, mode=mode, force_shift=32)
    assert (eng.shift, eng.num_long, eng.mode) == (32, n_long, mode)
    forced, through = [0, 2, 4, 6, 8], [4, 6, 8]       # 1..5 TRUE; 3, 4, 5 TRUE
    rounds = (([[1, 2, 4], [1, 2, -3], [-1]], [False, True, False], {0: forced, 2: [1]}),
              ([[3, 4], [1, 2, 4], [1, 2, -3]], [False, False, True], {0: through, 1: forced}))
    for sets, conflicts, true in rounds:
        eng.reset(3)
        eng.apply(decision_matrix(sets))
        assert eng.flags()[1].tolist() == conflicts, (mode, sets)
        asg = eng.rows_assignment(sorted(true))
        for row, got in zip(sorted(true), asg):
            assert np.flatnonzero(got).tolist() == true[row], (mode, sets, row)


def test_a_change_past_one_launch_moves_every_list_and_word(wide_int64, monkeypatch):
    """A change of a formula with more list entries, and more int32 of words, than one launch of
    65,535 programs of 1,024 spans. The first clause goes and one comes at the end, so every entry
    and every word after it moves: the last two clauses, whose entries and words lie past the
    cap, still force and conflict, and the new one forces from them."""
    monkeypatch.delenv("GPAP_SHIFT", raising=False)
    f, n_long = wide_int64
    eng = _core.Engine(f, force_shift=32)
    assert 3 * n_long > GRID_Y * 1024 and 2 * n_long > GRID_Y * 1024
    eng.update_clauses(remove=[0], add=[[-5, -6, 7]])
    assert (eng.num_long, eng.next_clause_id) == (n_long, n_long + 1)
    eng.reset(3)
    eng.apply(decision_matrix([[1, 2, 4], [1, 2, -3], [1, 2, 4, 6]]))
    assert eng.flags()[1].tolist() == [False, True, False]
    asg = eng.rows_assignment([0, 2])
    assert np.flatnonzero(asg[0]).tolist() == [0, 2, 4, 6, 8]                    # 1..5 TRUE
    assert np.flatnonzero(asg[1]).tolist() == [0, 2, 4, 6, 8, 10, 12]            # 1..7 TRUE


def test_a_change_past_one_launch_moves_every_lists_bounds():
    """A change of a formula of 2^25 variables, whose lists' bounds (2N + 1 of them) are more than
    one launch spans: a binary clause goes from the first variable's lists and one comes, so the
    bounds of every list after them move, those of the last variables included."""
    nv, b = 1 << 25, GRID_Y * 512 + 1
    clauses, _, _ = _across(nv, b)
    eng = _core.Engine(_core.Formula.from_clauses(nv, clauses))
    eng.update_clauses(remove=[2], add=[[-1, 5], [-nv, b + 2]])                  # [-1, b] goes
    eng.reset(1)
    eng.apply(decision_matrix([[1, 2]]))
    assert not eng.flags()[1].any()
    true = np.flatnonzero(eng.rows_assignment([0])[0]).tolist()
    assert true == [2 * (v - 1) for v in sorted({1, 2, 5, nv, nv - 1, b + 1, b + 2})]


def _host_available() -> int:
    """Host memory the kernel says a new allocation can take (MemAvailable), in bytes."""
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return 0


def test_the_top_of_the_variable_range_reads_back():
    """At kMaxVars variables, the most the builder takes, 2N is within a block of INT32_MAX, so a
    kernel that counted its column blocks as 2N + BLOCK - 1 in int32 would wrap and read no
    block, leaving stale bytes in a readout that reports success. `assignment_rows` reads back
    exactly the literals a row holds TRUE, the last variable's included. Two rows: the formula
    takes about 17 GB of device memory and a row 4.6 GB. Needs 33 GB of device memory and 56 GB
    of host memory (the build): skipped on smaller machines."""
    if _core.mem_available() < (33 << 30) or _host_available() < (56 << 30):
        pytest.skip("needs 33 GB of device memory and 56 GB of host memory")
    with pytest.raises(_core.GpapError, match="variables"):
        _core.Formula.from_clauses(TOP + 1, [])            # TOP is the builder's bound
    clauses, sets, want = _across(TOP, TOP - 600)
    eng = _core.Engine(_core.Formula.from_clauses(TOP, clauses))
    eng.reset(2)
    eng.apply(decision_matrix(sets[:2]))
    assert not eng.flags()[1].any()
    asg = eng.rows_assignment([0, 1])
    assert asg.shape == (2, 2 * TOP)
    for row in (0, 1):
        assert np.flatnonzero(asg[row]).tolist() == sorted(2 * (v - 1) for v in want[row]), row


def test_tuples_wider_than_a_queued_launch_are_probed():
    """Two tuples of 2^24 + 1 literals, past the 2^24 a queued launch's job matrix takes
    (kQueueMaxLits), on a one-row queue: each takes a launch of its own, as a set that wide does
    in a check. With no tuple a block the sweep would end at once, reporting itself complete
    with nothing probed. The tuple that holds both variables of the clause (-1 -2) true
    conflicts; the other does not."""
    k = (1 << 24) + 1
    rest = np.arange(2, k + 1, dtype=np.int32)                 # variables 2..k
    tuples = np.stack([np.concatenate([[1], rest]), np.concatenate([[-1], rest])])
    eng = _core.Engine(_core.Formula.from_clauses(k + 1, [[-1, -2]]))
    with eng.probe_tuples(tuples, batch=1) as sweep:
        assert (sweep.stats.probed, sweep.stats.conflicts) == (2, 1)
        got = sweep.conflicts()
    assert eng.queue_mode() is not None, "the sweep ran on the queue"
    assert got.shape == (1, k) and np.array_equal(np.sort(got[0]), np.sort(tuples[0]))


def test_a_check_on_a_large_formula_sizes_rows():
    """A check on a formula of an eightieth of the device's budget in variables: its rows fit
    beside the formula (16 bytes a variable) and the readout floor every sizing sets aside (16
    more), but not beside a fixed 32-row slice of 2N (64 bytes a variable), which every sizing
    set aside before, refusing the call with "not even one row fits". The check sizes its rows
    and answers. Skipped where host memory is short of the build's 48 bytes a variable."""
    nv = _core.mem_available() // 80
    if nv < (1 << 26) or _host_available() < 48 * nv:
        pytest.skip("needs a device budget past 4 GB and 48 bytes a variable of host memory")
    eng = _core.Engine(_core.Formula.from_clauses(nv, [[-1, -2], [-(nv - 1), -nv]]))
    lits = np.array([1, 2, nv - 1, nv, 1, nv], np.int32)
    conflict = eng.check_sets(lits, np.array([0, 2, 4, 6], np.int64))[0]
    assert conflict.tolist() == [True, True, False]
