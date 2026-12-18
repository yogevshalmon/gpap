"""Formulas wider than a CUDA launch's second axis run whole.

A CUDA grid takes at most 65,535 programs along y, and three support kernels tile their columns
there: the readout of chosen variables (`var_bits`, 256 columns a program), the byte-a-literal
assignment (`unpack_rows`, 1,024) and the reset's broadcast of the baseline row (`bcast_rows`,
1,024 int32: 512 long clauses of the int64 word). Each strides over its column blocks
(cpp/kernels/helpers.py), so the CUDA plug launches it on the cap. Each test builds a formula
just past one of those widths, propagates rows whose implications land past it with both
propagate kernels, and reads them back: a launch the driver refuses fails the test, and so do
columns past the cap left unwritten, as a kernel that did not stride would leave them. The
OpenCL plug launches on one axis and must give the same answers. Slow: tens of millions of
variables or clauses.
"""
from ctypes import POINTER, byref, c_int32, c_void_p

import numpy as np
import pytest

from gpap.engine import _core

from tests.support import decision_matrix

pytestmark = [pytest.mark.engine, pytest.mark.slow]

GRID_Y = 65_535          # programs a CUDA grid takes along y (gpu_cuda.cpp, kGridMaxY)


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
