"""The compact sample-output path: `GPUSampler.sample_bits` and the output writers.

The GPU bit projection must be sound: every row is a valid support projection, forced vars are
pinned, don't-cares vary, and ELS-equivalent columns stay equal. The writer tests are host-only.
"""
import os
import numpy as np
import pytest

from gpap.sampling.sampler import GPUSampler
from gpap.sampling.output import write_samples
from tests.conftest import SEQ_DIR

from tests.support import DEV, enumerate_projections


def _bits_to_projs(M, cols, support):
    """Sampled rows -> 0/1 projections over the 0-based `support`, like enumerate_projections."""
    ci = {v: i for i, v in enumerate(cols)}
    return {tuple(int(row[ci[v + 1]]) for v in support) for row in M}


# --------------------------------------------------------------------------- projection soundness

@pytest.mark.gpu
def test_bits_plain_projection_matches_exact():
    clauses, sup = [[1, 2], [-1, 3], [-2, -3]], [0, 1, 2]
    exact = enumerate_projections(clauses, [v + 1 for v in sup])
    smp = GPUSampler.from_clauses(3, clauses, DEV, k_cap=256, seed=1, support=sup)
    M, cols = smp.sample_bits(4000, config=(True, 1, False), max_chunks=60)
    got = _bits_to_projs(M, cols, sup)
    assert set(np.unique(M).tolist()) <= {0, 1}
    assert got <= exact and got == exact                 # sound and complete


@pytest.mark.gpu
def test_bits_simplify_forced_and_dontcare():
    import random
    rng = random.Random(3)
    clauses = [[1]]                                       # force x1
    sup = list(range(1, 7))                               # support 1..6 (0-based 0..5)
    core = sup[1:-1]                                      # last support var in no clause -> don't-care
    for _ in range(4):
        vs = rng.sample(core, 3)
        clauses.append([v if rng.random() < 0.5 else -v for v in vs])
    sup0 = [v - 1 for v in sup]
    exact = enumerate_projections(clauses, [v + 1 for v in sup0])
    smp = GPUSampler.from_clauses(6, clauses, DEV, k_cap=512, seed=2, support=sup0,
                                  simplify=True)
    M, cols = smp.sample_bits(60_000, config=(True, 1, False), max_chunks=120)
    got = _bits_to_projs(M, cols, sup0)
    assert got == exact
    ci = {v: i for i, v in enumerate(cols)}
    assert (M[:, ci[1]] == 1).all()                       # x1 forced true in every sample
    assert set(np.unique(M[:, ci[6]]).tolist()) == {0, 1}  # don't-care var takes both polarities


@pytest.mark.gpu
def test_dont_care_bits_come_from_the_seeds_host_generator():
    """A support variable in no clause is a don't-care: its column draws from a host generator
    seeded from the run's seed (`_delivery_rng`, numpy's), so a seed gives the same bits on every
    device and backend (GitHub issue 107). Before, they came from torch's generator on the
    formula's device, whose CPU and CUDA streams differ for one seed."""
    from gpap.sampling.sampler import _delivery_rng
    clauses, sup0 = [[1, 2], [-1, 3]], [0, 1, 2, 3, 4, 5]       # x4, x5, x6 in no clause
    smp = GPUSampler.from_clauses(6, clauses, DEV, k_cap=256, seed=7, support=sup0,
                                  simplify=True)
    M, cols = smp.sample_bits(300, config=(True, 8, False), max_chunks=20)
    assert len(M) > 0
    dc = [cols.index(v) for v in (4, 5, 6)]
    want = _delivery_rng(7).integers(0, 2, size=(len(M), 3), dtype=np.uint8)
    np.testing.assert_array_equal(M[:, dc], want)


@pytest.mark.gpu
def test_bits_els_equivalent_columns_equal():
    import random
    rng = random.Random(5)
    S, var, clauses = 6, 7, []
    for _ in range(4):
        vs = rng.sample(range(1, S + 1), 3)
        clauses.append([v if rng.random() < 0.5 else -v for v in vs])
    clauses += [[-2, 3], [-3, 2], [-4, 5], [-5, 4]]       # s2==s3, s4==s5
    g = var; var += 1
    clauses += [[-g, 1], [-1, g], [g, 6]]
    nv, sup0 = var - 1, list(range(S))
    exact = enumerate_projections(clauses, [v + 1 for v in sup0])
    smp = GPUSampler.from_clauses(nv, clauses, DEV, k_cap=512, seed=2, support=sup0,
                                  els=True)
    M, cols = smp.sample_bits(80_000, config=(True, 1, False), max_chunks=160)
    assert _bits_to_projs(M, cols, sup0) == exact
    ci = {v: i for i, v in enumerate(cols)}
    assert (M[:, ci[2]] == M[:, ci[3]]).all()             # equivalent vars stay equal
    assert (M[:, ci[4]] == M[:, ci[5]]).all()


@pytest.mark.gpu
def test_bits_respects_cap():
    clauses, sup = [[1, 2], [-1, 3], [-2, -3]], [0, 1, 2]
    smp = GPUSampler.from_clauses(3, clauses, DEV, k_cap=256, seed=1, support=sup)
    M, _ = smp.sample_bits(100, config=(True, 1, False), max_chunks=60)
    # Two-sided: under-delivery is as wrong as over-delivery (see tests/cli/test_cli_contracts.py::
    # test_delivery_delivers_what_it_collected). This instance yields far more than 100, so the
    # cap binds.
    assert M.shape[0] == 100


# --------------------------------------------------------------------------- writers round-trip

def test_writers_roundtrip(tmp_path):
    M = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 0]], dtype=np.uint8)
    cols = [5, 8, 12]
    # npy round-trips exactly
    p = tmp_path / "s.npy"
    write_samples(str(p), M, cols, fmt="npy")
    assert np.array_equal(np.load(str(p)), M)
    # bits: one 0/1 line per sample after the `c` header; wire labels appear in the legend
    p = tmp_path / "s.bits"
    write_samples(str(p), M, cols, fmt="bits", wire_map={5: "a@0", 8: "b@0", 12: "c@1"})
    lines = [ln for ln in open(str(p)).read().splitlines() if not ln.startswith("c")]
    assert lines == ["101", "011", "110"]
    assert "a@0" in open(str(p)).read()
    # dimacs: signed vars per column bit, 0-terminated
    p = tmp_path / "s.dimacs"
    write_samples(str(p), M, cols, fmt="dimacs")
    assert open(str(p)).readline().split() == ["5", "-8", "12", "0"]


# --------------------------------------------------------------------------- wire-label plumbing

def test_bench_wire_labels_roundtrip(tmp_path):
    from gpap.circuits.bench import convert_one, parse_support_labels
    cnf = str(tmp_path / "s386.cnf")
    convert_one(os.path.join(SEQ_DIR, "s386.bench"), cnf, 2, 1, pin_outputs=None)
    wm = parse_support_labels(cnf)
    assert wm and all("@" in lbl for lbl in wm.values())  # every support var -> wire@cycle
