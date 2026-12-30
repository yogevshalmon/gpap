"""The OpenCL backend gives the reference's answers, and the CUDA backend's.

`cpp/kernels/bcp.cl` is a second implementation of the fixpoint kernels (scalar and WAVE, plain
and CLEAN) and the support kernels (`GPAP_BACKEND=opencl`, docs/OPENCL.md), so every test here
is an equality. A fixpoint is unique: conflict flags must agree exactly, and so must the
assignment, the packed words and the counters of every row that does not conflict. A conflicted
row's partial state is unspecified, and under the OpenCL WAVE kernel it is not even repeatable:
its lanes race for the trail's order.

Two references. The pure-Python one (`tests/reference/bcp.py`) needs no GPU, so those tests run
on a CPU OpenCL device too, which is how CI executes the kernels. The CUDA backend is compared
on the same machine wherever both exist (`gpu` and `opencl` together).
"""
import os
import random
import re

import numpy as np
import pytest

from gpap.engine import _core
from gpap.mining import mine_entailed

from tests.conftest import REPO_ROOT
from tests.reference.bcp import assigned_set, lit_idx, ref_bcp
from tests.support import DEV, decision_matrix, random_assumptions, random_cnf, use_backend

opencl = pytest.mark.opencl
both = [pytest.mark.gpu, pytest.mark.opencl]


@pytest.fixture(autouse=True)
def _no_kernel_override(monkeypatch):
    """A `GPAP_KERNEL` in the caller's shell would pin a kernel the OpenCL backend may lack."""
    monkeypatch.delenv("GPAP_KERNEL", raising=False)


def _engine(backend, formula, **kw):
    with use_backend(backend):
        return _core.Engine(formula, **kw)


def _formulas(seed, n, nv_max=26):
    """Random formulas with units, binaries and long clauses, skipping the ones whose own units
    already conflict (there is nothing to propagate on those)."""
    rng = random.Random(seed)
    made = 0
    while made < n:
        nv = rng.randint(4, nv_max)
        clauses = random_cnf(rng, nv, rng.randint(nv, 3 * nv), kmin=1, kmax=4)
        f = _core.Formula.from_clauses(nv, clauses)
        if f.info.has_empty_clause or ref_bcp(clauses, [])[0]:
            continue
        made += 1
        yield rng, nv, clauses, f


# ---------------------------------------------------------------- against the reference

@opencl
@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("shift", [16, 8, 32])
def test_fixpoint_matches_the_reference(shift, mode):
    """Conflict flags, assignments and per-clause counts of the OpenCL fixpoint kernels equal the
    pure-Python propagation, on two int32 splits and the int64 word, with both propagate kernels.

    The counts are recomputed from the reference assignment (a literal survives unless its
    negation is assigned), so a wrong packed-word update shows even where it forces nothing."""
    compared = 0
    for rng, nv, clauses, f in _formulas(2026, 20):
        eng = _engine("opencl", f, force_shift=shift, mode=mode)
        assert eng.backend == "opencl" and eng.shift == shift
        K = 24
        sets = random_assumptions(rng, nv, K, wmax=4)
        eng.reset(K)
        assert eng.mode == mode
        eng.apply(decision_matrix(sets))
        active, conflict = eng.flags()
        np.testing.assert_array_equal(active, ~conflict)
        rows = np.arange(K, dtype=np.int32)
        asg = eng.rows_assignment(rows)
        sat = eng.sat_rows(rows)
        built = f.clauses()                     # the engine's clause order
        for i, s in enumerate(sets):
            want_conflict, want_asg = ref_bcp(clauses, [lit_idx(x) for x in s])
            assert bool(conflict[i]) == want_conflict, (shift, mode, nv, s)
            if want_conflict:
                continue
            assert assigned_set(asg[i]) == want_asg, (shift, mode, nv, s)
            want_sat = [sum(lit_idx(-x) not in want_asg for x in c) for c in built]
            assert sat[i].tolist() == want_sat, (shift, mode, nv, s)
            compared += 1
    assert compared > 100, f"only {compared} surviving rows compared"


@opencl
@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("shift", [16, 8, 32])
def test_a_clean_launch_restores_the_baseline(shift, mode):
    """After a CLEAN launch every packed row equals the baseline, conflicted rows included; the
    conflict flags equal the reference's and a plain launch's; the surviving rows' implication
    counts equal a plain launch's; and the next reset skips the broadcast.

    The readout is `packed_rows` (raw words): `sat_rows` masks the sum field, where a wrong
    restore could hide. The sets carry duplicates and l/~l pairs, to stop a launch each way."""
    lite = conflicted = 0
    for rng, nv, clauses, f in _formulas(1311, 10, nv_max=20):
        eng = _engine("opencl", f, force_shift=shift, mode=mode)
        twin = _engine("opencl", f, force_shift=shift, mode=mode)
        K = rng.randint(3, 39)
        rows = np.arange(K, dtype=np.int32)
        eng.reset(K)
        baseline = eng.packed_rows(rows)
        for _round in range(3):
            sets = random_assumptions(rng, nv, K, wmax=5)
            for s in sets:
                if s and rng.random() < 0.25:
                    s.append(s[0])
                if s and rng.random() < 0.25:
                    s.append(-s[0])
            d = decision_matrix(sets)
            eng.reset(K)
            eng.apply_clean(d)
            twin.reset(K)
            twin.apply(d)
            conflict = eng.flags()[1]
            np.testing.assert_array_equal(conflict, twin.flags()[1])
            want = [ref_bcp(clauses, [lit_idx(x) for x in s])[0] for s in sets]
            assert conflict.tolist() == want, (shift, mode, nv)
            np.testing.assert_array_equal(eng.packed_rows(rows), baseline)
            ok = ~conflict
            np.testing.assert_array_equal(eng.num_propagated()[ok], twin.num_propagated()[ok])
            conflicted += int(conflict.sum())
        lite += eng.reset_stats()[1]
        assert twin.reset_stats()[1] == 0, "a plain launch leaves the rows dirty"
    assert lite > 0, "no reset ever skipped its broadcast: CLEAN mode is off"
    assert conflicted > 20, f"only {conflicted} conflicted rows were restored"


@opencl
@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_a_frontier_wider_than_a_wave_is_all_propagated(mode):
    """A WAVE row pops 32 trail literals at a time. A frontier wider than that — 100 literals
    forced by one, or 100 assumed at once — is propagated to the last literal, in several waves.

    x forces y1..y100 through binary clauses, and each pair (yi, yi+1) forces zi through a
    ternary one, so a y left unpopped shows as a z left unassigned."""
    n = 100
    x, y, z = 1, list(range(2, n + 2)), list(range(n + 2, 2 * n + 1))
    clauses = [[-x, yi] for yi in y] + [[-y[i], -y[i + 1], z[i]] for i in range(n - 1)]
    nv = 2 * n
    eng = _engine("opencl", _core.Formula.from_clauses(nv, clauses), mode=mode)
    sets = [[x], y, y[:40] + [-z[50]], [-y[7]]]
    eng.reset(len(sets))
    eng.apply(decision_matrix(sets))
    conflict = eng.flags()[1]
    asg = eng.rows_assignment(np.arange(len(sets), dtype=np.int32))
    for i, s in enumerate(sets):
        want_conflict, want_asg = ref_bcp(clauses, [lit_idx(v) for v in s])
        assert bool(conflict[i]) == want_conflict, (mode, i)
        assert assigned_set(asg[i]) == want_asg, (mode, i)
    assert eng.num_propagated().tolist() == [2 * n - 1, n - 1, 39, 1]


@opencl
@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_a_trail_longer_than_a_wave_is_restored_by_the_walk(mode):
    """A CLEAN restore whose walk stays under M/8 rewrites the words under the trail's literals
    one by one; under WAVE each lane then owns several of them (lane i takes i, i+32, ...). Two
    chains forced in step, x_i & y_i => x_i+1 and y_i+1, give a trail of 160 literals in which
    each link (-x_i | -y_i | x_i+1) is touched by its own two literals only, so a literal the
    walk skips leaves its links dirty. Filler clauses nobody touches keep the walk short."""
    n = 80
    x, y = list(range(1, n + 1)), list(range(n + 1, 2 * n + 1))
    links = [[-x[i], -y[i], t] for i in range(n - 1) for t in (x[i + 1], y[i + 1])]
    rng = random.Random(150)
    filler = [rng.sample(range(2 * n + 1, 2 * n + 3001), 3) for _ in range(12_000)]
    f = _core.Formula.from_clauses(2 * n + 3000, links + filler)
    assert f.info.num_long == len(links) + len(filler) > 8 * 4 * n, "walk under M/8"
    eng = _engine("opencl", f, mode=mode)
    twin = _engine("opencl", f, mode=mode)
    sets = [[x[0], y[0]], [x[n // 2], y[n // 2]], [x[0]], [y[0]]]
    rows = np.arange(len(sets), dtype=np.int32)
    eng.reset(len(sets))
    baseline = eng.packed_rows(rows)
    eng.reset(len(sets))
    eng.apply_clean(decision_matrix(sets))
    twin.reset(len(sets))
    twin.apply(decision_matrix(sets))
    assert not eng.flags()[1].any()
    np.testing.assert_array_equal(eng.packed_rows(rows), baseline)
    assert not np.array_equal(twin.packed_rows(rows), baseline), "the launch touched no word"
    want = [2 * (n - 1), 2 * (n - 1 - n // 2), 0, 0]
    assert eng.num_propagated().tolist() == twin.num_propagated().tolist() == want


@opencl
def test_wave_and_scalar_reach_the_same_fixpoint():
    """The two OpenCL propagate kernels agree on the conflict flags and, on every surviving row,
    on the assignment, the raw packed words and the implication count. The formulas are wide
    enough for a wave to hold several literals and for lanes to meet on one clause."""
    compared = 0
    for rng, nv, _clauses, f in _formulas(909, 8, nv_max=120):
        K = 48
        d = decision_matrix(random_assumptions(rng, nv, K, wmin=1, wmax=12))
        rows = np.arange(K, dtype=np.int32)
        out = {}
        for mode in ("scalar", "wave"):
            eng = _engine("opencl", f, mode=mode)
            eng.reset(K)
            eng.apply(d)
            out[mode] = (eng.flags()[1], eng.rows_assignment(rows), eng.packed_rows(rows),
                         eng.num_propagated())
        np.testing.assert_array_equal(out["scalar"][0], out["wave"][0])
        ok = ~out["scalar"][0]
        for a, b in zip(out["scalar"][1:], out["wave"][1:]):
            np.testing.assert_array_equal(a[ok], b[ok])
        # The work counters are exact on surviving rows too; they are summed over a launch, so
        # compare a launch of the surviving rows alone.
        totals = {}
        for mode in ("scalar", "wave"):
            eng = _engine("opencl", f, mode=mode)
            eng.reset(int(ok.sum()))
            eng.apply(d[ok])
            c = eng.counters()
            totals[mode] = (c.ops, c.props, c.decs)
        assert totals["scalar"] == totals["wave"], totals
        compared += int(ok.sum())
    assert compared > 100, f"only {compared} surviving rows compared"


@opencl
@pytest.mark.parametrize("shift", [0, 32])
def test_selections_and_readouts_match_a_host_recount(shift):
    """The support kernels (completion mask, flag count, bit gathers, soundness check, counter
    accumulation) equal the same quantities recomputed on the host from the row state, on the
    formula's own split and on the int64 word, whose soundness check is built apart."""
    exercised = {"complete": 0, "unsound": 0, "implied": 0}
    for rng, nv, clauses, f in _formulas(11, 12, nv_max=14):
        eng = _engine("opencl", f, force_shift=shift)
        K = 40
        # Wide assumption sets, so some rows end fully assigned and some conflict.
        sets = random_assumptions(rng, nv, K, wmin=nv // 2, wmax=nv)
        eng.reset(K)
        eng.apply(decision_matrix(sets))
        active, conflict = eng.flags()
        rows = np.arange(K, dtype=np.int32)
        asg = eng.rows_assignment(rows).astype(bool)          # (K, 2N): unpack_rows
        assigned = asg[:, 0::2] | asg[:, 1::2]                # (K, N): either polarity

        # complete_mask + sum_i8_to: active rows with every masked variable assigned
        some_vars = sorted(rng.sample(range(nv), max(1, nv // 2)))
        for vars_ in (None, some_vars):
            cols = list(range(nv)) if vars_ is None else vars_
            want = np.flatnonzero(active & assigned[:, cols].all(axis=1))
            n = eng.select_complete(eng.pair_mask(vars_), slot=0)
            assert n == len(want), (nv, vars_)
            assert eng.selection_rows(0, n).tolist() == want.tolist()
            # var_bits: the selected rows' TRUE bits of those variables
            bits = eng.var_bits(0, cols, n)
            np.testing.assert_array_equal(bits.astype(bool), asg[want][:, [2 * c for c in cols]])
            exercised["complete"] += n

        # sound_rows: a row is unsound iff some clause is emptied. A long clause is judged by
        # its packed count (on a conflicted row it can lag the bitmap, which is ahead by the
        # literals still queued), a unit or binary clause by the bitmap. The short clauses are
        # what fires here: the scalar kernel cannot empty a long clause (it turns unit first,
        # and pushing its last literal conflicts), so that half only ever answers "sound".
        short = [[lit_idx(-x) for x in c] for c in f.clauses() if len(c) < 3]
        counts = eng.packed_rows(rows) & ((1 << eng.shift) - 1)
        bad = [bool((counts[r] == 0).any()) or any(all(asg[r, i] for i in c) for c in short)
               for r in range(K)]
        eng.selection_set(1, rows)
        assert eng.check_sound(1) == sum(bad)
        assert not any(b and not conflict[r] for r, b in enumerate(bad)), \
            "a clause can be emptied only on a conflicted row"
        exercised["unsound"] += sum(bad)

        # sum_i32_acc: the device accumulators ADD each launch's per-row counters
        first = int(eng.num_propagated().sum())
        eng.reset(K)
        eng.apply(decision_matrix(sets))
        c = eng.counters()
        assert c.launches == 2
        assert c.props - c.decs == first + int(eng.num_propagated().sum())
        exercised["implied"] += first
    assert exercised["complete"] > 0, "no row was ever complete: the selection never ran"
    assert exercised["unsound"] > 0, "no row ever emptied a clause: check_sound never fired"
    assert exercised["implied"] > 0, "nothing was ever implied: the counters summed zeros"


@opencl
@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_a_batch_past_65535_rows_is_whole(mode):
    """Every row of a batch larger than 65,535 is reset, propagated and read back like the rest,
    by the scalar kernel (a work item per row) and by the WAVE kernel (a work group per row).

    An OpenCL built over CUDA (PoCL's driver) allows 65,535 work groups in every launch
    dimension but the first, so a kernel that gave the rows a dimension of their own failed
    there at the engine's normal batch sizes. Every launch is one-dimensional for that reason."""
    rng = random.Random(3)
    nv = 20
    clauses = random_cnf(rng, nv, 50, kmin=2, kmax=4)
    eng = _engine("opencl", _core.Formula.from_clauses(nv, clauses), mode=mode)
    lits = [v if pos else -v for v in range(1, nv + 1) for pos in (True, False)]
    want = [ref_bcp(clauses, [lit_idx(x)]) for x in lits]       # one literal per row, cycled
    K = 70_000
    which = np.arange(K) % len(lits)
    eng.reset(K)                                                # bcast_rows over 70,000 rows
    eng.apply(decision_matrix([[lits[i]] for i in which]))
    conflict = eng.flags()[1]
    np.testing.assert_array_equal(conflict, np.array([w[0] for w in want])[which])
    assert not conflict.all(), "every row conflicts: there is no assignment to compare"

    expect = np.zeros((len(lits), 2 * nv), dtype=bool)
    for i, (_, asg) in enumerate(want):
        expect[i, sorted(asg)] = True
    got = eng.rows_assignment(np.arange(K, dtype=np.int32)).astype(bool)   # unpack_rows, all rows
    ok = ~conflict
    np.testing.assert_array_equal(got[ok], expect[which][ok])
    # var_bits, over a selection that reaches past row 65,535 as well
    rows = np.flatnonzero(ok).astype(np.int32)
    eng.selection_set(0, rows)
    bits = eng.var_bits(0, np.arange(nv, dtype=np.int32), len(rows)).astype(bool)
    np.testing.assert_array_equal(bits, expect[which][ok][:, 0::2])


# ---------------------------------------------------------------- against the CUDA backend

@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("shift", [16, 8, 32])
@pytest.mark.gpu
@opencl
def test_both_backends_agree_row_for_row(shift, mode):
    """The same formula and assumptions on both backends, with either propagate kernel:
    identical conflict flags, and on every surviving row identical assignments, raw packed words
    (count AND sum field) and implication counts."""
    compared = 0
    for rng, nv, clauses, f in _formulas(404, 12, nv_max=40):
        K = 64
        d = decision_matrix(random_assumptions(rng, nv, K, wmax=5))
        rows = np.arange(K, dtype=np.int32)
        out = {}
        for backend in ("cuda", "opencl"):
            eng = _engine(backend, f, force_shift=shift, mode=mode)
            assert eng.backend == backend
            eng.reset(K)
            eng.apply(d)
            assert eng.mode == mode
            out[backend] = (eng.flags()[1], eng.rows_assignment(rows), eng.packed_rows(rows),
                            eng.num_propagated())
        (cc, ca, cp, cn), (oc, oa, op, on) = out["cuda"], out["opencl"]
        np.testing.assert_array_equal(cc, oc)
        ok = ~cc
        np.testing.assert_array_equal(ca[ok], oa[ok])
        np.testing.assert_array_equal(cp[ok], op[ok])
        np.testing.assert_array_equal(cn[ok], on[ok])
        compared += int(ok.sum())
    assert compared > 200, f"only {compared} surviving rows compared"


@pytest.mark.parametrize("shift", [16, 8, 32])
@pytest.mark.parametrize("name", ["s386-c5", "b03-c5"])
@pytest.mark.gpu
@opencl
def test_wide_probes_agree_across_backends(circuit_cnfs, name, shift):
    """Widths 2 and 3, where mining spends its time, on circuits past the WAVE clause threshold:
    both backends sweep with WAVE and CLEAN, and report the same conflicting tuples."""
    c = circuit_cnfs[name]
    f = _core.Formula.from_clauses(c["nv"], c["clauses"])
    free = _engine("cuda", f).free_literals()
    out = {}
    for backend in ("cuda", "opencl"):
        eng = _engine(backend, f, force_shift=shift)
        found = []
        for k, pool in ((2, None), (3, free[:150])):
            with eng.probe_combinations(pool, k) as sweep:
                assert sweep.stats.exhausted
                found.append({tuple(t) for t in sweep.conflicts().tolist()})
        assert eng.mode == "wave" and eng.reset_stats()[1] > 0, (backend, eng.mode)
        out[backend] = found
    assert out["cuda"] == out["opencl"]
    assert all(out["cuda"]), "a width found no conflicting tuple: the sweep proves little"


@pytest.mark.gpu
@opencl
def test_the_public_face_answers_alike_on_both_backends():
    """BCPEngine, the public Python face, takes one decision matrix and returns numpy arrays on
    either backend: an engine made under each gives the same rows."""
    from gpap.engine.bcp_engine import BCPEngine
    from gpap.engine.formula import CnfFormula

    rng = random.Random(5)
    nv = 40
    clauses = random_cnf(rng, nv, 120, kmin=2, kmax=4)
    d = decision_matrix(random_assumptions(rng, nv, 32, wmin=1, wmax=5))
    out = {}
    for backend in ("cuda", "opencl"):
        with use_backend(backend):
            formula = CnfFormula()
            formula.init_formula(nv, clauses)
            eng = BCPEngine(formula, device=DEV)
        eng.reset(d.shape[0])
        eng.apply_and_propagate(d)
        out[backend] = (eng.conflict, eng.num_propagated)
    conflict = out["cuda"][0]
    np.testing.assert_array_equal(conflict, out["opencl"][0])
    ok = ~conflict                              # a conflicted row's count is unspecified
    np.testing.assert_array_equal(out["cuda"][1][ok], out["opencl"][1][ok])
    assert conflict.any() and ok.any()


@pytest.mark.gpu
@opencl
def test_the_two_scalar_kernels_do_the_same_work():
    """The OpenCL scalar kernel is a literal translation of the Triton scalar kernel, so the two
    agree on the work counters of EVERY row, conflicted ones included: same occurrence entries
    walked, same literals assigned, same decisions.

    That is what makes implications per second comparable between the backends. It is stronger
    than the kernel contract, which leaves a conflicted row unspecified: a deliberate
    reordering of either kernel may relax this to the surviving rows."""
    conflicted = 0
    for rng, nv, _clauses, f in _formulas(77, 10, nv_max=40):
        K = 96
        d = decision_matrix(random_assumptions(rng, nv, K, wmin=2, wmax=8))
        out = {}
        for backend in ("cuda", "opencl"):
            eng = _engine(backend, f, mode="scalar")
            eng.reset(K)
            eng.apply(d)
            c = eng.counters()
            out[backend] = (eng.flags()[1], eng.num_propagated(), (c.ops, c.props, c.decs))
        np.testing.assert_array_equal(out["cuda"][0], out["opencl"][0])
        np.testing.assert_array_equal(out["cuda"][1], out["opencl"][1])
        assert out["cuda"][2] == out["opencl"][2], nv
        conflicted += int(out["cuda"][0].sum())
    assert conflicted > 50, f"only {conflicted} conflicted rows: the claim was barely tested"


def _mined(backend, nv, clauses, widths):
    with use_backend(backend):
        res = mine_entailed(nv, clauses, DEV, widths=widths, seconds=None)
    assert not res.skipped, f"{backend}: mining stopped early: {res.skipped}"
    return sorted(map(sorted, res.clauses))


@pytest.mark.gpu
@opencl
def test_mining_is_backend_invariant():
    """What mining returns does not depend on the backend: the mined clause SETS are identical,
    with no time budget, so neither run is cut short."""
    clauses = [[-4], [-1, -2, 4], [-1, -3, 4], [5, 6], [-5, 6], [5, -6], [2, 3], [1, 7]]
    assert _mined("cuda", 7, clauses, (1, 2)) == _mined("opencl", 7, clauses, (1, 2))
    mined = 0
    for _rng, nv, cls, _f in _formulas(31, 6, nv_max=16):
        a = _mined("cuda", nv, cls, (1, 2, 3))
        assert a == _mined("opencl", nv, cls, (1, 2, 3)), nv
        mined += len(a)
    assert mined > 0, "nothing was mined: the comparison was empty"


@pytest.mark.parametrize("name", ["s386-c5", "b03-c5", "b06-c10"])
@pytest.mark.gpu
@opencl
def test_mining_circuits_is_backend_invariant(circuit_cnfs, name):
    """The same on unrolled circuits, where the backbone is real: identical unit sets."""
    c = circuit_cnfs[name]
    assert _mined("cuda", c["nv"], c["clauses"], (1,)) == \
        _mined("opencl", c["nv"], c["clauses"], (1,))


@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("shift", [16, 8, 32])
@pytest.mark.gpu
@opencl
def test_vivify_agrees_across_backends(circuit_cnfs, shift, mode):
    """`gpap_vivify` keeps the same literals on both backends under each rule, with either
    propagate kernel: the walk, the windowed walk (a base row and a work row a clause) at
    windows 8 and 2 (where nearly every clause has a base, and many bases conflict) and the
    prefix rule, on an unrolled circuit, where tests/engine/test_vivify.py's pure-Python
    reference would be slow. The clauses are implied with literals to spare: formula clauses
    padded with four other literals, and the negations of six-literal sets the CUDA engine
    propagates to a conflict. Fails if a kernel of either backend keeps or drops a literal the
    other does not."""
    c = circuit_cnfs["b03-c5"]
    nv, formula = c["nv"], c["clauses"]
    f = _core.Formula.from_clauses(nv, formula)
    rng = random.Random(106)
    cuda = _engine("cuda", f, force_shift=shift, mode=mode)
    sets = [[v if rng.random() < 0.5 else -v for v in rng.sample(range(1, nv + 1), 6)]
            for _ in range(3000)]
    conflict = cuda.check_sets(np.array(sets, np.int32).reshape(-1),
                               np.arange(len(sets) + 1, dtype=np.int64) * 6)[0]
    clauses = [[-x for x in s] for s, bad in zip(sets, conflict) if bad][:300]
    assert len(clauses) >= 100, len(clauses)
    for base in rng.sample(formula, 300):
        taken = {abs(x) for x in base}
        clause = list(base) + [v if rng.random() < 0.5 else -v
                               for v in rng.sample(range(1, nv + 1), 4) if v not in taken]
        rng.shuffle(clause)
        clauses.append(clause)
    lits = np.array([x for cl in clauses for x in cl], np.int32)
    off = np.cumsum([0] + [len(cl) for cl in clauses]).astype(np.int64)
    out = {}
    for backend in ("cuda", "opencl"):
        eng = cuda if backend == "cuda" else _engine(backend, f, force_shift=shift, mode=mode)
        out[backend] = [eng.vivify(lits, off, window=w)[0] for w in (1, 8, 2)] + \
                       [eng.vivify(lits, off, prefix=True)[0]]
        assert eng.queue_mode() == mode, (backend, eng.queue_mode())
    rules = ("walk", "window 8", "window 2", "prefix")
    differ = [r for r, a, b in zip(rules, out["cuda"], out["opencl"]) if not np.array_equal(a, b)]
    assert not differ, f"the backends differ under {differ}"
    for rule, a in zip(rules, out["cuda"]):
        assert 0 < int((~a).sum()) < len(a), rule


# ---------------------------------------------------------------- what the backend refuses

@opencl
def test_unported_kernels_are_refused_by_name():
    """The OpenCL backend has no trajectory kernel and no device-pointer entry points. Asking
    for one is an error that names the backend, never a silent wrong answer."""
    f = _core.Formula.from_clauses(4, [[1, 2, 3], [-1, 2], [3, 4]])
    eng = _engine("opencl", f)
    eng.reset(4)
    with pytest.raises(_core.GpapError, match="not part of the opencl backend") as e:
        eng.trajectory(np.arange(4, dtype=np.int32), 4, 2, seed=1)
    assert e.value.status == 5                                  # GPAP_ERR_KERNEL
    with pytest.raises(_core.GpapError, match="takes host arrays"):
        eng.apply_dev(0x1000, 1)


@opencl
def test_auto_dispatches_by_clause_count_and_clean_resets_go_lite():
    """The engine's own choices on the OpenCL backend. WAVE runs from the clause threshold up;
    below it the rule asks for the device's resident warps, which OpenCL cannot report, so a
    small formula runs scalar at any batch. A CLEAN apply gives a plain apply's flags and lets
    the next reset skip its broadcast."""
    rng = random.Random(5)
    nv = 200
    clauses = random_cnf(rng, nv, 3000, kmin=3, kmax=4)         # past the WAVE threshold
    with use_backend("opencl"):
        assert _core.dispatch_wave(len(clauses), 1 << 16)
        assert not _core.dispatch_wave(6, 64)
    small = _engine("opencl", _core.Formula.from_clauses(4, [[1, 2, 3], [-1, 2], [3, 4]]))
    small.reset(8)
    assert small.mode == "scalar"

    eng = _engine("opencl", _core.Formula.from_clauses(nv, clauses))
    d = decision_matrix(random_assumptions(rng, nv, 32, wmin=1, wmax=3))
    flags = []
    for apply in (eng.apply_clean, eng.apply):
        eng.reset(32)
        assert eng.mode == "wave"
        apply(d)
        flags.append(eng.flags()[1])
    np.testing.assert_array_equal(flags[0], flags[1])
    assert eng.reset_stats()[1] == 1, "the reset after the CLEAN apply, and only it, goes lite"


@pytest.mark.core
def test_an_unknown_backend_is_an_error():
    """`GPAP_BACKEND` is validated, not defaulted: a typo must not run the other backend."""
    with use_backend("opnecl"):
        with pytest.raises(_core.GpapError, match="cuda .* or opencl"):
            _core.backend()
        with pytest.raises(_core.GpapError, match="cuda .* or opencl"):
            _core.Engine(_core.Formula.from_clauses(2, [[1, 2]]))
    with use_backend("cuda"):
        assert _core.backend() == "cuda"


# ---------------------------------------------------------------- the kernel list

#: THE launch rules of bcp.cl, shared by GPAP's OpenCL plug and any host plug (gpu_api.hpp).
LAUNCH_RULES = os.path.join(REPO_ROOT, "cpp", "include", "gpap", "opencl_launch.hpp")

#: A kernel bcp.cl writes out: `__kernel void gpap_x(`, or with its group size,
#: `__kernel GPAP_WAVE_GROUP` and `void gpap_x(` on the next line. Group 1 holds the group-size
#: attribute where there is one, group 2 the function's name.
_WRITTEN_OUT = r"^__kernel (GPAP_WAVE_GROUP\s+)?void (gpap_\w+)\("
#: A macro that defines kernels, `GPAP_QUEUE_KERNEL(NAME, SHIFT, STOP)` and the like: group 1 its
#: name, group 2 its continued lines.
_KERNEL_MACRO = r"^#define (GPAP_\w+_KERNEL)\(NAME, SHIFT(?:, STOP)?\)((?:.*\\\n)+.*)$"
#: One row of kSpecs: group 1 its key, 2 its launch shape, 3 its row marks, 4 the program that
#: defines it (Spec::word; none written is W32).
_SPEC_ROW = (r'\{"([a-z0-9_.]+)",\s*(\w+),\s*\w+,\s*(k\w+Rows)(?:,\s*(?:true|false))?'
             r'(?:,\s*(W\w+))?\}')


def _bcp_cl(tags=("p32", "p64")) -> str:
    """bcp.cl with its kernel names written out. A kernel that reads a packed word is named
    through GPAP_KEY / GPAP_KEY0 with its program's tag: p32 as the file is compiled, p64 under
    GPAP_WORD64 (bcp.cl, "the packed word"). The text comes back once per tag, so the checks
    below see every kernel either program defines."""
    src = open(os.path.join(REPO_ROOT, "cpp", "kernels", "bcp.cl")).read()

    def named(tag: str) -> str:
        text = re.sub(r"GPAP_KEY\((\w+), (\w+)\)", rf"gpap_\1_{tag}\2", src)
        return re.sub(r"GPAP_KEY0\((\w+)\)", rf"gpap_\1_{tag}", text)
    return "\n".join(named(tag) for tag in tags)


def test_the_kernel_list_matches_bcp_cl():
    """Every kernel key the launch rules list is defined in bcp.cl under the name they derive
    from it, and bcp.cl defines no kernel a plug cannot reach. No device needed."""
    rules = open(LAUNCH_RULES).read()
    start = rules.index("kSpecs[] = {")
    table = rules[start:rules.index("};", start)]
    keys = re.findall(r'\{"([a-z0-9_.]+)",\s*(?:ROWS|GRID|GROUP|LANES)', table)
    assert len(keys) == len(set(keys)) >= 17, keys

    src = _bcp_cl()
    defined = set(m.group(2) for m in re.finditer(_WRITTEN_OUT, src, re.M))
    defined |= set(re.findall(r"^GPAP_\w+_KERNEL\((gpap_\w+),", src, re.M))
    assert {"gpap_" + k.replace(".", "_") for k in keys} == defined


def test_the_kernel_list_names_the_program_that_defines_each_kernel():
    """bcp.cl is compiled once per packed word, and a plug looks a kernel up in the program its
    list names (Spec::word): the int32 program for a .p32 key and for every kernel that reads
    no word, the int64 one for a .p64 key, and for its WAVE kernels only where the device has
    64-bit atomics. So the list must mark exactly the kernels bcp.cl puts under each guard: a
    .p64 key marked W32 would be looked up in a program that does not define it, and an int64
    WAVE kernel not marked W64_ATOMIC would be promised on a device that cannot compile it.
    No device needed."""
    rules = open(LAUNCH_RULES).read()
    start = rules.index("kSpecs[] = {")
    rows = {m.group(1): (m.group(2), m.group(4) or "W32")
            for m in re.finditer(_SPEC_ROW, rules[start:rules.index("};", start)])}
    assert len(rows) == 63, sorted(rows)
    wide = _bcp_cl(tags=("p64",))
    # the kernels bcp.cl defines only where its word has an atomic (GPAP_WAVE_WORD)
    atomic = set()
    for block in re.findall(r"^#ifdef GPAP_WAVE_WORD\n((?:GPAP_\w+_KERNEL\(.*\n)+)#endif", wide,
                            re.M):
        atomic |= set(re.findall(r"^GPAP_\w+_KERNEL\((gpap_\w+),", block, re.M))
    assert len(atomic) == 12, sorted(atomic)
    for key, (shape, word) in rows.items():
        fn = "gpap_" + key.replace(".", "_")
        if ".p64" not in key:
            assert word == "W32", key
        elif fn in atomic:
            assert (shape, word) == ("LANES", "W64_ATOMIC"), key
        else:
            assert word == "W64", key
    # and the kernels that read no word are compiled into the int32 program alone
    src = open(os.path.join(REPO_ROOT, "cpp", "kernels", "bcp.cl")).read()
    for fn in ("gpap_bcast_rows", "gpap_fill_i8", "gpap_complete_mask", "gpap_var_bits",
               "gpap_unpack_rows", "gpap_sum_i8_to", "gpap_sum_i32_acc", "gpap_occ_runs",
               "gpap_occ_shift", "gpap_splice", "gpap_clock"):
        before = src[:src.index(f"void {fn}(")]
        opened = [m.group(0) for m in re.finditer(r"^#(?:ifndef GPAP_WORD64|if defined\("
                                                  r"GPAP_HAS_CLOCK\) && !defined\(GPAP_WORD64\)|"
                                                  r"endif /\* GPAP_WORD64 \*/)", before, re.M)]
        assert opened and not opened[-1].startswith("#endif"), fn


def _row_marks_in_the_plug(plug: str) -> dict:
    """{key: positions of its row-buffer arguments} from kSpecs and its rows_at constants."""
    consts = {m.group(1): set() if m.group(2) is None else
              {int(x) for x in m.group(2).split(",")}
              for m in re.finditer(r"constexpr uint32_t (k\w+Rows) = (?:rows_at\(\{([\d, ]+)\}\)|0);",
                                   plug)}
    table = plug[plug.index("kSpecs[] = {"):plug.index("constexpr size_t kGroup")]
    return {m.group(1): consts[m.group(3)] for m in re.finditer(_SPEC_ROW, table)}


def _row_params_in_bcp_cl(src: str) -> dict:
    """{kernel function: (positions of its GPAP_ROW_PARAMS arguments among its buffers, the
    names of those arguments in order, {name: the row slot its GPAP_ROW_SET reads}, how many
    buffer arguments it has)}, for the kernels written out and for the ones a kernel macro
    defines. Every argument after the parameter block is a buffer."""
    def split_params(params: str) -> list:
        params = params.replace("\\\n", " ")
        parts, depth, cur = [], 0, ""
        for ch in params:
            if ch == "," and depth == 0:
                parts.append(cur.strip())
                cur = ""
                continue
            depth += ch == "("
            depth -= ch == ")"
            cur += ch
        parts.append(cur.strip())
        return parts[1:]

    def params_after(text: str, at: int) -> "tuple[str, int]":
        depth, i = 1, at
        while depth:
            depth += text[i] == "("
            depth -= text[i] == ")"
            i += 1
        return text[at:i - 1], i

    def slots(body: str) -> dict:
        out = {m.group(1): int(m.group(2))
               for m in re.finditer(r"GPAP_ROW_SET\((\w+), (\d+)\)", body)}
        if "GPAP_STATE_ROWS" in body:
            out.update(state)
        return out

    def describe(params: str, body: str) -> tuple:
        parts = split_params(params)
        rows = [re.match(r"GPAP_ROW_PARAMS\((\w+)\)", p) for p in parts]
        return ({i for i, m in enumerate(rows) if m}, [m.group(1) for m in rows if m], slots(body),
                len(parts))

    state_def = re.search(r"^#define GPAP_STATE_ROWS((?:.*\\\n)+.*)$", src, re.M).group(1)
    state = {m.group(1): int(m.group(2))
             for m in re.finditer(r"GPAP_ROW_SET\((\w+), (\d+)\)", state_def)}
    out = {}
    for m in re.finditer(_WRITTEN_OUT, src, re.M):
        params, after = params_after(src, m.end())
        body_end = src.index("\n}\n", after)
        out[m.group(2)] = describe(params, src[after:body_end])
    macros = {}
    for m in re.finditer(_KERNEL_MACRO, src, re.M):
        text = m.group(2)
        params, after = params_after(text, text.index("NAME(") + len("NAME("))
        macros[m.group(1)] = describe(params, text[after:])
    for m in re.finditer(r"^(GPAP_\w+_KERNEL)\((gpap_\w+),", src, re.M):
        out[m.group(2)] = macros[m.group(1)]
    return out


def test_the_plugs_row_marks_match_bcp_cls_row_parameters():
    """A row buffer argument is several kernel arguments, one per piece (bcp.cl, "A ROW BUFFER
    MAY COME IN PIECES"), so the plug must expand exactly the arguments bcp.cl declares as row
    buffers: a mark missing on either side shifts every argument after it, a mismatch no
    launch reports. Every kernel the plug lists marks the positions bcp.cl declares, reads the
    j-th one's rows per piece from the slot the plug fills for it, and every kernel that indexes
    rows declares at least one. No device needed."""
    plug = open(LAUNCH_RULES).read()   # the plug runs by these rules (opencl_launch.hpp)
    src = _bcp_cl()
    marks = _row_marks_in_the_plug(plug)
    declared = _row_params_in_bcp_cl(src)
    assert len(marks) >= 21, marks
    for key, want in marks.items():
        positions, names, slot_of, _ = declared["gpap_" + key.replace(".", "_")]
        assert positions == want, key
        # The plug fills prm[3 + j] for the j-th marked argument: the kernel must read its
        # rows per piece from that slot, and gather every row argument it declares.
        assert {n: slot_of.get(n) for n in names} == {n: j for j, n in enumerate(names)}, key
    unmarked = {"fill_i8", "sum_i8_to", "sum_i32_acc",     # flags and sums: no row state,
                "occ_runs", "occ_shift", "splice",         #   nor in the formula's arrays
                "clock"}                                   #   or a stamp of the clock
    for key, want in marks.items():
        assert bool(want) == (key not in unmarked), key


def test_the_plugs_row_slots_and_piece_bounds_match_bcp_cl():
    """The constants the plug and bcp.cl share, so none can move alone. The plug fills one
    rows-per-piece slot (prm[3 + j]) per row buffer and the scalars after kRowSlots of them:
    bcp.cl reads its scalars from there (GPAP_PRM_ARG) and declares at most that many row
    buffers a kernel, or a scalar would be read as rows per piece with no error. The plug asks
    at most kMaxPieces pieces, bcp.cl's bound on GPAP_PIECES. device_pieces counts kOtherArgs
    pointers beside the row buffers' pieces: the widest kernel's other buffers and its parameter
    block. And every kernel the plug lists has its mark read by the check above: an entry whose
    mark is not one of the named masks would slip past it."""
    plug = open(LAUNCH_RULES).read()   # the plug runs by these rules (opencl_launch.hpp)
    src = _bcp_cl()
    num = lambda pattern, text: int(re.search(pattern, text).group(1))  # noqa: E731
    row_slots = num(r"constexpr int kRowSlots = (\d+);", plug)
    assert row_slots == (num(r"#define GPAP_PRM_ARG (\d+)", src)
                         - num(r"#define GPAP_PRM_ROWS (\d+)", src))
    assert (num(r"constexpr int kMaxPieces = (\d+);", plug)
            == num(r"#if GPAP_PIECES < 1 \|\| GPAP_PIECES > (\d+)", src))
    declared = _row_params_in_bcp_cl(src)
    assert max(len(names) for _, names, _, _ in declared.values()) <= row_slots
    other = {fn: n_buffers - len(names) + 1 for fn, (_, names, _, n_buffers) in declared.items()}
    assert max(other.values()) == num(r"constexpr int kOtherArgs = (\d+);", plug), other
    table = plug[plug.index("kSpecs[] = {"):]
    keys = re.findall(r'\{"([a-z0-9_.]+)",', table[:table.index("};")])
    assert len(keys) == len(set(keys)) and set(keys) == set(_row_marks_in_the_plug(plug))


def _launch_sizes(plug: str, src: str) -> dict:
    """The group sizes the plug launches with and the ones bcp.cl is written for."""
    num = lambda pattern, text: int(re.search(pattern, text).group(1))  # noqa: E731
    return {
        "plug_wave": num(r"constexpr int kWaveW = (\d+);", plug),
        "cl_wave": num(r"#define GPAP_WAVE_W (\d+)", src),
        "plug_reduce": num(r"constexpr size_t kReduceGroup = (\d+);", plug),
        "cl_reduce": num(r"#define GPAP_GROUP_MAX (\d+)", src),
    }


def _declared_groups(src: str) -> dict:
    """{kernel function: whether it declares its group size (GPAP_WAVE_GROUP)}, for the kernels
    written out and for the ones a kernel macro defines (in its text before `NAME(`)."""
    out = {m.group(2): bool(m.group(1)) for m in re.finditer(_WRITTEN_OUT, src, re.M)}
    macros = {m.group(1): "GPAP_WAVE_GROUP" in m.group(2).split("NAME(")[0]
              for m in re.finditer(_KERNEL_MACRO, src, re.M)}
    for m in re.finditer(r"^(GPAP_\w+_KERNEL)\((gpap_\w+),", src, re.M):
        out[m.group(2)] = macros[m.group(1)]
    return out


def test_the_plug_launches_the_group_sizes_bcp_cl_is_written_for():
    """A WAVE kernel's rows are its work groups of GPAP_WAVE_W lanes, and a reduction sums at
    most GPAP_GROUP_MAX items: a launch of any other shape would mix rows or lose a sum without
    an error. The plug's two constants equal bcp.cl's, and exactly the kernels the plug launches
    a group a row (LANES) declare the group size (reqd_work_group_size), so a host that launches
    them otherwise is refused."""
    plug = open(LAUNCH_RULES).read()   # the plug runs by these rules (opencl_launch.hpp)
    src = _bcp_cl()
    sizes = _launch_sizes(plug, src)
    assert sizes["plug_wave"] == sizes["cl_wave"]
    assert sizes["plug_reduce"] == sizes["cl_reduce"]
    table = plug[plug.index("kSpecs[] = {"):plug.index("constexpr size_t kGroup")]
    lanes = {"gpap_" + k.replace(".", "_")
             for k in re.findall(r'\{"([a-z0-9_.]+)",\s*LANES', table)}
    declared = {fn for fn, group in _declared_groups(src).items() if group}
    assert len(lanes) >= 8 and declared == lanes, (sorted(declared ^ lanes), sorted(lanes))


# ---------------------------------------------------------------- the device clock

_FIVE_SETS = r"""
import json, os, sys
import numpy as np
from gpap.engine import _core
out = {}
try:
    f = _core.Formula.from_clauses(8, [[-1, 2], [-1, -2], [3, 4, 5], [-3, 6], [-6, -4, 7],
                                       [2, 5, 8], [-8, -5, 3]])
    eng = _core.Engine(f)
except _core.GpapError as err:
    print(json.dumps({"engine": str(err)}))
    sys.exit(0)
out["clock_hz"] = eng.clock_hz
t = np.array([[1], [2], [3], [-4], [5]], dtype=np.int32)
with eng.probe_tuples(t, batch=4) as s:
    out["conflicts"] = s.conflicts().tolist()
out["stats"] = list(eng.queue_stats())
os.environ["GPAP_QUEUE_CLOCK"] = "1"
try:
    eng.probe_tuples(t, batch=4)
    out["required"] = ""
except _core.GpapError as err:
    out["required"] = str(err)
print(json.dumps(out))
"""


def _five_sets(**env) -> dict:
    """Five sets on four pinned rows under a watchdog, in a process of its own on the OpenCL
    backend (the plug reads $GPAP_QUEUE_CLOCK once, when it lists its devices), and then the
    same call with a clock required."""
    import json
    import subprocess
    import sys
    if os.environ.get("OCLGRIND_LOG"):
        pytest.skip("a child process under Oclgrind would erase the parent's report")
    base = dict(os.environ, GPAP_BACKEND="opencl", PYTHONPATH=str(REPO_ROOT),
                GPAP_QUEUE_WATCHDOG="1", GPAP_QUEUE_SLICE="0")
    for switch in ("GPAP_KERNEL", "GPAP_QUEUE", "GPAP_CLEAN", "GPAP_QUEUE_CLOCK"):
        base.pop(switch, None)
    p = subprocess.run([sys.executable, "-c", _FIVE_SETS], cwd=REPO_ROOT, env={**base, **env},
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@opencl
def test_a_device_built_without_a_clock_keeps_the_50_ms_rule():
    """$GPAP_QUEUE_CLOCK=0 at the start compiles bcp.cl without a clock: the plug lists no
    clock stamp, so no queued launch stops early, and a call under a watchdog keeps the clock's
    rule (five sets on four rows: four, then one), however short a slice it is given; a call
    that then requires a clock is refused, naming the switch, which only a device without one
    does, and the engine reports no clock. Any other value of the switch refuses the device."""
    got = _five_sets(GPAP_QUEUE_CLOCK="0")
    assert got.get("clock_hz") == 0.0, got
    assert got.get("conflicts") == [[1]] and got["stats"] == [2, 5], got
    assert "GPAP_QUEUE_CLOCK=1" in got["required"], got
    bad = _five_sets(GPAP_QUEUE_CLOCK="bogus")
    assert "GPAP_QUEUE_CLOCK" in bad.get("engine", ""), bad


@opencl
def test_pocl_has_no_clock_and_keeps_the_50_ms_rule():
    """PoCL's CPU device has a kernel clock (cl_khr_kernel_clock), but OpenCL does not state its
    rate, and gpap uses a clock only where the rate is stated (issue 100). So the plug compiles
    bcp.cl without one: the engine reports no clock, a call under a watchdog keeps the clock's
    rule however short a slice it is given (five sets on four rows: four, then one), and a call
    that requires a clock is refused. Fails if PoCL gets a clock again."""
    probe = _five_sets()
    if "PoCL" not in _engine("opencl", _core.Formula.from_clauses(2, [[1, 2]])).device_name:
        pytest.skip("needs PoCL")
    assert probe.get("clock_hz") == 0.0, probe
    assert probe.get("conflicts") == [[1]] and probe["stats"] == [2, 5], probe
    assert "GPAP_QUEUE_CLOCK=1" in probe["required"], probe



# ---------------------------------------------------------------- the int64 word without atomics

_WORD64_CALLS = r"""
import json, random
import numpy as np
from gpap.engine import _core
from tests.support import decision_matrix, random_assumptions, random_cnf
out = {k: [] for k in ("mode", "apply", "checks", "probes", "vivify", "queued", "refused",
                       "scalar_checks", "scalar_probes", "scalar_queued", "walk", "prefix",
                       "unsound", "fixpoint")}
rng = random.Random(125)
try:
    for nv, nc in ((14, 40), (20, 70), (26, 90), (400, 2400)):   # the last past WAVE's 2,048
        clauses = random_cnf(rng, nv, nc, kmin=2, kmax=4)
        f = _core.Formula.from_clauses(nv, clauses)
        eng = _core.Engine(f, force_shift=32)                     # the core picks the kernel
        sets = random_assumptions(rng, nv, 32, wmin=1, wmax=4)
        eng.reset(len(sets))
        out["mode"].append(eng.mode)
        eng.apply(decision_matrix(sets))
        c = eng.flags()[1]
        asg = eng.rows_assignment(np.arange(len(sets), dtype=np.int32))
        out["apply"].append([c.astype(int).tolist(),
                             [None if bad else a.tolist() for a, bad in zip(asg, c)]])
        lits = np.array([x for s in sets for x in s], np.int32)
        off = np.cumsum([0] + [len(s) for s in sets]).astype(np.int64)
        c, p, _, _ = eng.check_sets(lits, off, chunk=8)           # more sets than rows: queued
        out["checks"].append([c.astype(int).tolist(), np.where(c, -1, p).tolist()])
        queued = [eng.queue_mode()]
        with eng.probe_combinations(None, 1, batch=8) as s:
            out["probes"].append(sorted(s.conflicts().reshape(-1).tolist()))
        out["queued"].append(queued + [eng.queue_mode()])
        long = [cl for cl in clauses if len(cl) >= 3]
        vl = np.array([x for cl in long for x in cl], np.int32)
        vo = np.cumsum([0] + [len(cl) for cl in long]).astype(np.int64)
        scalar = _core.Engine(f, force_shift=32, mode="scalar")
        out["clock_hz"] = scalar.clock_hz
        # window 2: the clauses have 3 and 4 literals, and one that fits the window shares nothing
        out["vivify"].append(scalar.vivify(vl, vo, window=2)[0].astype(int).tolist())
        # Pinned, the queue runs its scalar kernel: every queued build of the word.
        c, p, _, _ = scalar.check_sets(lits, off, chunk=8)
        out["scalar_checks"].append([c.astype(int).tolist(), np.where(c, -1, p).tolist()])
        with scalar.probe_combinations(None, 1, batch=8) as s:
            out["scalar_probes"].append(sorted(s.conflicts().reshape(-1).tolist()))
        out["scalar_queued"].append(scalar.queue_mode())
        out["walk"].append(scalar.vivify(vl, vo, window=1)[0].astype(int).tolist())
        out["prefix"].append(scalar.vivify(vl, vo, prefix=True)[0].astype(int).tolist())
        scalar.reset(len(sets))
        scalar.apply(decision_matrix(sets))
        scalar.selection_set(0, list(range(len(sets))))
        out["unsound"].append(scalar.check_sound(0))
        with scalar.probe_fixpoint(batch=8) as s:           # its probe kernel, and the rebase
            out["fixpoint"].append(sorted(s.conflicts().reshape(-1).tolist()))
        def wave():
            w = _core.Engine(f, force_shift=32, mode="wave")
            w.reset(len(sets))
            w.apply(decision_matrix(sets))
        for call in (wave, lambda: eng.vivify(vl, vo)):
            try:
                call()
                out["refused"].append("")
            except _core.GpapError as err:
                out["refused"].append(str(err))
except _core.GpapError as err:
    out = {"engine": str(err)}
print(json.dumps(out))
"""


def _word64_calls(**env) -> dict:
    """`_WORD64_CALLS` in a process of its own on the OpenCL backend: the plug reads
    $GPAP_OPENCL_INT64_ATOMICS once, when it lists its devices."""
    import json
    import subprocess
    import sys
    if os.environ.get("OCLGRIND_LOG"):
        pytest.skip("a child process under Oclgrind would erase the parent's report")
    base = dict(os.environ, GPAP_BACKEND="opencl", PYTHONPATH=str(REPO_ROOT))
    for switch in ("GPAP_KERNEL", "GPAP_QUEUE", "GPAP_CLEAN", "GPAP_SHIFT", "GPAP_MEM_LIMIT",
                   "GPAP_OPENCL_MAX_BUFFER", "GPAP_OPENCL_INT64_ATOMICS", "GPAP_QUEUE_CLOCK",
                   "GPAP_QUEUE_WATCHDOG", "GPAP_QUEUE_SLICE"):
        base.pop(switch, None)
    p = subprocess.run([sys.executable, "-c", _WORD64_CALLS], cwd=REPO_ROOT,
                       env={**base, **env}, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@opencl
def test_the_int64_word_without_64_bit_atomics_answers_alike():
    """$GPAP_OPENCL_INT64_ATOMICS=0 builds the int64 word's program as a device without
    cl_khr_int64_base_atomics has it, which no device the suite runs on lacks: only the scalar
    kernels. Each of them then gives the answers of the program with the atomics: propagation,
    checks and probes in chunks (the queue having no WAVE kernel for them, the core dispatches
    scalar where it would pick WAVE), and with the scalar kernel pinned the queued check, probe
    sweep, the three vivify rules, the soundness check and the fixpoint's probes and folds, and
    on a device with a clock their builds that stop (one set a launch). A pinned WAVE kernel and
    a vivify left to the queue's choice are refused, by name and with the pin to use. 1 keeps
    the atomics, as the switch unset does, and any other value refuses the device. Fails if that
    program does not compile, lacks a kernel, or answers otherwise."""
    have = _word64_calls(GPAP_OPENCL_INT64_ATOMICS="1")
    assert "engine" not in have, have["engine"]
    if "cl_khr_int64_base_atomics" in have["refused"][0]:
        pytest.skip("the device has no 64-bit atomics: both programs would be the one tested")
    assert have["mode"] == ["scalar"] * 3 + ["wave"], have["mode"]
    assert have["queued"] == [["wave", "wave"]] * 4 and not any(have["refused"]), have
    lack = _word64_calls(GPAP_OPENCL_INT64_ATOMICS="0")
    assert "engine" not in lack, lack["engine"]
    answers = ("apply", "checks", "probes", "vivify", "scalar_checks", "scalar_probes", "walk",
               "prefix", "unsound", "fixpoint")
    for calls in answers:
        assert lack[calls] == have[calls], calls
    assert lack["mode"] == ["scalar"] * 4 and lack["queued"] == [[None, None]] * 4, lack
    assert lack["scalar_queued"] == have["scalar_queued"] == ["scalar"] * 4
    assert any(have["fixpoint"]), "a fixpoint folds: the rebase runs"
    if have["clock_hz"] > 0:                         # the builds that stop, one set a launch
        stop = dict(GPAP_QUEUE_CLOCK="1", GPAP_QUEUE_WATCHDOG="1", GPAP_QUEUE_SLICE="0")
        have_stop = _word64_calls(GPAP_OPENCL_INT64_ATOMICS="1", **stop)
        lack_stop = _word64_calls(GPAP_OPENCL_INT64_ATOMICS="0", **stop)
        for calls in answers:
            assert lack_stop[calls] == have_stop[calls] == have[calls], calls
    wave, vivify = lack["refused"][0::2], lack["refused"][1::2]
    assert all("cl_khr_int64_base_atomics" in w and "GPAP_KERNEL=scalar" in w for w in wave), wave
    assert all("GPAP_KERNEL=scalar" in v for v in vivify), vivify
    bad = _word64_calls(GPAP_OPENCL_INT64_ATOMICS="no")
    assert "GPAP_OPENCL_INT64_ATOMICS" in bad.get("engine", ""), bad
