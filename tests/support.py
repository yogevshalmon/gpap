"""Helpers shared across the test suite: random formulas, exact oracles, and the C++ examples.

Literals are DIMACS (`+v` / `-v`, 1-based) unless a name says "index" (the engine's `2(v-1)`
encoding, `tests.reference.bcp.lit_idx`).
"""
import contextlib
import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import REPO_ROOT
from tests.reference.bcp import lit_idx, ref_bcp

#: The device number every engine test runs on, of the backend $GPAP_BACKEND names; tests that
#: need one are skipped without it (conftest.py).
DEV = 0


# ---------------------------------------------------------------- memory the test owns on CUDA

@contextlib.contextmanager
def cuda_alloc(nbytes: int):
    """`nbytes` of CUDA device memory on device 0 that the TEST owns, allocated through the
    driver library in the device's primary context, the one libgpap uses; yields its address
    and frees it after the block. GPAP's ledger does not count it: to the engine it is another
    program's memory, or a caller's own (the `_dev` entry points read such a pointer)."""
    cu = ctypes.CDLL(os.environ.get("GPAP_CUDA_LIB") or "libcuda.so.1")
    cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
    dev, ctx, ptr = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_uint64()
    assert cu.cuInit(0) == 0 and cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
    assert cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) == 0
    try:
        assert cu.cuCtxSetCurrent(ctx) == 0
        rc = cu.cuMemAlloc_v2(ctypes.byref(ptr), max(int(nbytes), 1))
        assert rc == 0, f"cuMemAlloc of {nbytes:,} bytes failed ({rc})"
        try:
            yield ptr.value
        finally:
            cu.cuMemFree_v2(ptr.value)
    finally:
        cu.cuDevicePrimaryCtxRelease(dev)


@contextlib.contextmanager
def on_cuda(arr, offset: int = 0):
    """`arr` as int32 in CUDA device memory the test owns, starting `offset` bytes past an
    allocation's (256-byte aligned) start; yields its address, as a caller of
    gpap_engine_apply_dev or _trajectory_dev would pass it."""
    a = np.ascontiguousarray(arr, dtype=np.int32)
    cu = ctypes.CDLL(os.environ.get("GPAP_CUDA_LIB") or "libcuda.so.1")
    cu.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    with cuda_alloc(a.nbytes + offset) as base:
        if a.nbytes:
            assert cu.cuMemcpyHtoD_v2(base + offset, a.ctypes.data, a.nbytes) == 0
        yield base + offset


# ---------------------------------------------------------------- GPU backends

@contextlib.contextmanager
def use_backend(name):
    """Engines created inside the block run on backend `name` ("cuda" | "opencl"). The backend
    is read from `$GPAP_BACKEND` when an engine is CREATED and is fixed for its life, so engines
    of both backends can be built in turn and then used side by side."""
    saved = os.environ.get("GPAP_BACKEND")
    os.environ["GPAP_BACKEND"] = name
    try:
        yield
    finally:
        if saved is None:
            del os.environ["GPAP_BACKEND"]
        else:
            os.environ["GPAP_BACKEND"] = saved


def pin_check_chunks(monkeypatch, rows):
    """Every `BCPEngine.check_sets` call runs `rows` rows of engine state a launch. The faces let
    the core size their chunks, so a test that must cross a chunk boundary pins them here."""
    from gpap.engine.bcp_engine import BCPEngine
    real = BCPEngine.check_sets
    monkeypatch.setattr(BCPEngine, "check_sets", lambda self, lits, off, **kw: real(
        self, lits, off, **{**kw, "chunk": rows}))


# ---------------------------------------------------------------- random formulas

def random_cnf(rng, nv, nc, kmin=1, kmax=4):
    """`nc` clauses of kmin..kmax distinct variables with random polarity; `rng` is a
    `random.Random`.

    `kmin` decides what the formula is good for. At kmin=1 a formula of any size almost always
    holds a contradictory pair of unit clauses, so it is UNSAT before a single decision. kmin=2
    gives real implication chains without that, and kmin=3 at a low clause ratio leaves
    solutions to find."""
    out = []
    for _ in range(nc):
        vs = rng.sample(range(1, nv + 1), rng.randint(min(kmin, nv), min(kmax, nv)))
        out.append([v if rng.random() < 0.5 else -v for v in vs])
    return out


def random_assumptions(rng, nv, n, wmin=0, wmax=4):
    """`n` assumption sets of wmin..wmax distinct variables, random polarity."""
    return [[v if rng.random() < 0.5 else -v
             for v in rng.sample(range(1, nv + 1), rng.randint(min(wmin, nv), min(wmax, nv)))]
            for _ in range(n)]


def planted_model(rng, nv):
    """A random model of variables 1..nv, as {v: bool}."""
    return {v: rng.random() < 0.5 for v in range(1, nv + 1)}


def planted_clauses(rng, nv, n, lens, model, among=None):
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


def failed_chain(rng, links, noise):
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
    model = planted_model(rng, nv)
    for v in p:
        model[v] = False
    clauses += planted_clauses(rng, nv, noise, [2, 3, 4], model, among=perm[2 * links:])
    rng.shuffle(clauses)
    return nv, clauses, p


def deep_fold(rng):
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
    clauses += planted_clauses(rng, 199, 200, [3], model)
    return 199, clauses


def implied_clauses(rng, formula, nv, n):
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


def chain_resolvent(rng, formula, size):
    """The resolvent of a chain of `formula`'s clauses, grown to `size` literals or more: start
    from one clause, then again and again take a literal l of the resolvent and a clause that
    holds -l and whose other variables are new to the chain, and put that clause's other
    literals in l's place. Resolution is sound, so the formula implies the resolvent.

    Why vivification mostly keeps it: the clauses used form a tree, joined at the resolved
    literals, and every literal of the resolvent sits in exactly one of them. With one literal
    of the resolvent true and the others false, each clause of the tree but the one holding the
    true literal is left with the one literal that leads toward it, and forces it: nothing is
    falsified. So a test of the walk conflicts only through the formula's other clauses, which a
    sparse formula makes rare. With every literal false no clause is left to absorb the forcing,
    and unit propagation reaches a conflict.

    Returns (resolvent, leaf pivots, the chain's variables), or None where the chain cannot
    grow that far. A leaf pivot is a resolved literal l whose clause's other literals all
    reached the resolvent: with l put back in the clause, those literals false force l false."""
    by_lit = {}
    for ci, c in enumerate(formula):
        if len({abs(x) for x in c}) == len(c):          # a variable twice: not a chain link
            for l in c:
                by_lit.setdefault(l, []).append(ci)
    start = rng.choice(sorted({ci for cis in by_lit.values() for ci in cis}))
    res = list(formula[start])
    seen = {abs(l) for l in res}
    used = {start}
    steps = []                                          # (resolved literal, literals put in)
    while len(res) < size:
        links = [(l, ci) for l in res for ci in by_lit.get(-l, ())
                 if ci not in used and not ({abs(x) for x in formula[ci]} - {abs(l)}) & seen]
        if not links:
            return None
        l, ci = rng.choice(links)
        added = [x for x in formula[ci] if x != -l]
        res.remove(l)
        res += added
        seen |= {abs(x) for x in added}
        used.add(ci)
        steps.append((l, added))
    return res, [l for l, added in steps if all(x in res for x in added)], seen


def long_implied_clauses(rng, formula, nv, n, lo=20, hi=60, pads=2, back=2):
    """`n` clauses of lo..hi literals that `formula` implies and that keep most of their
    literals under vivification, with a few to lose: the resolvent of a chain of the formula's
    clauses (chain_resolvent, which says why it stays), `pads` literals over variables outside
    the chain, and `back` of the chain's leaf pivots, shuffled. A superset of an implied
    clause is implied.

    What the extra literals are for, by the chain alone: the walk removes a pad (the resolvent
    false is a conflict), and a leaf pivot either goes or stays in place of its clause's
    literals, as their order has it; the prefix rule drops a leaf pivot that comes after its
    clause's literals, and ends the clause at the resolvent's last literal, which the others
    force true. The formula's other clauses, and two extra literals together, can change any
    one of these: a test takes its answer from the reference, and asserts only how often
    literals stay. `formula` must be sparse and wide enough for chains this long."""
    out = []
    for _ in range(1000 * n):
        if len(out) == n:
            break
        got = chain_resolvent(rng, formula, rng.randint(lo, hi) - pads - back)
        if got is None:
            continue
        res, leaf_pivots, chain_vars = got
        if len(leaf_pivots) < back or not lo <= len(res) + pads + back <= hi:
            continue
        outside = [v for v in range(1, nv + 1) if v not in chain_vars]
        c = res + [v if rng.random() < 0.5 else -v for v in rng.sample(outside, pads)]
        c += rng.sample(leaf_pivots, back)
        rng.shuffle(c)
        out.append(c)
    assert len(out) == n, "the formula has no chains this long: make it wider or less sparse"
    return out


def decision_matrix(sets):
    """Assumption sets -> the engine's (n, L) int32 literal-index matrix, padded with -1."""
    L = max(1, max((len(s) for s in sets), default=1))
    d = np.full((len(sets), L), -1, dtype=np.int32)
    for i, s in enumerate(sets):
        for j, lit in enumerate(s):
            d[i, j] = lit_idx(lit)
    return d


# ---------------------------------------------------------------- exact oracles

def enumerate_projections(clauses, support, limit=None):
    """Every assignment to `support` (1-based variables) that extends to a model, as 0/1
    tuples ordered like `support`. Exact: CaDiCaL with blocking clauses, until UNSAT or
    `limit` projections."""
    from pysat.formula import CNF
    from pysat.solvers import Solver
    out = set()
    with Solver(name="cadical195", bootstrap_with=CNF(from_clauses=clauses)) as s:
        while (limit is None or len(out) < limit) and s.solve():
            m = set(s.get_model())
            out.add(tuple(1 if v in m else 0 for v in support))
            s.add_clause([-v if v in m else v for v in support])
    return out


def rows_satisfy(bits, clauses):
    """Does every row satisfy every clause? Row column j is variable j+1 (1 = TRUE)."""
    return all(any((row[abs(lit) - 1] == 1) == (lit > 0) for lit in cl)
               for row in bits for cl in clauses)


# ---------------------------------------------------------------- the C++ example binaries

def example_binary(name):
    """An example binary in whichever build tree holds it: `$GPAP_BUILD_DIR`, `build/` or
    `cpp/build/`, the same trees `_core.py` searches for the library."""
    trees = [Path(os.environ["GPAP_BUILD_DIR"])] if os.environ.get("GPAP_BUILD_DIR") else []
    trees += [Path(REPO_ROOT) / "build", Path(REPO_ROOT) / "cpp" / "build"]
    return next((t / name for t in trees if (t / name).exists()), trees[0] / name)


SAMPLE_BIN = example_binary("gpap_sample")


def need_binary(binary):
    if not binary.exists():
        pytest.skip(f"{binary.name} not built (scripts/build_core.sh)")


def parse_dimacs(path):
    """-> (num_vars, clauses, the `c ind` support or None). Independent of the engine's parser
    on purpose: the C++ tests check the engine against it."""
    clauses, support, nv = [], [], None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line.startswith("c ind"):
            support += [int(t) for t in line[5:].split() if t not in ("", "0")]
        elif line.startswith("p cnf"):
            nv = int(line.split()[2])
        elif line and not line.startswith(("c", "p", "%")):
            lits = [int(t) for t in line.split() if t != "0"]
            if lits:
                clauses.append(lits)
    return nv, clauses, (support or None)


def run_sample_example(cnf, workdir, n=2000, seed=7, k=0):
    """Run `gpap_sample`; -> (solution rows as DIMACS literals, its stdout).

    `k` pins the batch. Unpinned it is sized from live free VRAM, which is not part of the seed,
    so a count compared across processes needs both sides pinned."""
    workdir.mkdir(parents=True, exist_ok=True)
    out = workdir / "sols.txt"
    cmd = [str(SAMPLE_BIN), str(cnf), str(n), str(seed), str(out)]
    if k:
        cmd += ["--k", str(k)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, f"gpap_sample failed:\n{r.stdout}\n{r.stderr}"
    rows = [[int(t) for t in ln.split()] for ln in out.read_text().splitlines() if ln.strip()]
    return rows, r.stdout
