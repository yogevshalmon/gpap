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

from gpap.gate.generate import (chain_resolvent, deep_fold, failed_chain,  # noqa: F401
                                implied_clauses, long_implied_clauses, planted_clauses,
                                planted_model, random_assumptions, random_cnf)
from gpap.gate.reference import lit_idx
from tests.conftest import REPO_ROOT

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
# (gpap/gate/generate.py holds the generators, which `gpap gate` draws its formulas with)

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
