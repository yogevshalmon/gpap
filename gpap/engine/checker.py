"""AssumptionChecker — the batched-assumption entry point, with no batch size in sight: entry
point 1 (K independent assumption sets, one BCP fixpoint each, one launch), fronted by an API that
asks for nothing but the sets. The chunk loop lives in the CORE (`gpap_check_sets`,
cpp/src/check.cpp), so validation, chunk sizing and padding are defined once; this module marshals
— flatten, raise a ValueError before any GPU work, return numpy arrays in INPUT ORDER.
"""
import os

import numpy as np

from gpap.engine.formula import CnfFormula, ext_assumptions
from gpap.engine.bcp_engine import BCPEngine
from gpap.engine.device import resolve_device


def _host_available_bytes() -> int:
    """Memory the host can still give (Linux's MemAvailable), else its physical memory."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def _flatten(assumptions: ext_assumptions, num_vars: int):
    """(flat DIMACS literals, per-set lengths, (n+1,) offsets) — VALIDATED, vectorised. An
    out-of-range literal becomes an index past the end of its row's assignment bitmap, and the
    kernel's `atomic_or` then writes into a LATER row's words, undetectably; literal 0 maps to
    index -1, which the kernel reads as PADDING, so `[[0]]` would quietly mean "no assumptions".
    Validating HERE keeps the documented ValueError contract, and the flat form is the ABI's."""
    lens = np.fromiter((len(s) for s in assumptions), dtype=np.int64, count=len(assumptions))
    flat = np.fromiter((lit for s in assumptions for lit in s), dtype=np.int64,
                       count=int(lens.sum()))
    if flat.size:
        bad = (flat == 0) | (np.abs(flat) > num_vars)
        if bad.any():
            raise ValueError(f"assumption literal out of range: {int(flat[bad][0])} "
                             f"(formula has {num_vars} variables; literals are DIMACS, "
                             f"1..{num_vars} or -1..-{num_vars}, never 0)")
    off = np.zeros(len(lens) + 1, dtype=np.int64)
    np.cumsum(lens, out=off[1:])
    return flat.astype(np.int32), lens, off


class AssumptionChecker:
    """Check assumption sets against a CNF formula, K of them per GPU launch (libgpap on CUDA, or
    on an OpenCL device under GPAP_BACKEND=opencl; there is no CPU path on the cuda backend).

        checker = AssumptionChecker("formula.cnf")                # or .from_clauses(nv, clauses)
        r = checker.check_assumptions([[1, -2, 3], [-1, 2]])
        r["conflict"]            # (n,) bool — did this set falsify a clause?

    The formula may be replaced after construction; the engine is built on first use and reused.
    `device` is a device number of the backend $GPAP_BACKEND names (None is 0).
    """

    def __init__(self, cnf_file: "str | None" = None, device: "int | None" = None):
        self._device = resolve_device(device)
        self._formula = CnfFormula()
        self._engine: BCPEngine | None = None
        self._engine_key = None
        if cnf_file is not None:
            self._formula.parse_cnf_file(cnf_file)

    @classmethod
    def from_clauses(cls, num_vars: int, clauses: list,
                     device: "int | None" = None) -> "AssumptionChecker":
        """Build straight from a clause list (DIMACS literals), as the C++ face does."""
        ck = cls(device=device)
        ck._formula.init_formula(int(num_vars), clauses)
        return ck

    @property
    def formula(self) -> CnfFormula:
        return self._formula

    @property
    def device(self) -> int:
        return self._device

    @property
    def engine(self) -> BCPEngine:
        """The underlying engine, built once and reused (rebuilding per call would re-upload the
        occurrence CSR and re-run the unit flush), keyed on the formula's core handle. The engine
        of a formula that was replaced goes before the new one is built: idle, it may hold most of
        a memory limit in rows (gpap_engine_trim)."""
        key = id(self._formula.core)
        if self._engine is None or self._engine_key != key:
            self._engine = None
            self._engine = BCPEngine(self._formula, device=self._device)
            self._engine_key = key
        return self._engine

    def chunk_size(self, n_sets: int, max_lits: int = 1) -> int:
        """Assumption sets one launch holds when the call returns assignments or clause counts
        (flags alone run on the queue, docs/ENGINE.md §6b). A binding of the core's
        `gpap_check_chunk_size`: per-row state plus the (K, L) int32 decision matrix only this
        entry point allocates, read against LIVE free memory and bounded by the batch cap."""
        return self.engine.check_chunk_size(n_sets, max_lits)

    def check_assumptions(self, assumptions: ext_assumptions, *, assignments: bool = False,
                          sat_count: bool = False) -> dict:
        """Propagate every assumption set to a BCP fixpoint, independently. `assumptions` is any
        number of sets, each a list of DIMACS literals (+v = TRUE, -v = FALSE), split into
        GPU-sized chunks by the core; results come back in INPUT ORDER. Returns a dict, always
        with `conflict` (n,) bool — the set and its implications falsify a clause — and
        `num_propagated` (n,) int32; plus, on request, `assignment` (n, 2N) int8, 1 where the
        literal is true, v at column 2(v-1) and -v at 2(v-1)+1, and `sat_count` (n, M) int32, the (n, ·)-shaped fields that make a big call expensive.

        Which fields are SPECIFIED: `conflict` is exact for every set, and so is everything else
        for a set that does NOT conflict, since BCP fixpoints are confluent. For a set that DOES
        conflict, propagation stopped as soon as some clause emptied and which got there first
        depends on the order, so the other fields are a snapshot — they move with anything that
        changes propagation order, the chunk count included. Raises ValueError on a literal
        outside 1..N / -1..-N, 0 included.
        """
        n = len(assumptions)
        M, nv = self._formula.num_clauses, self._formula.num_vars
        # Refuse a result that cannot fit BEFORE any GPU work: chunking cannot shrink the
        # caller's own (n, ·) request.
        result_bytes = (2 * nv if assignments else 0) + (4 * M if sat_count else 0)
        if n and result_bytes:
            self._check_result_fits(n, result_bytes, assignments, sat_count)
        if n == 0:                     # nothing to check: no engine, no launch, right shapes
            out = {"conflict": np.zeros(0, dtype=bool),
                   "num_propagated": np.zeros(0, dtype=np.int32)}
            if assignments:
                out["assignment"] = np.zeros((0, 2 * nv), dtype=np.int8)
            if sat_count:
                out["sat_count"] = np.zeros((0, M), dtype=np.int32)
            return out

        flat, _lens, off = _flatten(assumptions, nv)
        # The core sizes the chunks, or its queue for a flags-only call, as for the C++ face:
        # the results are host arrays, so nothing on the device competes with the rows.
        conflict, prop, assign, sat = self.engine.check_sets(
            flat, off, assignments=assignments, sat_count=sat_count)
        out = {"conflict": conflict, "num_propagated": prop}
        if assignments:
            out["assignment"] = assign
        if sat_count:
            out["sat_count"] = sat
        return out

    def _result_budget(self) -> int:
        """Bytes the result arrays may take: four fifths of the memory the host can still give,
        the rest left to everything else. They are host arrays on every backend."""
        return int(_host_available_bytes() * 0.8)

    def _check_result_fits(self, n: int, row_bytes: int, assignments: bool, sat_count: bool):
        """Refuse a request whose RESULT cannot fit in host memory, before spending GPU time:
        chunking bounds the work but not the (n, 2N) / (n, M) arrays the caller asked for."""
        want = n * row_bytes
        budget = self._result_budget()
        if want <= budget:
            return
        asked = " + ".join(k for k, on in (("assignments", assignments),
                                           ("sat_count", sat_count)) if on)
        raise MemoryError(
            f"{asked} for {n:,} assumption sets needs {want / 2**30:.1f} GiB, but only "
            f"{budget / 2**30:.1f} GiB of host memory is available. Check the sets in "
            f"batches, or drop the flag — 'conflict' and 'num_propagated' are ~5 bytes/set and "
            f"scale to any number of sets.")
