"""BCPEngine — the K-parallel packed BCP engine, the Python face of the C++ core (libgpap):
marshalling and numpy accessors over `gpap.engine._core`. The core writes every result to host
memory, so every accessor returns a numpy array, as the C++ face returns vectors.

State layout (identical to the C core, docs/ENGINE.md): one packed clause word (K, num_long), int32
or int64, for LENGTH >= 3 clauses only, low SHIFT bits = sat_count and high bits = the modular SUM of the
surviving literal indices (at sat_count == 1 that field IS the forced literal); an assignment
BITMAP (K, ceil(2N/32)) int32 where l and ~l share a word, which is what makes the kernels'
one-atomic dedup/contradiction work; and the post-units-flush cache, broadcast-restored by
`reset(K)`. Two entry points (`apply_and_propagate`, `run_trajectory`) plus accessors; hot paths
use the SELECTION api, which keeps completion and soundness tests on the GPU.
"""
import numpy as np

from gpap.engine import _core
from gpap.engine.calibrate import dispatch_mode
from gpap.engine.device import resolve_device
from gpap.engine.formula import CnfFormula


def make_assumption_matrix(assumptions_lit_indices: list[list[int]]) -> np.ndarray:
    """list[list[int]] -> the (K, L) int32 decision matrix apply_and_propagate takes, L the
    longest set and -1 the pad. Build it once, before any timed path."""
    K = len(assumptions_lit_indices)
    L = max((len(lits) for lits in assumptions_lit_indices), default=0)
    m = np.full((K, L), -1, dtype=np.int32)
    for k, lits in enumerate(assumptions_lit_indices):
        m[k, :len(lits)] = lits
    return m


def core_available() -> bool:
    """Whether libgpap loads. One of another version than these bindings raises
    `LibraryVersionError` instead, with the way to rebuild it."""
    return _core.available()


class BCPEngine:
    """Packed-state BCP over K independent rows, on the C++ core.

        eng = BCPEngine(formula); eng.reset(K)   # occ + packed init + flush cache, then K rows
        eng.apply_and_propagate(dec)             # (K,L) int32 lit indices, -1 pad; ONE launch
        eng.run_trajectory(order, n_support, B, seed, soft=...)   # sampling loop, ONE launch
        mid = eng.make_pair_mask(support_mask); n = eng.select_complete(mid, slot=0)

    Setting literal l TRUE decrements the packed word of every clause in occ[l] (CSR lists of the
    NEGATED literal) and subtracts ~l from its remaining-literal sum field; sat==1 forces the
    literal the sum field holds, sat==0 conflicts the row. No clause scanning, ever.
    """

    def __init__(self, formula: CnfFormula, *, device: "int | None" = None,
                 force_shift: int = 0, mode: "str | None" = None):
        """`device` is a device number of the backend $GPAP_BACKEND names (None is 0). `mode`:
        None means "auto", which picks the propagate kernel per `reset(K)` (see `plan_for`);
        "scalar" is the serial-trail kernel, "wave" the warp-wide one, and naming either PINS
        it, as does $GPAP_KERNEL. Auto is resolved IN THE CORE on every `gpap_engine_reset`, so
        the dispatch reaches every consumer; same fixpoints either way. `force_shift` pins
        the packed word's layout (`_core.Engine`); 0 is the formula's own."""
        self._formula = formula
        self._device = resolve_device(device)
        self._core = _core.Engine(formula.core, device=self._device, mode=mode,
                                  force_shift=force_shift)
        self._mode = self._core.requested_mode


    def set_mode(self, mode: str) -> None:
        """PIN the propagate kernel variant ("scalar" | "wave"), disabling auto-dispatch; both
        reach the same fixpoints, so it is a pure launch-flag change. Pin one for a MEASUREMENT."""
        self._core.set_mode(mode)
        self._mode = mode

    @property
    def auto_dispatch(self) -> bool:
        """True while no kernel is pinned — by the constructor, `$GPAP_KERNEL` or `set_mode`. A
        caller about to pin one of its own checks this first, so it never overrides an explicit
        pin; answered by the CORE, where the env override is read."""
        return self._core.auto_dispatch

    def plan_for(self, K: int) -> str:
        """The propagate kernel a chunk of K rows will run — PURE, since `reset(K)` applies it.
        Returns a pinned mode verbatim, $GPAP_KERNEL included. The rule is asked of the backend
        $GPAP_BACKEND names now: this engine's, unless the variable changed since it was made."""
        if self.auto_dispatch:
            return dispatch_mode(self.num_clauses, int(K), self._device)
        return self._core.mode

    @property
    def mode(self) -> str:
        return self._core.mode

    @property
    def shift(self) -> int:
        return self._core.shift

    @property
    def num_vars(self) -> int:
        return self._core.num_vars

    @property
    def num_clauses(self) -> int:
        return self._core.num_clauses

    @property
    def num_long(self) -> int:
        """STATE (length >= 3) clauses — what one row's packed words cost. Feed THIS to the K
        model, not num_clauses: binaries and units carry no per-row state."""
        return self._core.num_long

    @property
    def device(self) -> int:
        return self._device

    @property
    def K(self) -> int:
        """Rows the engine holds state for. Read from the CORE, never mirrored: the sampling
        loop resets inside libgpap, so a local mirror would read 0 after a run."""
        return self._core.K

    @property
    def mem_held(self) -> int:
        """Device bytes this engine holds now: its formula, its rows and its call buffers."""
        return self._core.mem_held

    @property
    def batch_bound(self) -> "str | None":
        """What set the last batch: "cap", "memory", "limit", "grant", "buffer", "work",
        "useful" or "pin" (docs/ENGINE.md §7); None before any sizing."""
        return self._core.batch_bound

    def trim(self) -> None:
        """Give the rows back and keep the formula: another engine on the device then sizes as
        if this one held none. The next reset takes them again; `K` reads 0 until then."""
        self._core.trim()

    def reset(self, K: int) -> None:
        """Reset K rows to the cached post-units-flush state (allocations reused when K matches),
        resolving the propagate kernel for that batch when the mode is "auto" — in the core, so
        the dispatch reaches every consumer of the ABI."""
        self._core.reset(K)

    def apply_and_propagate(self, decisions) -> None:
        """Apply a (K, L) decision matrix of literal indices (-1 = padding; any integer dtype,
        taken as int32) and BCP to fixpoint in ONE launch (entry point 1). Duplicates are
        skipped; l/~l pairs and decisions contradicting the assignment conflict the row."""
        d = np.ascontiguousarray(decisions, dtype=np.int32)
        if d.ndim == 1:
            d = d.reshape(1, -1)
        if d.size == 0:
            return
        self._core.apply(d)

    def check_sets(self, lits, offsets, *, chunk: int = 0, assignments: bool = False,
                   sat_count: bool = False) -> tuple:
        """Entry point 1, batched: any number of assumption sets (flattened DIMACS literals +
        (n+1,) offsets), run by the CORE (cpp/src/check.cpp, one loop for every face) and
        returned in input order as numpy arrays. `chunk` is the rows of engine state a launch
        uses, <= 0 sizes it; flags only, the sets run on the queue (_core.Engine.check_sets)."""
        return self._core.check_sets(lits, offsets, chunk=chunk, assignments=assignments,
                                     sat_count=sat_count)

    def vivify(self, lits, offsets, *, window: int = 0, prefix: bool = False,
               seconds: float = 0.0, mark: int = 0,
               replace=()) -> "tuple[np.ndarray, _core.VivifyStats]":
        """Shorten clauses the formula implies (a solver's learned clauses, say): any number of
        clauses, flattened DIMACS literals + (n+1,) offsets as `check_sets` takes sets, run by
        the CORE (`gpap_vivify`, cpp/src/check.cpp, one loop for every face). Returns `(keep,
        stats)`: `keep` is (offsets[-1],) bool in input order, False where the literal goes, and
        `stats` a `VivifyStats` (clauses asked and walked, tests, literals assumed and removed,
        clauses shortened, seconds, `stopped`). A literal goes when "it true, every other literal
        still in the clause false" propagates to a conflict (the walk, in the order given), so a
        clause less those literals is still implied, and it keeps at least one. The defaults
        are the core's: `window` 0 is its default window (the walk's tests share one base
        propagation among that many positions; 1 = none shared; the flags are the same at
        every window), `prefix` True runs the prefix rule instead (one pass a clause, usually a
        weaker result, also sound; on one clause either rule may keep fewer literals), and `seconds` > 0 is a budget: the clauses it did not reach keep
        every literal and `stats.stopped` is "deadline". The call runs on the queue and leaves
        the engine as a flags-only `check_sets` does. It raises where the queue cannot engage:
        GPAP_QUEUE=0, GPAP_CLEAN=0, or a formula whose own units conflict.

        Two options act on the engine's own clauses, which `clause_ids` names. `mark`, a number
        above 0 of the caller's, goes on every clause of three or more literals the call used:
        `clause_marks` reads them, for a caller that drops with `update_clauses` what no call uses
        any more. `replace`, one id a clause (-1 for one that is not the engine's), has each named
        clause that lost a literal replaced by what is left of it when the call ends: the new ones
        take the next ids in the call's order, and each the mark of the clause it stands for, which
        it implies, so keep it where you would have kept that one. Empty, the formula does not
        change."""
        return self._core.vivify(lits, offsets, window=window, prefix=prefix, seconds=seconds,
                                 mark=mark, replace=replace)

    def clause_ids(self, start: int = 0) -> np.ndarray:
        """The ids of the engine's clauses, ascending, which is their order in every per-clause
        readout. A clause of the formula the engine was built from has its position there, each
        added one the next id, and an id never changes and is never given again. With `start`, the
        ids from that one on: reading the clauses a caller added costs what those are."""
        return self._core.clause_ids(start)

    @property
    def next_clause_id(self) -> int:
        """The id the next added clause will take; those after it follow in the order given."""
        return self._core.next_clause_id

    def clause_marks(self, start: int = 0) -> np.ndarray:
        """The mark of each clause, int32 in the order of `clause_ids`: the `mark` of the last
        `vivify` call that used it, or the clause it replaced (`replace`), 0 when none has since it
        was added, and MARK_NONE, the largest number, for a clause of one or two literals, which
        carries none. With `start`, the marks of the clauses from that id on."""
        return self._core.clause_marks(start)

    def update_clauses(self, remove=(), add=()) -> None:
        """Remove the engine's clauses whose ids are in `remove` and add the DIMACS clauses `add`,
        in one step and one upload (`gpap_engine_update_clauses`, which says what a removal means
        for a sampler). The engine then answers as one built on the clauses it now has, every
        literal its baseline had fixed still assumed; the rows go."""
        self._core.update_clauses(remove, add)

    def reset_stats(self) -> "tuple[int, int]":
        """(full, lite) resets of this engine, as gpap_engine_reset_stats counts them: a lite
        reset skips the broadcast because the rows are already clean (gpap.h). Trajectories dirty
        every row, so a sampler's resets are full."""
        return self._core.reset_stats()

    def check_chunk_size(self, n_sets: int, max_lits: int = 1) -> int:
        return self._core.check_chunk_size(n_sets, max_lits)

    def run_trajectory(self, order, n_support: int, B: int, seed: int,
                       *, soft: bool = False) -> int:
        """Whole randomized decide+propagate trajectories for every row, in ONE launch (entry
        point 2). `order` is (P,) var indices with support vars first; the kernel picks the next B
        still-free vars with a stateless per-(chunk,k,v) hash polarity, so runs are reproducible
        from `seed` alone. Returns the max decision rounds any row used."""
        return self._core.trajectory(np.ascontiguousarray(order, dtype=np.int32),
                                     n_support, B, seed, soft)

    def recache_flush(self) -> None:
        """Re-cache the flush state from row 0 of the CURRENT state — the incremental-units hook
        (LiteralProbe.assume), folding entailed units into the flush without a rebuild."""
        self._core.recache_flush()


    def make_pair_mask(self, var_mask) -> int:
        """Register the variable set a completion test considers; returns a mask id (cached).
        `var_mask` is a (N,) bool array or None for "all variables"; padding pairs beyond N are
        excluded by construction, where an even-bits constant would read them as free."""
        if var_mask is None:
            return self._core.pair_mask(None)
        vs = np.flatnonzero(np.asarray(var_mask).reshape(-1)).astype(np.int32)
        return self._core.pair_mask(vs)

    def select_complete(self, mask_id: int, slot: int = 0) -> int:
        """Rows that are active AND have no free variable under `mask_id` — the count of
        guaranteed-valid models in this chunk. One kernel + one 4-byte sync; two slots, so "fully
        assigned" and "support complete" can coexist."""
        return self._core.select_complete(mask_id, slot)

    def check_sound(self, slot: int = 0, max_rows: int = 0) -> int:
        """How many selected rows have ANY clause with sat_count == 0 — must be 0. At a fully
        assigned row, non-falsified <=> TRUE, so `all sat_count > 0` <=> satisfied; evaluated on
        device. `max_rows = 0` (the default) checks EVERY selected row, a positive bound only
        that PREFIX."""
        return self._core.check_sound(slot, max_rows)

    def var_bits(self, slot: int, cols, count: int) -> np.ndarray:
        """(count, len(cols)) uint8 — 1 iff variable cols[j] is TRUE in the i-th selected row."""
        return self._core.var_bits(slot, np.asarray(cols, dtype=np.int32), count)


    @property
    def active(self) -> np.ndarray:
        return self._core.flags()[0]

    @property
    def conflict(self) -> np.ndarray:
        return self._core.flags()[1]

    @property
    def assignment(self) -> np.ndarray:
        """(K, 2N) int8 (1 = TRUE), materialized from the bitmap on every call: a copy, not the
        live state. Prefer the selection accessors on hot paths."""
        return self.assignment_rows(np.arange(self.K, dtype=np.int32))

    def assignment_rows(self, row_idx) -> np.ndarray:
        return self._core.rows_assignment(_row_indices(row_idx))

    def sat_rows(self, row_idx) -> np.ndarray:
        """sat_count values for the given rows — the supported accessor for app-level soundness
        checks (`check_sound` is the on-device version)."""
        return self._core.sat_rows(_row_indices(row_idx))

    @property
    def num_propagated(self) -> np.ndarray:
        return self._core.num_propagated()

    @property
    def flush_conflict(self) -> bool:
        """True iff the formula's own units already conflict (formula UNSAT)."""
        return self._core.flush_conflict


    @property
    def launches(self) -> int:
        return int(self._core.counters().launches)

    def ops_total(self) -> int:
        return int(self._core.counters().ops)

    def props_total(self) -> int:
        return int(self._core.counters().props)

    def decs_total(self) -> int:
        return int(self._core.counters().decs)


def _row_indices(row_idx) -> np.ndarray:
    idx = np.asarray(row_idx)
    if idx.dtype == bool:
        idx = np.nonzero(idx)[0]
    return np.ascontiguousarray(idx, dtype=np.int32)
