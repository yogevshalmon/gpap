"""ctypes binding to libgpap — the C++ engine core.

ctypes rather than a compiled extension: the C ABI (`cpp/include/gpap/gpap.h`) exists anyway for
C++ consumers, so there is no extension to build and no interpreter/ABI coupling (one `.so` serves
every Python), and call overhead is negligible against a sampling chunk. Lookup order: $GPAP_LIB
-> $GPAP_BUILD_DIR -> <repo>/build/ -> <repo>/cpp/build/ -> gpap/lib/libgpap.so; build with
`python cpp/tools/build_kernels.py && cmake
-S cpp -B build && cmake --build build -j`. The library found must be the version these
bindings declare (ABI_VERSION).
"""
from __future__ import annotations

import ctypes
import os
from ctypes import (POINTER, byref, c_char_p, c_int, c_int8, c_int32, c_int64,
                    c_void_p)
from pathlib import Path

import numpy as np


GPAP_OK = 0
_STATUS = {0: "OK", 1: "bad argument", 2: "GPU driver error", 3: "packed word too narrow",
           4: "I/O error", 5: "missing kernel", 6: "allocation failed"}


class GpapError(RuntimeError):
    """A libgpap call failed; carries the core's thread-local error message."""

    def __init__(self, status: int, what: str, detail: str = ""):
        self.status = status
        super().__init__(f"{what}: {_STATUS.get(status, status)}" + (f" — {detail}" if detail else ""))


class EnvelopeError(GpapError, ValueError):
    """A pinned packed layout cannot hold the formula, or an engine's int32 word a clause added
    to it (GPAP_ERR_ENVELOPE); also a ValueError."""


class GpapMemoryError(GpapError, MemoryError):
    """An allocation, or a batch, did not fit: the device's memory, GPAP's memory limit
    (`GPAP_MEM_LIMIT`, `gpap.set_mem_limit`) or a host's grant. Also a MemoryError."""


_LIB = None

#: The libgpap these bindings declare: its major.minor, as `project(gpap VERSION ...)` in
#: cpp/CMakeLists.txt states it. An ABI break moves it, and so does an additive release: the
#: bindings and the library come from one tree, so load() takes that version alone. Another may
#: take other arguments under the same names (0.5's apply reads int32 literals where 0.4's read
#: int64), and load() refuses it rather than misread every call. tests/repo checks the two agree.
ABI_VERSION = (0, 6)


class LibraryVersionError(GpapError):
    """libgpap was found, but it is another version than the ABI these bindings declare, or a
    build of that version from older sources, which lacks a symbol they call."""

    def __init__(self, got: str, path, missing: "str | None" = None):
        self.status = -1
        want = ".".join(map(str, ABI_VERSION))
        what = (f"lacks {missing}, which these bindings call (built from older sources)"
                if missing else f"is not the {want} these bindings call")
        RuntimeError.__init__(self, f"libgpap {got} at {path} {what}; rebuild it: "
                                    "scripts/build_core.sh")


def _require_abi(lib: ctypes.CDLL, path) -> None:
    """Refuse a library whose major.minor is not ABI_VERSION, before any signature is declared:
    an older one may lack a symbol, and one that has them all would be misread."""
    lib.gpap_version.argtypes, lib.gpap_version.restype = [], c_char_p
    got = lib.gpap_version().decode()
    try:
        have = tuple(int(x) for x in got.split(".")[:2])
    except ValueError:
        have = None
    if have != ABI_VERSION:
        raise LibraryVersionError(got, path)


def _candidates() -> list[Path]:
    """$GPAP_LIB, then $GPAP_BUILD_DIR, then a repo-local build tree, then the package copy —
    build trees FIRST, so a fresh build wins over an older installed copy.

    `$GPAP_BUILD_DIR` is here because `scripts/build_core.sh` honours it: told to build into a
    fast scratch filesystem and not given `--install`, the library existed and nothing could find
    it. The repo root is counted from this file rather than taken from `gpap.paths.repo_root()`
    on purpose — that walks up for a `pyproject.toml`, which under a venv inside someone's project
    would find THEIR project and make `<their project>/build/libgpap.so` a candidate."""
    env = os.environ.get("GPAP_LIB")
    if env and not Path(env).exists():
        # Explicit beats implicit: falling through on a typo benchmarks the wrong build.
        raise GpapError(0, "GPAP_LIB is set but does not exist", env)
    out = [Path(env)] if env else []
    build = os.environ.get("GPAP_BUILD_DIR")
    if build:
        # Same rule as $GPAP_LIB above: an explicit build tree with no library in it is a typo,
        # and falling through to `build/` would load the tree the caller was steering away from.
        if not (Path(build) / "libgpap.so").exists():
            raise GpapError(-1, "GPAP_BUILD_DIR is set but holds no libgpap.so", build)
        out.append(Path(build) / "libgpap.so")
    here = Path(__file__).resolve()
    repo = here.parents[2]
    out += [repo / "build" / "libgpap.so", repo / "cpp" / "build" / "libgpap.so"]
    out.append(here.parents[1] / "lib" / "libgpap.so")
    return out


def load() -> ctypes.CDLL:
    """Load libgpap once. Raises with build instructions if it is not there."""
    global _LIB
    if _LIB is not None:
        return _LIB
    tried = []
    for p in _candidates():
        tried.append(str(p))
        if p.exists():
            lib = ctypes.CDLL(str(p))
            _require_abi(lib, p)
            _declare(lib, p)
            _LIB = lib
            return _LIB
    raise GpapError(0, "libgpap not found", "looked in: " + ", ".join(tried) +
                    "\nBuild it with:\n"
                    "  python cpp/tools/build_kernels.py\n"
                    "  cmake -S cpp -B build && cmake --build build -j")


def available() -> bool:
    """Whether libgpap loads. A library of another version raises (LibraryVersionError) instead:
    read as absent, a stale build would turn every engine test into a skip."""
    try:
        load()
        return True
    except LibraryVersionError:
        raise
    except Exception:       # noqa: BLE001 — any other load failure just means "unavailable"
        return False


class FormulaInfo(ctypes.Structure):
    _fields_ = [("num_vars", c_int32), ("num_clauses", c_int32), ("max_clause_len", c_int32),
                ("shift", c_int32), ("has_empty_clause", c_int32), ("total_lits", c_int64),
                ("num_bin", c_int32), ("num_long", c_int32)]


class EngineOptions(ctypes.Structure):
    """Mirror of `gpap_engine_options`; every field's 0 is its default (vscan disables at -1)."""
    _fields_ = [("device", c_int), ("mode", c_int), ("force_shift", c_int32), ("vscan", c_int32)]


class ProbeOptions(ctypes.Structure):
    """Mirror of `gpap_probe_options`; every 0 is a default (hence `same_var`), and `max_tuples`
    is a WORK BUDGET unless `refuse_over_max`."""
    _fields_ = [("seconds", ctypes.c_double), ("max_tuples", c_int64), ("batch", c_int32),
                ("same_var", c_int32), ("refuse_over_max", c_int32)]


class VivifyOptions(ctypes.Structure):
    """Mirror of `gpap_vivify_options`; every 0 is a default, and a NULL `replace` puts nothing
    back."""
    _fields_ = [("seconds", ctypes.c_double), ("window", c_int32), ("prefix", c_int32),
                ("mark", c_int32), ("replace", POINTER(c_int64))]


#: What a clause of one or two literals reads in `Engine.clause_marks` (GPAP_MARK_NONE): it
#: carries no mark, and the number is the largest, so "last marked before x" never picks it.
MARK_NONE = 0x7FFFFFFF


class VivifyStats(ctypes.Structure):
    """What a vivify call did (`gpap_vivify_stats`): clauses asked and walked, tests (the walk's:
    one per literal tested, the same at every window; the prefix rule's: one per literal it
    propagates), literals set by assumption (fewer with a window), literals removed, clauses
    shortened, why it stopped (0 complete, 2 the budget), seconds. `BCPEngine.vivify` returns it
    and `gpap.engine` exports it, so it reads without this module: `stopped` gives `stop` in
    words."""
    _fields_ = [("clauses", c_int64), ("walked", c_int64), ("tests", c_int64),
                ("assumed", c_int64), ("removed", c_int64), ("shortened", c_int64),
                ("stop", c_int32), ("seconds", ctypes.c_double)]

    @property
    def stopped(self) -> str:
        """Why the call ended before it walked every clause, in the words `ProbeResult.stopped`
        uses: "" when it walked them all, "deadline" where the budget cut it."""
        return PROBE_STOP.get(int(self.stop), "")


class ProbeStats(ctypes.Structure):
    """Mirror of `gpap_probe_stats`; `exhausted` turns a negative result into a proof."""
    _fields_ = [("total", c_int64), ("probed", c_int64), ("conflicts", c_int64),
                ("exhausted", c_int32), ("stop", c_int32), ("seconds", ctypes.c_double)]


class FixpointStats(ctypes.Structure):
    """Mirror of `gpap_fixpoint_stats`: what only a fixpoint (`gpap_probe_fixpoint`) reports."""
    _fields_ = [("passes", c_int64), ("folds", c_int64), ("chased", c_int64),
                ("launches", c_int64), ("marked", c_int64)]


#: `gpap_probe_stop` — why a sweep ended.
PROBE_STOP = {0: "", 1: "max_tuples", 2: "deadline", 3: "unsat"}


class Counters(ctypes.Structure):
    _fields_ = [("ops", c_int64), ("props", c_int64), ("decs", c_int64), ("launches", c_int64)]


class DeviceInfo(ctypes.Structure):
    """Mirror of `gpap_device_info`: what the backend says about a device without an engine. A
    field of 0 is one it cannot report: free memory and the compute capability on opencl."""
    _fields_ = [("_name", ctypes.c_char * 256), ("total_bytes", c_int64), ("free_bytes", c_int64),
                ("compute_units", c_int32), ("cc_major", c_int32), ("cc_minor", c_int32)]

    @property
    def name(self) -> str:
        return self._name.decode(errors="replace")


class SampleConfig(ctypes.Structure):
    _fields_ = [("random_order", c_int32), ("batch", c_int32), ("soft", c_int32)]


class SamplerOptions(ctypes.Structure):
    """Mirror of `gpap_sampler_options`, gpap_sampler_run's PER-RUN knobs (seed and k_cap live on
    the handle); every zero is a default, `retry_with_lookahead` included."""
    _fields_ = [("max_chunks", c_int64), ("keep_cap", c_int64),
                ("time_limit_s", ctypes.c_double), ("min_measure_chunks", c_int32),
                ("grace_chunks", c_int32), ("verify", c_int32),
                ("retry_with_lookahead", c_int32), ("support_only", c_int32)]


class ConfigStats(ctypes.Structure):
    _fields_ = [("models", c_int64), ("attempts", c_int64), ("chunks", c_int64),
                ("kept_rows", c_int64), ("decs", c_int64), ("props", c_int64),
                ("wall_s", ctypes.c_double)]


class SampleStats(ctypes.Structure):
    """Mirror of `gpap_sample_stats`; `sampling_s` is THE clock (delivery bills to `deliver_s`,
    the soundness self-test to `verify_s`)."""
    _fields_ = [("n_models", c_int64), ("attempts", c_int64), ("chunks", c_int64),
                ("n_support_complete", c_int64), ("sound_rows_checked", c_int64),
                ("unsound_rows", c_int64),
                ("best_config", c_int32), ("dominant_config", c_int32), ("stop", c_int32),
                ("timed_out", c_int32), ("retried", c_int32), ("lookahead_used", c_int32),
                ("rounds_max", c_int32),
                ("rounds_mean", ctypes.c_double), ("sampling_s", ctypes.c_double),
                ("deliver_s", ctypes.c_double), ("verify_s", ctypes.c_double)]


#: `gpap_sample_stop` — why a run ended. "unsat" is a PROOF; "zero_yield" only an absence of it.
SAMPLE_STOP = {0: "target", 1: "time", 2: "chunks", 3: "zero_yield", 4: "unsat"}


_I32P, _I64P, _I8P = POINTER(c_int32), POINTER(c_int64), POINTER(c_int8)


def _declare(lib: ctypes.CDLL, path) -> None:
    """Every signature these bindings call. A symbol the library lacks is a build from older
    sources of the same version (a symbol added before its release): refused as a version
    mismatch, never read as "not built", which would skip every engine test."""
    sig = [
        ("gpap_formula_from_dimacs", [c_char_p, POINTER(c_void_p)], c_int),
        ("gpap_formula_from_clauses", [c_int32, _I32P, _I32P, c_int32, POINTER(c_void_p)], c_int),
        ("gpap_formula_info_get", [c_void_p, POINTER(FormulaInfo)], None),
        ("gpap_formula_free", [c_void_p], None),
        ("gpap_formula_occ", [c_void_p, _I32P, _I32P, _I32P, _I32P, _I64P], c_int),
        ("gpap_formula_clause_arrays", [c_void_p, _I32P, _I32P], c_int),
        ("gpap_formula_clauses", [c_void_p, _I32P, _I64P], c_int),
        ("gpap_formula_support", [c_void_p, _I32P, _I32P], c_int),
        ("gpap_packed_shift", [c_int32, c_int32], c_int32),
        ("gpap_engine_create", [c_void_p, POINTER(EngineOptions), POINTER(c_void_p)], c_int),
        ("gpap_engine_free", [c_void_p], None),
        ("gpap_engine_set_mode", [c_void_p, c_int], c_int),
        ("gpap_engine_mode", [c_void_p], c_int),
        ("gpap_engine_auto", [c_void_p], c_int32),
        ("gpap_engine_shift", [c_void_p], c_int32),
        ("gpap_engine_k", [c_void_p], c_int32),
        ("gpap_engine_num_vars", [c_void_p], c_int32),
        ("gpap_engine_num_clauses", [c_void_p], c_int32),
        ("gpap_engine_num_long", [c_void_p], c_int32),
        ("gpap_backend", [], c_char_p),
        ("gpap_engine_backend", [c_void_p], c_char_p),
        ("gpap_engine_device_name", [c_void_p], c_char_p),
        ("gpap_device_count", [], c_int32),
        ("gpap_device_info_get", [c_int, POINTER(DeviceInfo)], c_int),
        ("gpap_engine_clock_hz", [c_void_p], ctypes.c_double),
        ("gpap_engine_reset", [c_void_p, c_int32], c_int),
        ("gpap_engine_apply", [c_void_p, _I32P, c_int32], c_int),
        ("gpap_engine_apply_dev", [c_void_p, c_void_p, c_int32], c_int),
        ("gpap_engine_apply_clean", [c_void_p, _I32P, c_int32], c_int),
        ("gpap_engine_reset_stats", [c_void_p, POINTER(c_int64), POINTER(c_int64)], None),
        ("gpap_engine_queue_stats", [c_void_p, POINTER(c_int64), POINTER(c_int64),
                                     POINTER(c_int)], None),
        ("gpap_engine_trajectory", [c_void_p, _I32P, c_int32, c_int32, c_int32, c_int64, c_int,
                                    _I32P], c_int),
        ("gpap_engine_trajectory_dev", [c_void_p, c_void_p, c_int32, c_int32, c_int32, c_int64,
                                        c_int, _I32P], c_int),
        ("gpap_engine_recache_flush", [c_void_p], c_int),
        ("gpap_engine_flush_conflict", [c_void_p], c_int),
        ("gpap_engine_flushed_assignment", [c_void_p, _I8P], c_int),
        ("gpap_check_sets", [c_void_p, _I32P, _I64P, c_int64, c_int32, _I8P, _I32P, _I8P,
                             _I32P], c_int),
        ("gpap_check_chunk_size", [c_void_p, c_int64, c_int64], c_int64),
        ("gpap_vivify", [c_void_p, _I32P, _I64P, c_int64, POINTER(VivifyOptions), _I8P,
                         POINTER(VivifyStats)], c_int),
        ("gpap_pair_mask_create", [c_void_p, _I32P, c_int32, _I32P], c_int),
        ("gpap_select_complete", [c_void_p, c_int32, c_int32, _I32P], c_int),
        ("gpap_selection_rows", [c_void_p, c_int32, _I32P, c_int32], c_int),
        ("gpap_selection_set", [c_void_p, c_int32, _I32P, c_int32], c_int),
        ("gpap_check_sound", [c_void_p, c_int32, c_int32, _I32P], c_int),
        ("gpap_var_bits", [c_void_p, c_int32, _I32P, c_int32, _I8P, c_int32], c_int),
        ("gpap_assignment_rows", [c_void_p, c_int32, _I8P, c_int32], c_int),
        ("gpap_flags", [c_void_p, _I8P, _I8P, c_int32], c_int),
        ("gpap_num_propagated", [c_void_p, _I32P, c_int32], c_int),
        ("gpap_sat_rows", [c_void_p, _I32P, c_int32, _I32P], c_int),
        ("gpap_packed_rows", [c_void_p, _I32P, c_int32, _I64P], c_int),
        ("gpap_counters_get", [c_void_p, POINTER(Counters)], c_int),
        ("gpap_trail_cap", [c_int32], c_int32),
        ("gpap_row_bytes", [c_int32, c_int32, c_int32, c_int32], c_int64),
        ("gpap_compute_k_safe", [c_int32, c_int32, c_int32, c_int64, c_int32], c_int32),
        ("gpap_default_k_cap", [c_int], c_int32),
        ("gpap_mem_available", [c_int, ctypes.c_double], c_int64),
        ("gpap_set_mem_limit", [c_int, c_char_p], c_int),
        ("gpap_parse_mem_limit", [c_char_p, c_int64, POINTER(c_int64)], c_int),
        ("gpap_mem_limit", [c_int], c_int64),
        ("gpap_mem_limit_source", [c_int], c_int),
        ("gpap_set_mem_reserve", [c_int, c_char_p], c_int),
        ("gpap_mem_reserve", [c_int], c_int64),
        ("gpap_mem_held", [c_int], c_int64),
        ("gpap_mem_peak", [c_int], c_int64),
        ("gpap_mem_reset_peak", [c_int], None),
        ("gpap_engine_mem_held", [c_void_p, c_int], c_int64),
        ("gpap_engine_batch_bound", [c_void_p], c_int),
        ("gpap_engine_trim", [c_void_p], c_int),
        ("gpap_engine_add_clauses", [c_void_p, _I32P, _I32P, c_int32], c_int),
        ("gpap_engine_clause_ids", [c_void_p, _I64P, _I64P], c_int),
        ("gpap_engine_clause_marks", [c_void_p, _I32P], c_int),
        ("gpap_engine_clauses_from", [c_void_p, c_int64, _I64P, _I32P, _I32P], c_int),
        ("gpap_engine_update_clauses", [c_void_p, _I64P, c_int32, _I32P, _I32P, c_int32], c_int),
        ("gpap_resident_warps", [c_int], c_int32),
        ("gpap_dispatch_wave", [c_int32, c_int32, c_int], c_int32),
        ("gpap_probe_combinations",
         [c_void_p, _I32P, c_int32, c_int32, POINTER(ProbeOptions), POINTER(c_void_p)], c_int),
        ("gpap_probe_tuples",
         [c_void_p, _I32P, c_int64, c_int32, POINTER(ProbeOptions), POINTER(c_void_p)], c_int),
        ("gpap_probe_count",
         [c_void_p, _I32P, c_int32, c_int32, POINTER(ProbeOptions)], c_int64),
        ("gpap_probe_fixpoint", [c_void_p, POINTER(ProbeOptions), POINTER(c_void_p)], c_int),
        ("gpap_probe_fixpoint_stats_get", [c_void_p, POINTER(FixpointStats)], None),
        ("gpap_probe_free", [c_void_p], None),
        ("gpap_probe_stats_get", [c_void_p, POINTER(ProbeStats)], None),
        ("gpap_probe_conflicts", [c_void_p, _I32P, c_int64], c_int),
        ("gpap_free_literals", [c_void_p, _I32P, _I32P], c_int),
        ("gpap_assume_units", [c_void_p, _I32P, c_int32], c_int),
        ("gpap_sampler_create", [c_void_p, c_int64, c_int32, POINTER(c_void_p)], c_int),
        ("gpap_sampler_free", [c_void_p], None),
        ("gpap_sampler_k", [c_void_p], c_int32),
        ("gpap_sampler_set_k", [c_void_p, c_int32], c_int),
        ("gpap_sampler_reseed", [c_void_p, c_int64], c_int),
        ("gpap_sampler_set_support", [c_void_p, _I32P, c_int32], c_int),
        ("gpap_sampler_set_columns", [c_void_p, _I32P, c_int32], c_int),
        ("gpap_sampler_run",
         [c_void_p, c_int64, POINTER(SampleConfig), c_int32, POINTER(SamplerOptions),
          POINTER(SampleStats)], c_int),
        ("gpap_sampler_config_stats", [c_void_p, c_int32, POINTER(ConfigStats)], c_int),
        ("gpap_sampler_bits", [c_void_p, c_int32, POINTER(ctypes.c_uint8), c_int64], c_int),
        ("gpap_last_error", [], c_char_p),
        ("gpap_version", [], c_char_p),
        ("gpap_build_id", [], c_char_p),
    ]
    for name, argtypes, restype in sig:
        try:
            fn = getattr(lib, name)
        except AttributeError:
            raise LibraryVersionError(lib.gpap_version().decode(), path, missing=name) from None
        fn.argtypes = argtypes
        fn.restype = restype


def check(status: int, what: str) -> None:
    if status == GPAP_OK:
        return
    detail = load().gpap_last_error().decode(errors="replace")
    cls = {3: EnvelopeError, 6: GpapMemoryError}.get(status, GpapError)
    raise cls(status, what, detail)


def _flatten_clauses(clauses) -> "tuple[np.ndarray, np.ndarray]":
    """(flat, lens): DIMACS clauses back to back as int32, and their lengths, the layout
    gpap_formula_from_clauses and the engine's add and update calls take."""
    lens = np.fromiter((len(c) for c in clauses), dtype=np.int32, count=len(clauses))
    flat = np.empty(int(lens.sum()), dtype=np.int32)
    i = 0
    for c in clauses:
        n = len(c)
        if n:
            flat[i:i + n] = c
            i += n
    return flat, lens


def _p(arr: np.ndarray, ct):
    return arr.ctypes.data_as(POINTER(ct))


def i32(arr) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.int32)


def version() -> str:
    return load().gpap_version().decode()


def build_id() -> str:
    """Identity of this BUILD: "<version>+<libgpap byte fingerprint>"; key caches on it, never
    on version()."""
    return load().gpap_build_id().decode()


def backend() -> str:
    """The GPU backend a new engine gets: "cuda" (the default) or "opencl", from $GPAP_BACKEND.
    Raises on any other value, as creating an engine would."""
    name = load().gpap_backend()
    if name is None:
        raise GpapError(1, "GPAP_BACKEND", load().gpap_last_error().decode(errors="replace"))
    return name.decode()


def device_count() -> int:
    """Devices of the backend a new engine gets ($GPAP_BACKEND): 0 where it sees none, the
    reason in `last_error()`."""
    return int(load().gpap_device_count())


def device_info(device: int = 0) -> DeviceInfo:
    """What that backend says about device `device` (gpap_device_info_get). Raises for an
    ordinal past `device_count()`."""
    out = DeviceInfo()
    check(load().gpap_device_info_get(int(device), byref(out)), "gpap_device_info_get")
    return out


def last_error() -> str:
    return load().gpap_last_error().decode(errors="replace")


def trail_cap(num_vars: int) -> int:
    """Trail slots one row needs — a function of the VARIABLE count alone (see gpap.h)."""
    return int(load().gpap_trail_cap(int(num_vars)))


def row_bytes(num_long: int, N: int, trail_cap_: int = 0, *, shift: int) -> int:
    """Device bytes ONE row of engine state costs — the exact allocation list. `shift` is the
    packed word's layout (`Formula.info.shift`, `Engine.shift`): the int64 word costs twice. It
    is keyword-only, so a 0.5 call, which passed the trail third, fails instead of reading the
    trail as the layout."""
    return int(load().gpap_row_bytes(int(num_long), int(N), int(shift), int(trail_cap_)))


def compute_k_safe(num_long: int, N: int, gpu_mem_bytes: float, cap: "int | None" = None, *,
                   shift: int) -> int:
    """Largest K fitting `gpu_mem_bytes` — a binding to the one model in cpp/src/calibrate.cpp.
    `shift` is keyword-only, as in row_bytes."""
    return int(load().gpap_compute_k_safe(int(num_long), int(N), int(shift), int(gpu_mem_bytes),
                                          int(cap or 0)))


# The three engine-less queries below answer for the backend a NEW engine gets ($GPAP_BACKEND);
# an engine keeps the backend it was created on.

def mem_available(device: int = 0, fraction: float = 1.0) -> int:
    """The default budget a new engine's call is sized within (its rows and what it allocates
    beside them): free memory less the memory reserve,
    times `fraction` (1, the default, is the engine's own budget; on opencl, which reports only
    the total, a share of it), and under a memory limit at most the limit less what GPAP holds
    there."""
    return int(load().gpap_mem_available(int(device), float(fraction)))


def resident_warps(device: int = 0) -> int:
    return int(load().gpap_resident_warps(int(device)))


#: gpap_bound and gpap_limit_source, by name (cpp/include/gpap/gpap.h).
BOUNDS = {0: None, 1: "cap", 2: "memory", 3: "limit", 4: "grant", 5: "buffer", 6: "work",
          7: "useful", 8: "pin"}
LIMIT_SOURCES = {0: None, 1: "GPAP_MEM_LIMIT", 2: "set_mem_limit"}


def _spec(spec) -> "bytes | None":
    """A limit or reserve for the C parser: an int is bytes, None stays None."""
    if spec is None:
        return None
    if isinstance(spec, bool) or not isinstance(spec, (int, str)):
        raise TypeError(f"a memory limit is a string such as '8G' or '75%', or bytes as an int; "
                        f"got {spec!r}")
    return (f"{spec}B" if isinstance(spec, int) else spec).encode()


def _check_spec(status: int, what: str = "memory limit") -> None:
    """A malformed limit or reserve is the caller's argument: ValueError, with the core's
    reason."""
    if status == 1:
        raise ValueError(load().gpap_last_error().decode(errors="replace"))
    check(status, what)


def parse_mem_limit(spec, total: int = 0) -> int:
    """Bytes `spec` means on a device of `total` bytes (0 for "none", and for a share when
    `total` is 0). ValueError, naming what is wrong, for a malformed spec. The one parser is the
    core's (cpp/src/memory.cpp): nothing here re-reads the grammar."""
    out = c_int64(0)
    _check_spec(load().gpap_parse_mem_limit(_spec(spec), int(total), byref(out)))
    return int(out.value)


def parse_mem_reserve(spec, total: int = 0) -> int:
    """parse_mem_limit for a reserve: one grammar, the core's parser, and the reserve's name in
    the message."""
    try:
        return parse_mem_limit(spec, total)
    except ValueError as e:
        raise ValueError(str(e).replace("memory limit ", "memory reserve ", 1)) from None


def set_mem_limit(spec, device: int = 0) -> None:
    """`gpap_set_mem_limit` on one device of the current backend; None follows GPAP_MEM_LIMIT."""
    _check_spec(load().gpap_set_mem_limit(int(device), _spec(spec)))


def mem_limit(device: int = 0) -> int:
    """The limit in force on `device`, in bytes (0 = none). ValueError where it cannot be
    resolved (a malformed GPAP_MEM_LIMIT): engines on the device would fail too."""
    limit = int(load().gpap_mem_limit(int(device)))
    if limit < 0:
        raise ValueError(load().gpap_last_error().decode(errors="replace"))
    return limit


def set_mem_reserve(spec, device: int = 0) -> None:
    """`gpap_set_mem_reserve` on one device of the current backend; None follows
    GPAP_MEM_RESERVE."""
    _check_spec(load().gpap_set_mem_reserve(int(device), _spec(spec)), "memory reserve")


def mem_reserve(device: int = 0) -> int:
    """The memory reserve in force on `device`, in bytes. ValueError where it cannot be resolved
    (a malformed GPAP_MEM_RESERVE or GPAP_MEM_LIMIT): engines on the device would fail too."""
    reserve = int(load().gpap_mem_reserve(int(device)))
    if reserve < 0:
        raise ValueError(load().gpap_last_error().decode(errors="replace"))
    return reserve


def mem_limit_source(device: int = 0) -> "str | None":
    return LIMIT_SOURCES.get(int(load().gpap_mem_limit_source(int(device))))


def mem_held(device: int = 0) -> int:
    return int(load().gpap_mem_held(int(device)))


def mem_peak(device: int = 0) -> int:
    return int(load().gpap_mem_peak(int(device)))


def mem_reset_peak(device: int = 0) -> None:
    load().gpap_mem_reset_peak(int(device))


def dispatch_wave(num_clauses: int, batch: int, device: int = 0) -> bool:
    """THE wave/scalar dispatch rule; it keys off the clause count, not the batch size."""
    return bool(load().gpap_dispatch_wave(int(num_clauses), int(batch), int(device)))


def default_k_cap(device: int = 0) -> int:
    """The core's default batch cap for `device`: a number of rows per resident warp, or a
    fixed cap where the backend cannot count them (opencl)."""
    return int(load().gpap_default_k_cap(int(device)))


# The sweep (enumeration, chunking, budget) runs in the core; these only marshal. A `ProbeSweep`
# owns a core handle, so it is a context manager: leaking one leaks its buffer.


class ProbeSweep:

    __slots__ = ("_h", "_k", "stats")

    def __init__(self, handle, k: int):
        self._h, self._k = handle, int(k)
        self.stats = ProbeStats()
        load().gpap_probe_stats_get(self._h, byref(self.stats))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.free()
        return False

    def conflicts(self):
        """(n, k) int32 of DIMACS literals: the tuples whose assumption drove BCP to a conflict."""
        n = int(self.stats.conflicts)
        out = np.empty((n, self._k), dtype=np.int32)
        if n:
            check(load().gpap_probe_conflicts(self._h, out.ctypes.data_as(_I32P), n),
                  "gpap_probe_conflicts")
        return out

    def fixpoint_stats(self) -> FixpointStats:
        """What only a fixpoint reports (zeros for any other sweep)."""
        st = FixpointStats()
        load().gpap_probe_fixpoint_stats_get(self._h, byref(st))
        return st

    def free(self) -> None:
        if getattr(self, "_h", None):
            load().gpap_probe_free(self._h)
            self._h = None

    def __del__(self):
        self.free()


def _probe_options(seconds=None, max_tuples=None, batch=0, distinct_vars=True,
                   refuse_over_max=False):
    return ProbeOptions(float(seconds or 0.0), int(max_tuples or 0), int(batch or 0),
                        0 if distinct_vars else 1, 1 if refuse_over_max else 0)


def _pool_arg(pool) -> tuple:
    """(ptr, n) for a literal pool; None means "all free literals" (a NULL pool in the ABI)."""
    if pool is None:
        return None, 0
    arr = np.ascontiguousarray(pool, dtype=np.int32).reshape(-1)
    return arr.ctypes.data_as(_I32P), int(arr.size)


def packed_shift(num_vars: int, max_clause_len: int) -> int:
    """The packed word's layout for a formula shape, as the library's rule picks it
    (`gpap_packed_shift`): the count field's bits. 1..30 is an int32 word; 32 is the int64
    word, at twice the bytes a long clause."""
    return int(load().gpap_packed_shift(int(num_vars), int(max_clause_len)))


class Formula:
    def __init__(self, handle: c_void_p):
        self._h = handle
        self.info = FormulaInfo()
        load().gpap_formula_info_get(self._h, byref(self.info))

    @classmethod
    def from_file(cls, path: str) -> "Formula":
        lib = load()
        h = c_void_p()
        check(lib.gpap_formula_from_dimacs(str(path).encode(), byref(h)), f"parse {path}")
        return cls(h)

    @classmethod
    def from_clauses(cls, num_vars: int, clauses) -> "Formula":
        lib = load()
        flat, lens = _flatten_clauses(clauses)
        h = c_void_p()
        check(lib.gpap_formula_from_clauses(num_vars, _p(flat, c_int32), _p(lens, c_int32),
                                            len(clauses), byref(h)), "build formula")
        return cls(h)

    @property
    def handle(self):
        return self._h

    def occ(self) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
        """(offsets, mid, entries) of the negated-occurrence CSR. Entries of occ[l] below mid[l]
        are BINARY (payload = the other literal's 2N index), the rest LONG (the length>=3 clause
        index); units have none."""
        lib = load()
        n_off, n_cls = c_int32(0), c_int64(0)
        check(lib.gpap_formula_occ(self._h, None, None, None, byref(n_off), byref(n_cls)),
              "occ sizes")
        off = np.empty(n_off.value, dtype=np.int32)
        mid = np.empty(max(n_off.value - 1, 0), dtype=np.int32)
        cls_ = np.empty(n_cls.value, dtype=np.int32)
        check(lib.gpap_formula_occ(self._h, _p(off, c_int32), _p(mid, c_int32),
                                   _p(cls_, c_int32), None, None), "occ read")
        return off, mid, cls_

    def support(self) -> np.ndarray:
        """Independent support from `c ind` lines (0-based, ascending); empty when there is none."""
        lib = load()
        n = c_int32(0)
        check(lib.gpap_formula_support(self._h, None, byref(n)), "support size")
        out = np.empty(n.value, dtype=np.int32)
        if n.value:
            check(lib.gpap_formula_support(self._h, _p(out, c_int32), None), "support")
        return out

    def clauses(self) -> list:
        """The clauses back out of the built formula, list[list[DIMACS literal]]. Rebuilt from the
        occ CSR, so within-clause order is ascending by literal index and a dropped empty clause
        is NOT re-appended (check `info.has_empty_clause`)."""
        total = int(self.info.total_lits)
        flat = np.empty(total, dtype=np.int32)
        if total:
            check(load().gpap_formula_clauses(self._h, _p(flat, c_int32), None),
                  "gpap_formula_clauses")
        sizes = np.empty(self.info.num_clauses, dtype=np.int32)
        check(load().gpap_formula_clause_arrays(self._h, _p(sizes, c_int32), None),
              "clause sizes")
        bounds = np.zeros(len(sizes) + 1, dtype=np.int64)
        np.cumsum(sizes, out=bounds[1:])
        fl = flat.tolist()
        return [fl[a:b] for a, b in zip(bounds[:-1].tolist(), bounds[1:].tolist())]

    def clause_arrays(self) -> "tuple[np.ndarray, np.ndarray]":
        m = self.info.num_clauses
        sizes = np.empty(m, dtype=np.int32)
        lsum = np.empty(m, dtype=np.int32)
        check(load().gpap_formula_clause_arrays(self._h, _p(sizes, c_int32), _p(lsum, c_int32)),
              "clause arrays")
        return sizes, lsum

    def __del__(self):
        try:
            if getattr(self, "_h", None):
                load().gpap_formula_free(self._h)
                self._h = None
        except Exception:       # noqa: BLE001 — interpreter shutdown
            pass


class Engine:
    """Owns a `gpap_engine*`: the packed row state, the launches and the readout. The BASE Python
    wrapper over the ABI, so every readout returns NUMPY — the state lives in library-owned device
    memory. `bcp_engine.BCPEngine` and `probe.LiteralProbe` are the faces over it."""

    # Mirrors gpap_mode in gpap.h — AUTO is 0, so a zeroed options struct is the default.
    MODE_AUTO, MODE_SCALAR, MODE_WAVE = 0, 1, 2
    _MODES = {"auto": MODE_AUTO, "scalar": MODE_SCALAR, "wave": MODE_WAVE}

    def __init__(self, formula: Formula, device: int = 0, mode: "str | None" = None,
                 force_shift: int = 0, vscan: int = 0):
        """`mode=None` means "auto": the CORE picks the kernel on every reset(K) and honours
        $GPAP_KERNEL=scalar|wave there, so the override reaches every consumer. `requested_mode`
        is what the caller asked for, `mode` what the core resolved; pin one only to A/B them.
        `force_shift` pins the packed word's layout (0: the formula's own, `packed_shift`), as
        $GPAP_SHIFT does for every engine; `shift` is the one in use."""
        lib = load()
        self.requested_mode = mode or "auto"
        self._f = formula                       # keep the formula alive
        h = c_void_p()
        opts = EngineOptions(device, self._mode_code(self.requested_mode), int(force_shift),
                             int(vscan))
        check(lib.gpap_engine_create(formula.handle, byref(opts), byref(h)), "create engine")
        self._h = h
        self._K = 0
        self._masks: dict = {}

    # The counts come from the ENGINE, never from `self._f`: add_clauses and update_clauses change
    # the engine's formula, and every readout sized from a count (check_sets' sat counts, sat_rows,
    # packed_rows) must match the formula the rows run on.
    @property
    def num_vars(self) -> int:
        return int(load().gpap_engine_num_vars(self._h))

    @property
    def num_clauses(self) -> int:
        return int(load().gpap_engine_num_clauses(self._h))

    @property
    def num_long(self) -> int:
        """Packed-word (length >= 3) clauses: the per-row state width, packed_rows' M."""
        return int(load().gpap_engine_num_long(self._h))

    def add_clauses(self, clauses) -> None:
        """Add DIMACS clauses to this engine's formula in place of building a new engine: it then
        answers as an engine built on its clauses plus these would, every unit assumed since
        still assumed. Each clause counts as the formula's own do (a unit is a clause); old
        clauses keep their ids and the new ones follow. The rows go (K is 1 after), and a
        Sampler made on this engine before refuses to run. One upload of the new formula per
        call, so pass clauses in batches. `self._f` stays the formula the engine was built
        from."""
        clauses = [list(c) for c in clauses]
        if not clauses:
            return
        flat, lens = _flatten_clauses(clauses)
        check(load().gpap_engine_add_clauses(self._h, _p(flat, c_int32), _p(lens, c_int32),
                                             len(clauses)), "add clauses")

    def update_clauses(self, remove=(), add=()) -> None:
        """Remove the clauses whose ids are in `remove` and add the DIMACS clauses `add`, in one
        step and one upload; either may be empty. The engine then answers as one built on the
        clauses that stay and the new ones would, every literal its baseline had fixed still
        assumed. gpap.h (gpap_engine_update_clauses) says what a removal means for a sampler;
        the rest is as for add_clauses."""
        ids = np.fromiter(remove, dtype=np.int64)
        flat, lens = _flatten_clauses([list(c) for c in add])
        check(load().gpap_engine_update_clauses(self._h, _p(ids, c_int64), ids.size,
                                                _p(flat, c_int32), _p(lens, c_int32), lens.size),
              "update clauses")

    def _clauses_from(self, start: int, ids=None, marks=None) -> int:
        n = c_int32(0)
        check(load().gpap_engine_clauses_from(self._h, int(start), ids, marks, byref(n)),
              "clauses from an id")
        return int(n.value)

    def clause_ids(self, start: int = 0) -> np.ndarray:
        """The ids of this engine's clauses, ascending: the column order of sat_rows and of
        check_sets' sat counts. An id never changes and is never given again; until a clause is
        removed it is the clause's position. With `start`, the ids from that one on, at the cost
        of those alone."""
        out = np.empty(self._clauses_from(start), dtype=np.int64)
        self._clauses_from(start, ids=_p(out, c_int64))
        return out

    def clause_marks(self, start: int = 0) -> np.ndarray:
        """The mark of each of this engine's clauses, int32 in the order of `clause_ids`: the
        `mark` of the last vivify call that used the clause, or the one it replaced (`replace`), 0
        when none has since it was added, MARK_NONE for a clause of one or two literals, which
        carries none. `start` as in `clause_ids`."""
        out = np.empty(self._clauses_from(start), dtype=np.int32)
        self._clauses_from(start, marks=_p(out, c_int32))
        return out

    @property
    def next_clause_id(self) -> int:
        """The id the next added clause will take; those after it follow in the order given."""
        out = c_int64(0)
        check(load().gpap_engine_clause_ids(self._h, None, byref(out)), "next clause id")
        return int(out.value)

    @property
    def shift(self) -> int:
        return int(load().gpap_engine_shift(self._h))

    @property
    def K(self) -> int:
        return int(load().gpap_engine_k(self._h))

    @property
    def mode(self) -> str:
        return "wave" if load().gpap_engine_mode(self._h) == self.MODE_WAVE else "scalar"

    @property
    def auto_dispatch(self) -> bool:
        """Is the CORE still choosing the kernel per reset(K)? Asked of the core, so a local
        set_mode() cannot override a $GPAP_KERNEL pin."""
        return bool(load().gpap_engine_auto(self._h))

    @property
    def backend(self) -> str:
        """The GPU backend THIS engine runs on: "cuda" or "opencl" (fixed when it was created)."""
        return load().gpap_engine_backend(self._h).decode()

    @property
    def device_name(self) -> str:
        return load().gpap_engine_device_name(self._h).decode(errors="replace")

    @property
    def clock_hz(self) -> float:
        """Ticks a second of the device clock this engine's queued launches stop at; 0 where
        the device has none (gpap_engine_clock_hz). GPAP_QUEUE_CLOCK=0 also makes every call
        ignore a clock it reports."""
        return load().gpap_engine_clock_hz(self._h)

    @classmethod
    def _mode_code(cls, mode: str) -> int:
        try:
            return cls._MODES[mode]
        except KeyError:
            raise ValueError(f"unknown kernel mode {mode!r} (scalar|wave|auto)") from None

    def set_mode(self, mode: str) -> None:
        check(load().gpap_engine_set_mode(self._h, self._mode_code(mode)), "set mode")

    @property
    def flush_conflict(self) -> bool:
        return bool(load().gpap_engine_flush_conflict(self._h))

    def reset(self, K: int) -> None:
        check(load().gpap_engine_reset(self._h, int(K)), "reset")
        self._K = int(K)

    def _decisions(self, decisions: np.ndarray, what: str) -> np.ndarray:
        """(K, L) int32, contiguous, with the ROW COUNT checked against the engine's K. The check
        is memory safety: the C side stages K*L int32s from this pointer, so a short array is read
        past its end and the garbage becomes literal indices — one past 2N writes into a later
        row."""
        d = np.ascontiguousarray(decisions, dtype=np.int32)
        if d.ndim == 1:
            d = d.reshape(1, -1)
        if d.ndim != 2:
            raise ValueError(f"{what}: decisions must be (K, L), got shape {d.shape}")
        k = self.K
        if d.shape[0] != k:
            raise ValueError(
                f"{what}: decisions has {d.shape[0]} rows but the engine is sized for K={k} — "
                f"pass one row per assumption set, or reset({d.shape[0]}) first")
        return d

    def apply(self, decisions: np.ndarray) -> None:
        """(K, L) int32 internal literal indices, -1 = padding. ONE fixpoint launch."""
        d = self._decisions(decisions, "apply")
        check(load().gpap_engine_apply(self._h, _p(d, c_int32), d.shape[1]), "apply")

    def apply_dev(self, ptr: int, L: int) -> None:
        """apply() from a (K, L) int32 matrix at a CUDA device address the caller owns, 16-byte
        aligned (gpap_engine_apply_dev). The binding only: no face passes a device pointer, and
        the tests reach the ABI through it."""
        check(load().gpap_engine_apply_dev(self._h, ptr, L), "apply(dev)")

    def apply_clean(self, decisions: np.ndarray) -> None:
        """apply(), CLEAN mode: same (K, L) contract, same fixpoint, identical flags and counters,
        but the launch restores its own PACKED rows to the post-flush baseline before exiting, so
        the next reset() skips the K x M broadcast. Use ONLY when nothing reads post-launch state:
        flags and counters stay valid, but sat/soundness readout then sees the BASELINE, assignment
        readout the FIXPOINT, and recache_flush is REFUSED. $GPAP_CLEAN=0 restores apply()
        (docs/findings/CLEAN_MODE_FINDINGS.md)."""
        d = self._decisions(decisions, "apply_clean")
        check(load().gpap_engine_apply_clean(self._h, _p(d, c_int32), d.shape[1]),
              "apply(clean)")

    def trajectory(self, order, n_support: int, B: int, seed: int, soft: bool = False) -> int:
        """Whole randomized decide+propagate trajectories, ONE launch. Returns max rounds."""
        o = i32(order)
        rounds = c_int32(0)
        check(load().gpap_engine_trajectory(self._h, _p(o, c_int32), o.size, int(n_support),
                                            int(B), int(seed), 1 if soft else 0, byref(rounds)),
              "trajectory")
        return int(rounds.value)

    def trajectory_dev(self, ptr: int, P: int, n_support: int, B: int, seed: int,
                       soft: bool = False) -> int:
        """Same, with `order` at a CUDA device address the caller owns, as for apply_dev."""
        rounds = c_int32(0)
        check(load().gpap_engine_trajectory_dev(self._h, ptr, int(P), int(n_support), int(B),
                                                int(seed), 1 if soft else 0, byref(rounds)),
              "trajectory(dev)")
        return int(rounds.value)

    def recache_flush(self) -> None:
        check(load().gpap_engine_recache_flush(self._h), "recache flush")

    def check_sets(self, lits, offsets, *, chunk: int = 0, assignments: bool = False,
                   sat_count: bool = False) -> tuple:
        """Propagate every assumption set to its BCP fixpoint; the chunk loop runs in the CORE
        (`gpap_check_sets`, cpp/src/check.cpp), so every face shares one validation, chunk model
        and padding rule. `lits` is the sets FLATTENED as DIMACS literals, `offsets` is (n+1,)
        int64 with set i = lits[offsets[i]:offsets[i+1]], `chunk` is the rows of engine state a
        launch uses, <= 0 sizes it (`check_chunk_size`). Flags only, the sets run on the queue
        (docs/ENGINE.md §6b) and the engine ends as after a reset to its rows. Returns
        `(conflict (n,), propagated (n,), assignment (n, 2N) int8 or None, sat (n, M) int32 or
        None)`, the last two only when asked for."""
        lits = np.ascontiguousarray(lits, dtype=np.int32).reshape(-1)
        off = np.ascontiguousarray(offsets, dtype=np.int64).reshape(-1)
        n = int(off.size) - 1
        # The core validates offsets' SHAPE but not `lits`' length: that bound is this binding's.
        if n > 0 and int(off[-1]) > lits.size:
            raise ValueError(f"offsets[-1]={int(off[-1])} exceeds len(lits)={lits.size} — the "
                             f"flat literal array must cover every set")
        conflict = np.zeros(n, dtype=np.int8)
        prop = np.zeros(n, dtype=np.int32)
        assign = np.zeros((n, 2 * self.num_vars), dtype=np.int8) if assignments else None
        sat = np.zeros((n, self.num_clauses), dtype=np.int32) if sat_count else None
        if n > 0:
            check(load().gpap_check_sets(
                self._h, _p(lits, c_int32), _p(off, c_int64), n, int(chunk),
                _p(conflict, c_int8), _p(prop, c_int32),
                _p(assign, c_int8) if assign is not None else None,
                _p(sat, c_int32) if sat is not None else None), "gpap_check_sets")
        return conflict.astype(bool), prop, assign, sat

    def vivify(self, lits, offsets, *, window: int = 0, prefix: bool = False,
               seconds: float = 0.0, mark: int = 0,
               replace=()) -> "tuple[np.ndarray, VivifyStats]":
        """Shorten clauses the formula implies (`gpap_vivify`, cpp/src/check.cpp): `lits` the
        clauses flattened as DIMACS literals, `offsets` (n+1,) int64. Returns (keep
        (offsets[-1],) bool, stats): keep[i] says whether literal i stays in its clause. The
        defaults are the core's: the walk with `window` 8 (0 = the default; 1 = no sharing; the
        flags are the same at every window), `prefix` True runs the prefix rule instead, and
        `seconds` > 0 is a budget, after which the clauses not walked keep every literal.
        `mark` > 0 is put on the clauses the call uses (`clause_marks`), and `replace`, one id a
        clause (`clause_ids`) or -1, has each named clause that lost a literal replaced in the
        engine's formula by what is left of it; empty, the call only reports. Where that update
        fails this raises, and the results go with it."""
        lits = np.ascontiguousarray(lits, dtype=np.int32).reshape(-1)
        off = np.ascontiguousarray(offsets, dtype=np.int64).reshape(-1)
        n = int(off.size) - 1
        if n > 0 and int(off[-1]) > lits.size:
            raise ValueError(f"offsets[-1]={int(off[-1])} exceeds len(lits)={lits.size}")
        keep = np.ones(int(off[-1]) if n > 0 else 0, dtype=np.int8)
        ids = np.fromiter(replace, dtype=np.int64)
        if ids.size and ids.size != max(n, 0):
            raise ValueError(f"replace names {ids.size} clauses, the call has {max(n, 0)}: one id "
                             f"a clause, -1 for a clause that is not the engine's")
        opts = VivifyOptions(float(seconds), int(window), int(prefix), int(mark),
                             _p(ids, c_int64) if ids.size else None)
        stats = VivifyStats()
        check(load().gpap_vivify(self._h, _p(lits, c_int32), _p(off, c_int64), max(n, 0),
                                 byref(opts), _p(keep, c_int8), byref(stats)), "gpap_vivify")
        return keep.astype(bool), stats

    def check_chunk_size(self, n_sets: int, max_lits: int = 1) -> int:
        """Assumption sets one launch holds — `gpap_check_chunk_size`, the core's one model.
        Raises GpapMemoryError where not even one set fits, as the check itself would."""
        k = int(load().gpap_check_chunk_size(self._h, int(n_sets), int(max_lits)))
        if k <= 0:
            detail = load().gpap_last_error().decode(errors="replace")
            raise GpapMemoryError(6, "check chunk size", detail)
        return k

    # Probing (entry point 1b): enumeration, chunking and the budget live in cpp/src/probe.cpp,
    # so both faces get the same candidate order and "exhausted" semantics.

    def probe_combinations(self, pool, k: int, **kw) -> ProbeSweep:
        """Probe every k-subset of `pool` (DIMACS literals); `pool=None` = every free literal."""
        ptr, n = _pool_arg(pool)
        h = c_void_p()
        check(load().gpap_probe_combinations(self._h, ptr, n, int(k),
                                             byref(_probe_options(**kw)), byref(h)),
              "gpap_probe_combinations")
        return ProbeSweep(h, k)

    def probe_tuples(self, tuples, **kw) -> ProbeSweep:
        arr = np.ascontiguousarray(tuples, dtype=np.int32)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        n, k = arr.shape
        h = c_void_p()
        check(load().gpap_probe_tuples(self._h, arr.ctypes.data_as(_I32P), int(n), int(k),
                                       byref(_probe_options(**kw)), byref(h)),
              "gpap_probe_tuples")
        return ProbeSweep(h, k)

    def probe_fixpoint(self, *, seconds=None, max_tuples=None, batch=0) -> ProbeSweep:
        """The width-1 failed-literal fixpoint (`gpap_probe_fixpoint`): the sweep's tuples are
        the failed literals, and afterwards the engine's baseline is the fixpoint's root."""
        h = c_void_p()
        check(load().gpap_probe_fixpoint(
            self._h, byref(_probe_options(seconds=seconds, max_tuples=max_tuples, batch=batch)),
            byref(h)), "gpap_probe_fixpoint")
        return ProbeSweep(h, 1)

    def probe_count(self, pool, k: int, distinct_vars: bool = True) -> int:
        """Exact k-subset count of `pool` (None = all free literals) WITHOUT generating it."""
        ptr, n = _pool_arg(pool)
        opts = _probe_options(distinct_vars=distinct_vars)
        return int(load().gpap_probe_count(self._h, ptr, n, int(k), ctypes.byref(opts)))

    def free_literals(self) -> np.ndarray:
        """DIMACS literals the unit flush left undetermined, ascending by variable."""
        n = c_int32(0)
        check(load().gpap_free_literals(self._h, None, byref(n)), "gpap_free_literals")
        out = np.empty(int(n.value), dtype=np.int32)
        if n.value:
            check(load().gpap_free_literals(self._h, out.ctypes.data_as(_I32P), byref(n)),
                  "gpap_free_literals")
        return out

    def assume_units(self, lits) -> None:
        """Fold PROVEN units into the cached flush state in place; entailment is assumed."""
        arr = np.ascontiguousarray(lits, dtype=np.int32).reshape(-1)
        if arr.size == 0:
            return
        check(load().gpap_assume_units(self._h, arr.ctypes.data_as(_I32P), int(arr.size)),
              "gpap_assume_units")

    def pair_mask(self, vars_=None) -> int:
        key = None if vars_ is None else tuple(np.asarray(vars_, dtype=np.int64).tolist())
        if key in self._masks:
            return self._masks[key]
        mid = c_int32(0)
        if vars_ is None:
            check(load().gpap_pair_mask_create(self._h, None, 0, byref(mid)), "pair mask")
        else:
            v = i32(vars_)
            check(load().gpap_pair_mask_create(self._h, _p(v, c_int32), v.size, byref(mid)),
                  "pair mask")
        self._masks[key] = int(mid.value)
        return int(mid.value)

    def select_complete(self, mask_id: int, slot: int = 0) -> int:
        """Rows that are active AND have no free variable under `mask_id`; returns the count."""
        n = c_int32(0)
        check(load().gpap_select_complete(self._h, int(mask_id), int(slot), byref(n)), "select")
        return int(n.value)

    def selection_rows(self, slot: int, count: int) -> np.ndarray:
        rows = np.empty(count, dtype=np.int32)
        if count:
            check(load().gpap_selection_rows(self._h, int(slot), _p(rows, c_int32), count),
                  "rows")
        return rows

    SCRATCH_SLOT = 2        # reserved for ad-hoc row readout; 0/1 belong to the caller

    def selection_set(self, slot: int, rows) -> int:
        """Put an EXPLICIT ascending row list in a slot, so the readout can serve arbitrary rows."""
        r = i32(rows)
        check(load().gpap_selection_set(self._h, int(slot), _p(r, c_int32), r.size),
              "selection set")
        return int(r.size)

    def rows_assignment(self, rows) -> np.ndarray:
        n = self.selection_set(self.SCRATCH_SLOT, rows)
        return self.assignment_rows(self.SCRATCH_SLOT, n)

    def check_sound(self, slot: int = 0, max_rows: int = 0) -> int:
        """Selected rows with a clause at sat_count == 0 (must be 0); `bound` 0 checks all, a
        positive one only that PREFIX."""
        n = c_int32(0)
        check(load().gpap_check_sound(self._h, int(slot), int(max_rows), byref(n)), "soundness")
        return int(n.value)

    def var_bits(self, slot: int, cols, count: int) -> np.ndarray:
        """(count, len(cols)) uint8 — 1 iff variable cols[j] is TRUE in the i-th selected row."""
        c = i32(cols)
        out = np.empty((count, c.size), dtype=np.int8)
        if count:
            check(load().gpap_var_bits(self._h, int(slot), _p(c, c_int32), c.size,
                                       _p(out, c_int8), count), "var bits")
        return out.view(np.uint8)

    def assignment_rows(self, slot: int, count: int) -> np.ndarray:
        out = np.empty((count, 2 * self.num_vars), dtype=np.int8)
        if count:
            check(load().gpap_assignment_rows(self._h, int(slot), _p(out, c_int8), count),
                  "assignments")
        return out

    def flags(self) -> "tuple[np.ndarray, np.ndarray]":
        """(active, conflict) as (K,) bool arrays, sized from the CORE's K (construction runs an
        internal reset(1), so a locally tracked value under-allocates)."""
        k = self.K
        a = np.empty(k, dtype=np.int8)
        c = np.empty(k, dtype=np.int8)
        check(load().gpap_flags(self._h, _p(a, c_int8), _p(c, c_int8), k), "flags")
        return a.astype(bool), c.astype(bool)

    def num_propagated(self) -> np.ndarray:
        out = np.empty(self.K, dtype=np.int32)
        check(load().gpap_num_propagated(self._h, _p(out, c_int32), out.size),
              "implications")
        return out

    def sat_rows(self, rows) -> np.ndarray:
        r = i32(rows)
        out = np.empty((r.size, self.num_clauses), dtype=np.int32)
        check(load().gpap_sat_rows(self._h, _p(r, c_int32), r.size, _p(out, c_int32)), "sat rows")
        return out

    def packed_rows(self, rows) -> np.ndarray:
        """RAW packed words (sat_count | sum << SHIFT), (n, num_long) int64; only length>=3
        clauses have words. sat_rows masks the sum field off, hiding sum corruption from the
        CLEAN gate."""
        r = i32(rows)
        out = np.empty((r.size, self.num_long), dtype=np.int64)
        check(load().gpap_packed_rows(self._h, _p(r, c_int32), r.size, _p(out, c_int64)),
              "packed rows")
        return out

    @property
    def mem_held(self) -> int:
        """Device bytes this engine holds now: formula, rows and call buffers."""
        return int(load().gpap_engine_mem_held(self._h, 0))

    @property
    def mem_held_formula(self) -> int:
        """The FORMULA count: what the engine builds once and keeps, trim included."""
        return int(load().gpap_engine_mem_held(self._h, 1))

    @property
    def mem_held_rows(self) -> int:
        """The ROWS count: what grows with a batch or a call; 0 after a trim."""
        return int(load().gpap_engine_mem_held(self._h, 2))

    @property
    def batch_bound(self) -> "str | None":
        """What set the last batch: "cap", "memory", "limit", "grant", "buffer", "work",
        "useful", "pin", or None before any sizing (docs/ENGINE.md §7)."""
        return BOUNDS.get(int(load().gpap_engine_batch_bound(self._h)))

    def trim(self) -> None:
        """Give the rows back and keep the formula, so another engine on the device sizes as if
        this one held none; the next reset takes them again."""
        check(load().gpap_engine_trim(self._h), "trim")

    def reset_stats(self) -> "tuple[int, int]":
        """(full broadcasts, lite resets) — the lite count proves CLEAN mode removed broadcasts."""
        full = c_int64(0)
        lite = c_int64(0)
        load().gpap_engine_reset_stats(self._h, byref(full), byref(lite))
        return int(full.value), int(lite.value)

    def queue_stats(self) -> "tuple[int, int]":
        """(launches, sets) this engine ran on the queue; (0, 0) where its sweeps ran in chunks
        — under GPAP_QUEUE=0, on a backend without the kernel, or reading row state."""
        launches = c_int64(0)
        jobs = c_int64(0)
        load().gpap_engine_queue_stats(self._h, byref(launches), byref(jobs), None)
        return int(launches.value), int(jobs.value)

    def queue_mode(self) -> "str | None":
        """The kernel the last queued launch ran, "wave" or "scalar"; None if none has run.
        `mode` is the engine's own, the dispatch rule's again once a queued call ends."""
        mode = c_int(0)
        load().gpap_engine_queue_stats(self._h, None, None, byref(mode))
        return {self.MODE_WAVE: "wave", self.MODE_SCALAR: "scalar"}.get(mode.value)

    def flushed_assignment(self) -> np.ndarray:
        out = np.empty(2 * self.num_vars, dtype=np.int8)
        check(load().gpap_engine_flushed_assignment(self._h, _p(out, c_int8)), "flushed assignment")
        return out

    def counters(self) -> Counters:
        c = Counters()
        check(load().gpap_counters_get(self._h, byref(c)), "counters")
        return c

    def __del__(self):
        try:
            if getattr(self, "_h", None):
                load().gpap_engine_free(self._h)
                self._h = None
        except Exception:       # noqa: BLE001 — interpreter shutdown
            pass


class Sampler:
    """Owns a `gpap_sampler*` over an Engine: the sampling chunk loop + adaptive config bandit
    (cpp/src/sample.cpp). Marshalling only — the loop, the bandit, the stop valves and the
    delivery/verify accounting live in the core, shared with the C++ face. The engine must outlive
    the sampler and nothing else may drive it meanwhile; the reference held here keeps it alive
    but does NOT order the destructions, which is why `gpap_sampler_free` touches only itself."""

    def __init__(self, engine: Engine, *, seed: int = 0, k_cap: int = 0):
        lib = load()
        self._e = engine                        # the lifetime guarantee (see class docstring)
        h = c_void_p()
        check(lib.gpap_sampler_create(engine._h, int(seed), int(k_cap), byref(h)),
              "create sampler")
        self._h = h
        self._n_cols = engine.num_vars          # kept-row width for the NEXT run
        self._run_cols = self._n_cols           # ...and the width the LAST run gathered under
        self._last: "SampleStats | None" = None

    @property
    def k(self) -> int:
        return int(load().gpap_sampler_k(self._h))

    def set_k(self, k: int) -> None:
        """Pin the batch (the pin_batch primitive); k <= 0 unpins, and each run sizes it."""
        check(load().gpap_sampler_set_k(self._h, int(k)), "sampler set_k")

    def reseed(self, seed: int) -> None:
        check(load().gpap_sampler_reseed(self._h, int(seed)), "sampler reseed")

    def set_support(self, vars_0based) -> None:
        """Phase-1 variables (0-based). None/empty = no support: one phase over every var."""
        if vars_0based is None or len(vars_0based) == 0:
            check(load().gpap_sampler_set_support(self._h, None, 0), "sampler set_support")
            return
        v = i32(vars_0based)
        check(load().gpap_sampler_set_support(self._h, _p(v, c_int32), len(v)),
              "sampler set_support")

    def set_columns(self, cols_0based) -> None:
        """Kept-row columns (0-based, output order). None/empty = every variable."""
        if cols_0based is None or len(cols_0based) == 0:
            check(load().gpap_sampler_set_columns(self._h, None, 0), "sampler set_columns")
            self._n_cols = self._e.num_vars
            return
        c = i32(cols_0based)
        check(load().gpap_sampler_set_columns(self._h, _p(c, c_int32), len(c)),
              "sampler set_columns")
        self._n_cols = len(c)

    def run(self, n_target: int, configs, *, time_limit_s: float = 0.0, max_chunks: int = 0,
            min_measure_chunks: int = 0, grace_chunks: int = 0, keep_cap: int = 0,
            verify: bool = False, retry_with_lookahead: bool = False,
            support_only: bool = False) -> SampleStats:
        """Run the loop. `configs` = [(random_order, batch, soft), ...] is the PORTFOLIO, one entry
        pinning the algorithm (no bandit); the RNG continues across runs (reseed restarts it).
        Returns the core's stats verbatim."""
        arr = (SampleConfig * len(configs))(
            *[SampleConfig(int(bool(c[0])), int(c[1]),
                           int(bool(c[2])) if len(c) > 2 else 0) for c in configs])
        o = SamplerOptions(int(max_chunks), int(keep_cap), float(time_limit_s),
                           int(min_measure_chunks), int(grace_chunks), int(verify),
                           int(retry_with_lookahead), int(support_only))
        st = SampleStats()
        check(load().gpap_sampler_run(self._h, int(n_target), arr, len(configs), byref(o),
                                      byref(st)), "sampler run")
        # Snapshot the column width as the CORE does (gpap_sampler.run_cols_n): it reads kept rows
        # back at `rows * run_cols_n` bytes, so the live mirror would overrun after a narrow.
        self._run_cols = self._n_cols
        self._last = st
        return st

    def config_stats(self, i: int) -> ConfigStats:
        out = ConfigStats()
        check(load().gpap_sampler_config_stats(self._h, int(i), byref(out)),
              "sampler config_stats")
        return out

    def bits(self, i: int = -1, rows: "int | None" = None) -> np.ndarray:
        if rows is None:
            idx = int(self._last.best_config) if (i < 0 and self._last is not None) else max(i, 0)
            rows = int(self.config_stats(idx).kept_rows)
        # zeros, not empty: the core writes min(capacity, kept) rows, so an over-large request
        # would read uninitialized memory in the tail.
        out = np.zeros((int(rows), self._run_cols), dtype=np.uint8)
        if rows:
            check(load().gpap_sampler_bits(self._h, int(i), _p(out, ctypes.c_uint8), int(rows)),
                  "sampler bits")
        return out

    def __del__(self):
        try:
            if getattr(self, "_h", None):
                load().gpap_sampler_free(self._h)
                self._h = None
        except Exception:       # noqa: BLE001 — interpreter shutdown
            pass
