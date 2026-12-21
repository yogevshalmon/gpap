"""Batch sizing and kernel dispatch: a binding, not a second implementation.

The model lives in `cpp/src/calibrate.cpp` and this module calls it through the ABI. Do not
write the arithmetic out here as well: a drifted memory model does not raise, it spills to host
RAM or silently sizes the batch a third too small. Change the C++ and both faces move together.
Python keeps only the `"auto"` sentinel. A `device` here is a device number of the backend
$GPAP_BACKEND names, as everywhere (`gpap.engine.device`).

    compute_k_safe / row_bytes / trail_cap   -> cpp/src/calibrate.cpp   (the memory model)
    default_k_cap / resolve_k_cap            -> the batch ceiling
    dispatch_mode                            -> scalar or wave for a formula + batch
"""
from gpap.engine import _core
from gpap.engine.device import resolve_device


def trail_cap(num_vars: int) -> int:
    """Trail slots one row needs: a function of the variable count alone, not of how many
    literals are assumed or decided at once (every push is deduplicated against the assignment
    bitmap). So there is no ceiling on the decision batch B: deciding the whole support in one
    round is supported, and is what "B >= |support| is exactly uniform" uses. Proof:
    cpp/src/calibrate.cpp::gpap_trail_cap."""
    return _core.trail_cap(num_vars)


def row_bytes(num_long: int, N: int, *, shift: int) -> int:
    """Device bytes one row of engine state costs: the exact allocation list, not an estimate.

    `num_long` is the state clause count (`BCPEngine.num_long`), not `num_clauses` — only
    length>=3 clauses carry a packed word. Passing the total is the natural misreading and it is
    silent, costing a large fraction of the rows. `shift` is the packed word's layout
    (`BCPEngine.shift`): the int64 word costs twice an int32 one. It is keyword-only here and in
    compute_k_safe, so a 0.5 compute_k_safe call, which passed the memory third, fails instead
    of reading it as the layout. A caller that allocates something else per row should add its
    own term rather than inventing a model."""
    return _core.row_bytes(num_long, N, _core.trail_cap(N), shift=shift)


def gpu_mem_available(device: "int | None" = None, fraction: float = 1.0) -> int:
    """The default budget a new engine's call is sized within on `device` (its rows and what it
    allocates beside them): free VRAM less the memory reserve (on the opencl backend a share of
    the device total, since OpenCL has no free-memory query), times `fraction`; 1, the default,
    is the engine's own budget. `GPAP_VRAM_BUDGET_MIB` caps it, inside `gpap_mem_available`."""
    return _core.mem_available(resolve_device(device), fraction)


#: The `GPAP_VRAM_BUDGET_MIB` grammar, mirroring `env_budget_cap` in cpp/src/calibrate.cpp
#: character for character: optional blanks, an optional '+', digits, nothing else. It is narrow
#: on purpose. C's strtoll takes the longest numeric PREFIX, so a shared value like "1e3" parsed
#: as 1 there and as nothing in Python — the engine capped to 1 MiB while the rival ran uncapped,
#: which is the two-sides-capped-apart failure the cap exists to prevent. Outside the grammar,
#: and past what the shift can hold, the answer is NO CAP rather than a small one.
_CAP_GRAMMAR = __import__("re").compile(r"^[ \t]*\+?([0-9]+)[ \t]*$")
_CAP_MAX_MIB = ((1 << 63) - 1) >> 20


def vram_budget_cap_mib() -> int:
    """The ceiling in MiB, or 0 for "no cap". Gated against the C reader by tests/engine/test_k_cap.py:
    a divergence here caps one side of a comparison and not the other."""
    import os
    m = _CAP_GRAMMAR.match(os.environ.get("GPAP_VRAM_BUDGET_MIB") or "")
    if not m:
        return 0
    mib = int(m.group(1))
    return mib if 0 < mib <= _CAP_MAX_MIB else 0


def vram_budget_cap() -> int:
    """The `GPAP_VRAM_BUDGET_MIB` ceiling in bytes, or 0 when unset — read here only to REPORT
    it (`gpap info`, a result row's provenance). The clamp itself is applied once, in
    `gpap_mem_available`; do not re-apply it in a caller."""
    return vram_budget_cap_mib() << 20


def compute_k_safe(num_long: int, N: int, gpu_mem_bytes: float, cap: "int | None" = None, *,
                   shift: int) -> int:
    """Largest K fitting `gpu_mem_bytes`; `cap` None/0 means uncapped. `num_long`, not
    `num_clauses`, and the packed word's `shift`, keyword-only — see row_bytes."""
    return _core.compute_k_safe(num_long, N, gpu_mem_bytes, cap, shift=shift)


def default_k_cap(device: "int | None" = None) -> int:
    """The library's default batch cap: rows per resident warp on a card that counts them, a
    fixed cap where the warp count is unknown (OpenCL)."""
    return _core.default_k_cap(resolve_device(device))


def resolve_k_cap(k_cap: "int | str | None", device: "int | None" = None) -> "int | None":
    """Resolve the "auto" sentinel to `default_k_cap(device)`; pass ints and None through. All
    three are meaningful: the library's cap, that cap verbatim (what an A/B against a recorded
    sweep needs), and no cap at all."""
    return default_k_cap(device) if k_cap == "auto" else k_cap


def resident_warps(device: "int | None" = None) -> int:
    """Warps this GPU can keep resident at once — SMs x (max threads per SM / 32) — on the
    backend $GPAP_BACKEND names; 0 on opencl, which cannot say."""
    return _core.resident_warps(resolve_device(device))


def dispatch_mode(num_clauses: int, batch: int, device: "int | None" = None) -> str:
    """"wave" or "scalar" for a chunk of `batch` rows of a `num_clauses`-clause formula.

    WAVE hands one row a whole warp, so it pays off once a row has work to spread across the
    lanes, which is a property of the clause count and not of the batch. Do not key this on the
    batch alone: that is a proxy a batch-sizing change invalidates. The rule lives in
    `gpap_dispatch_wave` and is read from there, never mirrored, for the backend $GPAP_BACKEND
    names. Both variants reach the same fixpoints (BCP is confluent), so this is a pure
    launch-flag choice."""
    return "wave" if _core.dispatch_wave(num_clauses, batch, resolve_device(device)) else "scalar"
