"""The batch cap, the `GPAP_VRAM_BUDGET_MIB` ceiling, and the batch-size API.

The cap is a number of rows per resident warp: a card saturates at a multiple of the warps it
keeps resident, so the cap follows the card. Where the warp count is unknown (OpenCL, a CPU
device) it is one fixed number. It is a saturation limit, not a memory bound (`compute_k_safe`
keeps a chunk inside VRAM), and it must not depend on free memory, which is not reproducible.
"""
import os

import pytest

from gpap.engine.calibrate import default_k_cap, resolve_k_cap
from tests.conftest import REPO_ROOT
from tests.support import cuda_alloc

# Spelled out, not imported, so an edit to either fails here. Changing one changes every run's
# batch, so recorded sweeps stop being comparable.
EXPECTED_ROWS_PER_WARP = 64
EXPECTED_CAP = 262_144                  # where the resident warps are unknown
REPO = REPO_ROOT


@pytest.fixture(autouse=True)
def _no_vram_cap(monkeypatch):
    """A `GPAP_VRAM_BUDGET_MIB` in the caller's shell would cap every budget in this file."""
    monkeypatch.delenv("GPAP_VRAM_BUDGET_MIB", raising=False)


@pytest.mark.gpu
def test_the_cap_is_rows_per_resident_warp():
    """On CUDA the cap is 64 rows per resident warp; on OpenCL, which cannot count resident
    warps, it is the fixed cap. Before, it was the fixed cap on every card, a different number
    of rows per resident warp on each (MEMORY_FINDINGS.md §8)."""
    from gpap.engine import _core
    warps = _core.resident_warps(0)
    want = EXPECTED_ROWS_PER_WARP * warps if warps > 0 else EXPECTED_CAP
    if os.environ.get("GPAP_BACKEND", "cuda") != "opencl":
        assert warps > 0
    assert default_k_cap(0) == _core.default_k_cap(0) == want


def test_resolve_passes_explicit_values_through_untouched():
    """An int passes through unchanged and None stays None (GPUSampler's "no cap"), without a
    call into the core; only "auto" resolves, to the default."""
    assert resolve_k_cap(1234) == 1234
    assert resolve_k_cap(None) is None


@pytest.mark.core
def test_auto_resolves_to_the_default_cap():
    """"auto" is the core's default cap for the device: the batch every face gets unasked."""
    assert resolve_k_cap("auto", 0) == default_k_cap(0)


def test_gpusampler_defaults_to_auto():
    """A direct GPUSampler user gets the same batch as the pipeline."""
    import inspect

    from gpap.sampling.sampler import GPUSampler
    assert inspect.signature(GPUSampler.__init__).parameters["k_cap"].default == "auto"


@pytest.mark.core
def test_core_and_python_caps_agree():
    """calibrate.py and cpp/src/calibrate.cpp give the same cap, so C++ and Python callers size
    a formula the same way; where the core counts no resident warps it is the fixed cap."""
    from gpap.engine import _core
    assert _core.default_k_cap(0) == default_k_cap(0)
    if _core.resident_warps(0) <= 0:
        assert _core.default_k_cap(0) == EXPECTED_CAP


@pytest.mark.gpu
def test_auto_is_stable_across_calls():
    """The cap does not depend on free VRAM: allocating between calls does not move it."""
    before = default_k_cap(0)
    with cuda_alloc(int(3e8)):                                   # ~300 MB of "something else"
        assert default_k_cap(0) == before
    assert default_k_cap(0) == before


# ---------------------------------------------------------------- the VRAM budget ceiling
# `GPAP_VRAM_BUDGET_MIB` lets a larger card size the same K as a recorded run, since K is
# memory-bound on big formulas. It is a ceiling (a smaller card still reports less), applied once
# in gpap_mem_available so every consumer sees it.

@pytest.mark.gpu
def test_vram_budget_cap_is_a_ceiling_not_a_floor(monkeypatch):
    from gpap.engine import _core
    uncapped = _core.mem_available(0)
    assert uncapped > 0
    monkeypatch.setenv("GPAP_VRAM_BUDGET_MIB", str(max(1, uncapped // (1 << 20) // 2)))
    assert _core.mem_available(0) == pytest.approx(uncapped / 2, rel=0.01)
    # Above what the card has, the card binds: the cap never adds memory.
    monkeypatch.setenv("GPAP_VRAM_BUDGET_MIB", str(uncapped // (1 << 20) * 4))
    assert _core.mem_available(0) == pytest.approx(uncapped, rel=0.001)


@pytest.mark.gpu
def test_a_fraction_scales_the_capped_budget(monkeypatch):
    """`fraction` scales the engine's own budget after GPAP_VRAM_BUDGET_MIB caps it: 0.8 of a
    64 MiB cap is 0.8 of 64 MiB. Before, the core took the fraction first, so wherever the cap
    bound, 0.8 returned the whole cap."""
    from gpap.engine.calibrate import gpu_mem_available
    monkeypatch.setenv("GPAP_VRAM_BUDGET_MIB", "64")
    assert gpu_mem_available(0, 0.8) == int(0.8 * (64 << 20))


@pytest.mark.gpu
@pytest.mark.parametrize("value", ["", "0", "-1", "bogus"])
def test_vram_budget_cap_ignores_meaningless_values(monkeypatch, value):
    """An empty, zero, negative or unparsable value means no cap, not a cap of zero (which
    would size K=1)."""
    from gpap.engine import _core
    uncapped = _core.mem_available(0, 0.80)
    monkeypatch.setenv("GPAP_VRAM_BUDGET_MIB", value)
    assert _core.mem_available(0, 0.80) == uncapped


def test_vram_budget_cap_reporter_matches_the_env(monkeypatch):
    """`vram_budget_cap` only reports the cap (the core clamps), but must parse it the same way
    so a row's provenance matches the budget that sized it."""
    from gpap.engine.calibrate import vram_budget_cap
    assert vram_budget_cap() == 0
    monkeypatch.setenv("GPAP_VRAM_BUDGET_MIB", "18120")
    assert vram_budget_cap() == 18120 << 20
    for junk in ("", "0", "-5", "bogus"):
        monkeypatch.setenv("GPAP_VRAM_BUDGET_MIB", junk)
        assert vram_budget_cap() == 0


#: Values that two plausible parsers read differently: `1e3` and `1024abc` under C's
#: numeric-prefix rule, `1_000` under Python's int(), and the huge ones overflow the MiB -> bytes
#: shift.
CAP_GRAMMAR_CASES = [("", 0), ("   ", 0), ("0", 0), ("-1", 0), ("bogus", 0),
                     ("1e3", 0), ("1024.5", 0), ("1024abc", 0), ("1_000", 0), ("0x400", 0),
                     ("2048", 2048), (" 2048 ", 2048), ("+2048", 2048),
                     ("17592186045440", 0), ("99999999999999999999", 0)]


@pytest.mark.parametrize(("value", "want_mib"), CAP_GRAMMAR_CASES)
def test_the_cap_grammar_is_one_grammar(monkeypatch, value, want_mib):
    """The Python reader of the cap. The engine clamps in C++ (`env_budget_cap`) while the rival
    harness and `gpap info` read the variable in Python; if they disagreed, only one side of a
    head-to-head would be capped. The core is held to the same table below."""
    from gpap.engine.calibrate import vram_budget_cap_mib
    monkeypatch.setenv("GPAP_VRAM_BUDGET_MIB", value)
    assert vram_budget_cap_mib() == want_mib


@pytest.mark.gpu
@pytest.mark.parametrize(("value", "want_mib"), CAP_GRAMMAR_CASES)
def test_the_core_reads_the_cap_grammar_the_same_way(monkeypatch, value, want_mib):
    """The core exposes the clamp only through its effect: a cap below free memory must bind
    exactly."""
    from gpap.engine import _core
    uncapped = _core.mem_available(0, 1.0)
    monkeypatch.setenv("GPAP_VRAM_BUDGET_MIB", value)
    got = _core.mem_available(0, 1.0)
    if want_mib and (want_mib << 20) < uncapped:
        assert got == want_mib << 20, f"the core parsed {value!r} differently"
    else:
        assert got == uncapped, f"the core capped on {value!r} where Python read no cap"


@pytest.mark.gpu
def test_the_vram_cap_actually_moves_the_sampler_batch(monkeypatch):
    """The budget cap reaches the sampler's K, not only `mem_available`.

    With no batch cap, the budget is set low enough that the memory bound decides K, and two
    budgets are compared."""
    from gpap.engine.calibrate import row_bytes
    smp = _tiny_sampler(None)                    # k_cap None: the memory bound decides
    wide, N, num_long = smp.K, smp.engine.num_vars, smp.engine.num_long
    shift = smp.engine.shift
    # a budget admitting an eighth of what the uncapped card does
    mib = max(1, (wide // 8) * row_bytes(num_long, N, shift=shift) // (1 << 20))
    monkeypatch.setenv("GPAP_VRAM_BUDGET_MIB", str(mib))
    narrow = _tiny_sampler(None).K
    assert narrow < wide, f"the cap did not reach K ({narrow} vs {wide} at {mib} MiB)"
    # What a call allocates after it is sized, which every bound counts (exact_terms in
    # cpp/src/engine.cpp), restated: 17 bytes a row, and 72 N + 8 bitmap words + 4 KiB once;
    # and the readout slice the default budget sets aside, a sixteenth of it (engine_batch).
    budget = mib << 20
    later_fixed = 72 * N + 8 * ((2 * N + 31) // 32) + 4096
    slice_aside = max(min(budget // 16, 256 << 20) - 64 * N, 0)
    assert narrow == (budget - later_fixed - slice_aside) // \
        (row_bytes(num_long, N, shift=shift) + 17), \
        "K under a cap must be the memory model's own answer for exactly that budget"


# ---------------------------------------------------------------- the batch-size API
# `batch_size` is the batch a chunk runs and `pin_batch` the way to bound it (an unbounded one
# can exhaust host RAM; see tests/sampling/test_circuits.py::_collecting_sampler). The per-row
# model is the engine's exact allocation list (cpp/src/calibrate.cpp).

def _tiny_sampler(k_cap):
    from gpap.sampling.sampler import GPUSampler
    clauses = [[1, 2], [-1, 3], [-2, -3], [2, 3, 4], [-4, 1]]
    return GPUSampler.from_clauses(5, clauses, 0, k_cap=k_cap, seed=1)


@pytest.mark.gpu
def test_batch_size_is_the_calibrated_k():
    smp = _tiny_sampler(1024)
    assert smp.batch_size == smp.K == 1024, "the cap binds on a tiny formula"


@pytest.mark.gpu
@pytest.mark.parametrize("n", [1, 7, 512, 100_000])
def test_pin_batch_is_exact_and_idempotent(n):
    smp = _tiny_sampler(1024)
    assert smp.pin_batch(n) == n and smp.batch_size == n
    assert smp.pin_batch(n) == n, "pinning twice must not drift"


@pytest.mark.gpu
def test_pinned_batch_restores(monkeypatch):
    """The block holds its pin, the sized batch too, and then what was there comes back: no pin
    (the next run sizes the batch again, here under a smaller budget), or the caller's own pin.
    Before, a pin of the sized batch was no pin, so a run inside the block re-sized it, and the
    block then put the old batch back by value, which pinned the sampler at a stale batch."""
    smp = _tiny_sampler(100_000)
    before = (smp.K, smp.batch_size)
    with smp.pinned_batch(16):
        assert smp.batch_size == 16
    assert (smp.K, smp.batch_size) == before
    run = lambda: smp._smp.run(10**9, [(True, 8, False)], max_chunks=1, keep_cap=0)  # noqa: E731
    monkeypatch.setenv("GPAP_VRAM_BUDGET_MIB", "1")
    with smp.pinned_batch(smp.K):                # the batch the run would size, before the cut
        run()
        assert smp.K == 100_000, "a pin of the sized batch was not held"
    run()
    assert smp.K < 100_000, "the block left the sampler pinned"
    monkeypatch.delenv("GPAP_VRAM_BUDGET_MIB")
    smp.pin_batch(64)
    with smp.pinned_batch(16):
        assert smp.batch_size == 16
    monkeypatch.setenv("GPAP_VRAM_BUDGET_MIB", "1")
    run()
    assert smp.K == 64, "the caller's own pin did not come back"


@pytest.mark.gpu
def test_a_runs_result_reports_the_batch_it_ran(monkeypatch):
    """sample() reports the batch its run used, which the run sizes at its start: after the
    budget is cut, the result's K is the new, smaller batch, and the attempts are K per chunk.
    Before, the result carried the batch read before the run."""
    smp = _tiny_sampler(100_000)
    assert smp.K == 100_000
    monkeypatch.setenv("GPAP_VRAM_BUDGET_MIB", "1")
    out = smp.sample(10**9, configs=[(True, 8, False)], max_chunks=1, collect=False)
    assert out["K"] == smp.K < 100_000
    assert out["n_chunks"] == 1


@pytest.mark.core
def test_row_bytes_matches_the_engine_allocation_list():
    """The per-row model is the allocation list, restated here so that a buffer added to
    ensure_state() but not to calibrate.cpp fails the test."""
    from gpap.engine.calibrate import row_bytes, trail_cap
    for M, N in [(2215, 1494), (14505, 5701), (201437, 77151)]:
        for shift, word in ((16, 4), (8, 4), (32, 8)):       # the int64 word: 8 bytes a clause
            want = (word * M                           # packed clause word
                    + 4 * ((2 * N + 31) // 32)         # assignment bitmap
                    + 4 * trail_cap(N)                 # trail
                    + 2 + 16 + 3)                      # flags + counters + selection masks
            assert row_bytes(M, N, shift=shift) == want, (M, N, shift)


@pytest.mark.core
def test_k_calibration_matches():
    """Python's compute_k_safe is the binding of cpp/src/calibrate.cpp, not a second copy."""
    from gpap.engine import _core
    from gpap.engine.calibrate import compute_k_safe as py_k
    for M, N in [(4407, 1701), (109432, 42051), (201437, 77151)]:
        for budget in (1 << 30, 6 << 30):
            for cap in (0, 16384):
                for shift in (16, 32):
                    assert _core.compute_k_safe(M, N, budget, cap or None, shift=shift) == \
                        py_k(M, N, budget, cap=cap or None, shift=shift)
            assert py_k(M, N, budget, shift=32) < py_k(M, N, budget, shift=16), \
                "the int64 word costs rows"


@pytest.mark.core
def test_the_layout_is_keyword_only_so_a_0_5_call_fails():
    """`shift` is keyword-only in both sizing functions of `_core` and `calibrate`. A 0.5 call
    passed the trail (`_core.row_bytes`) or the memory (`compute_k_safe`) third; it now raises
    instead of sizing with that number as the packed word's layout."""
    from gpap.engine import _core, calibrate
    old_calls = ((_core.row_bytes, (2215, 1494, _core.trail_cap(1494))),
                 (_core.compute_k_safe, (2215, 1494, 1 << 30, 0)),
                 (calibrate.row_bytes, (2215, 1494, 16)),
                 (calibrate.compute_k_safe, (2215, 1494, 1 << 30)))
    for fn, args in old_calls:   # a missing `shift`, or one positional argument too many
        with pytest.raises(TypeError, match="shift|positional"):
            fn(*args)
    assert calibrate.row_bytes(2215, 1494, shift=16) == \
        _core.row_bytes(2215, 1494, _core.trail_cap(1494), shift=16)


@pytest.mark.core
def test_trail_cap_is_the_variable_count_plus_one_wavefront():
    """The trail is num_vars entries (a variable is pushed at most once) plus one wavefront,
    because the wave paths append a whole wavefront with no bound test. It depends on nothing
    else, neither the decision batch nor the assumption width. Keep the slack in step with
    WAVE_W."""
    from gpap.engine.calibrate import trail_cap
    wave_w = 32                                  # cpp/tools/build_kernels.py::WAVE_W
    assert trail_cap(1494) == 1494 + wave_w
    assert trail_cap(0) == wave_w and trail_cap(7) == 7 + wave_w, "affine in N, one rule"
    import inspect
    assert list(inspect.signature(trail_cap).parameters) == ["num_vars"], \
        "no decision-batch or assumption-width parameter may come back"


def test_trail_cap_has_exactly_one_definition():
    """The engine's allocator and gpap_row_bytes use the same trail function, so the sizing
    model describes the real allocation."""
    import re
    src = open(os.path.join(REPO, "cpp", "src", "engine.cpp")).read()
    assert "gpap_trail_cap(" in src, "the engine must call the shared rule"
    assert not re.search(r"^\s*(constexpr|static).*kTrailSlack", src, re.M), \
        "engine.cpp must not carry a second copy of the slack"


@pytest.mark.gpu
def test_pipeline_reports_the_resolved_cap():
    """A row records the cap in force, so a small K can be traced to the cap or to a small
    GPU."""
    from gpap.sampling.pipeline import sample_clauses
    dev = 0
    clauses = [[1, 2], [-1, 3], [-2, -3], [2, 3, 4]]
    info = sample_clauses(4, clauses, None, dev, n_time=200, time_limit=5.0, mine=False)
    assert info["engine"]["k_cap"] == default_k_cap(dev)
    assert info["engine"]["K"] <= info["engine"]["k_cap"]




# ---------------------------------------------------------------- one engine, many calls
# Free memory already excludes the rows an engine holds from its last batch, and its next batch
# reuses those buffers. A sizing that does not count them back gets what the last batch left
# free, so every call after the first ran a fraction of the batch (#56).

_WIDE_CLAUSES = [[1, 2, 3], [-1, -2], [4, 5, 6]]


def _wide_nv(device=0):
    """Variables enough that the trail alone (4N bytes a row) fills the card's memory in half
    the device's cap of rows, so the batch is memory-bound, never the cap, on any card: a
    capped batch cannot shrink, and the test would prove nothing. At least 150,000."""
    from gpap.engine import _core
    total, cap = _core.device_info(device).total_bytes, _core.default_k_cap(device)
    return max(150_000, -(-total // (2 * cap)))


def _hold_a_batch(engine, how, rows):
    """Leave `rows` rows of state allocated on `engine`, the way a caller does."""
    import numpy as np
    if how == "check_sets":
        lits = np.tile(np.array([1, 4, -2], dtype=np.int32), rows)
        engine.check_sets(lits, np.arange(rows + 1, dtype=np.int64) * 3, chunk=rows)
    else:
        with engine.probe_combinations(None, 1, max_tuples=rows, batch=rows):
            pass


@pytest.mark.gpu
@pytest.mark.parametrize("how", ["check_sets", "probe sweep"])
def test_a_later_call_on_one_engine_sizes_the_same_batch(monkeypatch, how):
    """After one call has allocated its batch, the same engine sizes the same batch again: the
    batch is a function of the formula and the card, not of call history. Uncounted, the second
    call got about a sixth of the first (CPP_BACKEND_FINDINGS.md §7). The first call holds a
    quarter of the batch, in chunks: enough that losing it shows, without filling the device. A
    queued call holds a row per resident warp, on a big card so few percent of the batch that
    losing them would pass."""
    from gpap.engine import _core
    monkeypatch.setenv("GPAP_QUEUE", "0")            # read when the engine is created
    e = _core.Engine(_core.Formula.from_clauses(_wide_nv(), _WIDE_CLAUSES))
    try:
        k0 = e.check_chunk_size(1 << 40, 3)
        # The device's own cap: on CUDA it follows the resident warps (EXPECTED_CAP is only
        # OpenCL's), so a memory-bound batch on a big card can pass EXPECTED_CAP.
        assert k0 < _core.default_k_cap(0), "the batch must be memory-bound to show anything"
        rows = max(1, k0 // 4)
        _hold_a_batch(e, how, rows)
        assert e.K == rows, "the first call must hold its rows to show anything"
        k1 = e.check_chunk_size(1 << 40, 3)
        # 5%: a call can leave a little less free than its buffers' sizes
        # (CPP_BACKEND_FINDINGS.md §7); uncounted, the quarter held would be lost.
        assert abs(k1 - k0) <= k0 // 20, (k0, k1)
    finally:
        del e        # a failure's traceback would keep the engine's VRAM for the next case
