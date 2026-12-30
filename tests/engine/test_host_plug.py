"""A host's own GPU plug (`gpap::engine_create_on`, cpp/include/gpap/gpu_api.hpp), checked by
running two C++ programs.

The gpap_host_plug example is a plug that forwards to GPAP's own plug for $GPAP_BACKEND and
records the calls. It checks that an engine on it mines what `gpap_engine_create`'s engine
mines, reports the plug's backend name, makes the plug current before allocating, chooses its
kernel from the plug's `resident_warps()`, checks its clock as its own, that a refused create
frees the plug exactly once, that a plug without the int64 word's kernels refuses a formula
that needs that word when the engine is created, naming the kernel, and that a change of the
clauses uploads the change alone, is a rebuild on a plug without its kernels or under GPAP_SPLICE=0,
runs both ways under GPAP_SPLICE=check, which fails where they differ, keeps the old formula where
a launch fails, and counts every byte it took.

The gpap_test_host_memory driver is a plug over host memory that runs no kernel and reports the
memory it is given, so the batch an engine on a host's plug sizes is checked with no device.

Skipped unless the examples are built (scripts/build_core.sh).
"""
import os
import subprocess

import pytest

from tests.conftest import REPO_ROOT
from tests.support import example_binary, need_binary

HOST_PLUG_BIN = example_binary("gpap_host_plug")
HOST_MEMORY_BIN = example_binary("gpap_test_host_memory")

TOTAL, DEVICE, GRANT = 0, 1, 2              # gpap::GpuMemory::Source
BOUND_MEMORY, BOUND_GRANT = 2, 4            # gpap_bound
MiB, GiB = 1 << 20, 1 << 30


@pytest.mark.engine
@pytest.mark.parametrize("cnf", [None, "unit_prop_chain.cnf", "conflict_2v.cnf"])
def test_an_engine_on_a_host_plug_keeps_the_plug_contract(cnf):
    """An engine on a recording plug over GPAP's own mines what `gpap_engine_create`'s mines, and
    keeps the contract the module docstring lists, on each formula (or the built-in one)."""
    need_binary(HOST_PLUG_BIN)
    args = [str(HOST_PLUG_BIN)]
    if cnf:
        args.append(os.path.join(REPO_ROOT, "tests", "test_data", cnf))
    run = subprocess.run(args, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "all checks passed" in run.stdout, run.stdout


def _sized(*plugs, reserve=None):
    """The batch an engine on a plug over host memory sizes for a check, as (rows, bound, row
    bytes, message) for each plug (source, free, total), with GPAP_MEM_RESERVE=`reserve` (None:
    unset) and no limit or budget cap from the caller's shell."""
    need_binary(HOST_MEMORY_BIN)
    env = {k: v for k, v in os.environ.items()
           if k not in ("GPAP_MEM_RESERVE", "GPAP_MEM_LIMIT", "GPAP_VRAM_BUDGET_MIB")}
    if reserve is not None:
        env["GPAP_MEM_RESERVE"] = reserve
    run = subprocess.run([str(HOST_MEMORY_BIN)],
                         input="".join(f"{s} {f} {t}\n" for s, f, t in plugs),
                         capture_output=True, text=True, env=env, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    out = []
    for line in run.stdout.splitlines():
        rows, bound, row_bytes, message = line.split(" ", 3)
        out.append((int(rows), int(bound), int(row_bytes), message))
    assert len(out) == len(plugs), run.stdout
    return out


@pytest.mark.core
@pytest.mark.parametrize("source", [DEVICE, TOTAL])
def test_an_engine_on_a_host_plug_keeps_the_memory_reserve(source):
    """A plug that reports measured free memory (DEVICE) or only its device's total (TOTAL)
    leaves its engine GPAP's memory reserve, 1 GiB by default, as GPAP's own engines keep it:
    with the reserve's worth reported, no row fits and the message names the reserve and the
    one setting that reaches it, GPAP_MEM_RESERVE (gpap_set_mem_reserve sets a device of GPAP's
    own); with 512 MiB more, the rows fit in those 512 MiB. Before, such an engine planned on
    the reserve too: 0.94 GiB of rows where GPAP's own engine had none."""
    (none, _, _, message), (rows, bound, row_bytes, _) = _sized(
        (source, GiB, GiB), (source, GiB + 512 * MiB, GiB + 512 * MiB))
    assert none == 0 and "memory reserve of 1.0 GiB" in message, message
    assert "GPAP_MEM_RESERVE" in message and "gpap_set_mem_reserve" not in message, message
    assert bound == BOUND_MEMORY and 0 < rows * row_bytes <= 512 * MiB


@pytest.mark.core
def test_a_host_plugs_grant_keeps_no_reserve():
    """A GRANT is the host's own count of what GPAP may take, so no reserve comes out of it,
    whatever GPAP_MEM_RESERVE says: a grant of 1 GiB sizes the same batch, of nearly the whole
    GiB, with the reserve unset (1 GiB) or set to 512M."""
    want = _sized((GRANT, GiB, 8 * GiB))
    (rows, bound, row_bytes, _), = want
    assert bound == BOUND_GRANT and rows * row_bytes > 0.9 * GiB
    assert _sized((GRANT, GiB, 8 * GiB), reserve="512M") == want


@pytest.mark.core
def test_gpap_mem_reserve_sets_a_host_plugs_reserve():
    """A host plug's reserve is read as GPAP's own engines read it, from GPAP_MEM_RESERVE, else
    1 GiB. With 1 GiB free, 256M leaves the rows 768 MiB and "none" the whole GiB. A share is of
    the total the plug reports, 25% of 4 GiB being all of the free GiB, and a share of a total
    the plug does not report is refused with the reason."""
    plug = (DEVICE, GiB, 4 * GiB)
    (rows, bound, row_bytes, _), = _sized(plug, reserve="256M")
    assert bound == BOUND_MEMORY and 512 * MiB < rows * row_bytes <= 768 * MiB
    (rows, bound, row_bytes, _), = _sized(plug, reserve="none")
    assert bound == BOUND_MEMORY and 768 * MiB < rows * row_bytes <= GiB
    (rows, _, _, message), = _sized(plug, reserve="25%")
    assert rows == 0 and "memory reserve of 1.0 GiB" in message, message
    (rows, _, _, message), = _sized((DEVICE, GiB, 0), reserve="25%")
    assert rows == 0 and "needs the device's total memory" in message, message


@pytest.mark.core
def test_a_queued_call_under_a_hosts_grant_holds_its_own_rows_alone():
    """A host that runs several engines on a device reports a grant, and no engine sees the others:
    so a queued call gives back the rows of a bigger one before it, which under a memory limit the
    only engine there would keep. And after a host lowers the grant below what is held, the next
    call runs, whose rows are all given back before one is taken, and so does one sized by what is
    left then. Fails if a call keeps rows under a grant, or takes a buffer while the others still
    hold the old rows: that was refused, on every later call."""
    need_binary(HOST_MEMORY_BIN)
    env = {k: v for k, v in os.environ.items()
           if k not in ("GPAP_MEM_RESERVE", "GPAP_MEM_LIMIT", "GPAP_VRAM_BUDGET_MIB")}
    run = subprocess.run([str(HOST_MEMORY_BIN), "lowered"], capture_output=True, text=True, env=env,
                         timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    calls = [line.split(" ", 4) for line in run.stdout.splitlines()]
    assert [(int(n), st, why) for n, st, _, _, why in calls] == \
        [(n, "0", "-") for n in (1000, 10, 1000, 10, 600)], run.stdout
    held = [int(c[2]) for c in calls]
    assert held[1] < 0.1 * held[0], "the small call kept the big one's rows"
    assert int(calls[3][3]) < held[2], "precondition: the grant dropped below what was held"
    assert all(h <= int(c[3]) for h, c in zip(held, calls)), run.stdout
