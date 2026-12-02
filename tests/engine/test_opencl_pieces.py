"""Row buffers in pieces (GitHub issue 68): on a device that limits one buffer, the OpenCL plug
holds the row state's row buffers (packed words, trail) in up to `pieces` buffers of whole rows,
and the answers are the ones it gives in one buffer. The bitmap stays one buffer: a trail row is
wider than sixteen bitmap rows, so every batch the pieces allow keeps it under the limit.

The limit comes from `GPAP_OPENCL_MAX_BUFFER`, which the plug reads once, when it first lists its
devices, so each side of a comparison runs in a process of its own (`_child`): one with a limit
far below the batch's row state, one without. Both run the same calls on the same formula, and
every answer they return is compared. Any OpenCL device will do, a CPU one included, which is how
CI runs it. Under Oclgrind each child writes its own report (`_child`).
"""
import json
import os
import subprocess
import sys

import pytest

from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.opencl

# A row of the first formula below: 4 bytes a long clause (677) in the packed words, 4 a variable
# in the trail. Under this limit a piece holds six packed rows and fifteen trail rows, so a batch
# of 91 spans sixteen packed pieces, the last of one row, and every other buffer stays under it.
LIMIT = 16 << 10


def _main_workload(mode: str, shift: int) -> dict:
    """The calls whose answers are compared, in the child process. Returns them as lists."""
    import random

    import numpy as np

    from gpap.engine import _core
    from tests.support import decision_matrix, random_assumptions, random_cnf

    rng = random.Random(68)
    nv = 240
    clauses = random_cnf(rng, nv, 900, kmin=2, kmax=5)
    f = _core.Formula.from_clauses(nv, clauses)
    e = _core.Engine(f, mode=mode, force_shift=shift)
    out = {"num_long": e.num_long, "rows_per_buffer": LIMIT // (4 * e.num_long)}

    # A batch sized by the engine, then one pinned: apply, then every readout of every row.
    out["auto_batch"] = e.check_chunk_size(1 << 20, 4)
    K = 91
    sets = random_assumptions(rng, nv, K, wmax=4)
    e.reset(K)
    e.apply(decision_matrix(sets))
    active, conflict = e.flags()
    rows = np.arange(K, dtype=np.int32)
    out["conflict"] = conflict.astype(int).tolist()
    out["propagated"] = e.num_propagated().tolist()
    out["assignment"] = e.rows_assignment(rows).astype(int).tolist()
    out["packed"] = e.packed_rows(rows).tolist()
    out["sat"] = e.sat_rows(rows).tolist()
    # Complete over the variables the first surviving row assigns, which it does and most rows
    # do not; then soundness and the variable bits over every row that did not conflict.
    alive = np.flatnonzero(~conflict).astype(np.int32)
    asg = np.asarray(out["assignment"])
    mine = np.flatnonzero(asg[alive[0]].reshape(-1, 2).any(axis=1)).astype(np.int32)
    out["complete"] = e.select_complete(e.pair_mask(mine), 0)
    n = e.selection_set(0, alive)
    out["unsound"] = e.check_sound(0)
    out["var_bits"] = e.var_bits(0, np.arange(nv, dtype=np.int32), n).astype(int).tolist()

    # CLEAN: the restore walks every row back to the baseline, across the pieces.
    e.reset(K)
    e.apply_clean(decision_matrix(sets))
    out["clean_conflict"] = e.flags()[1].astype(int).tolist()
    out["clean_packed"] = e.packed_rows(rows).tolist()

    # The chunked check (assignments read back) and the queued sweep (flags only).
    lits, off = [], [0]
    for s in random_assumptions(rng, nv, 240, wmax=4):
        lits += s
        off.append(len(lits))
    lits, off = np.array(lits, np.int32), np.array(off, np.int64)
    c, p, a, _ = e.check_sets(lits, off, assignments=True)
    out["check"] = [c.astype(int).tolist(), p.tolist(), a.astype(int).tolist()]
    c, p, _, _ = e.check_sets(lits, off)
    out["check_queued"] = [c.astype(int).tolist(), p.tolist()]
    # Small enough for the Oclgrind selection (docs/OPENCL.md), past the queue's rows.
    with e.probe_combinations(e.free_literals()[:48], 2) as sweep:
        out["probe2"] = sweep.conflicts().tolist()
    out["queue_mode"] = e.queue_mode()

    # The calls that copy row 0 out of the row state into the baseline while it is in pieces:
    # units folded into the flush, then clauses added; the baseline and a check on it after each.
    e.reset(K)
    out["flushed"] = e.flushed_assignment().astype(int).tolist()
    free = e.free_literals()
    e.assume_units([int(free[0])])
    out["flushed_units"] = e.flushed_assignment().astype(int).tolist()
    e.add_clauses([[int(free[2]), int(free[3]), -int(free[4])]])
    out["flushed_added"] = e.flushed_assignment().astype(int).tolist()
    c, p, _, _ = e.check_sets(lits, off)
    out["check_after"] = [c.astype(int).tolist(), p.tolist()]
    return out


def _wide_workload(mode: str, shift: int) -> dict:
    """A formula of many variables and few clauses: its rows' assignment readout (2N bytes a row)
    is past the limit at 32 rows, the readout slice's least where nothing limits one buffer."""
    import random

    import numpy as np

    from gpap.engine import _core
    from tests.support import decision_matrix, random_assumptions, random_cnf

    rng = random.Random(69)
    nv = 400
    f = _core.Formula.from_clauses(nv, random_cnf(rng, nv, 300, kmin=2, kmax=4))
    e = _core.Engine(f, mode=mode, force_shift=shift)
    K = 64
    sets = random_assumptions(rng, nv, K, wmax=4)
    e.reset(K)
    e.apply(decision_matrix(sets))
    out = {"slice_32": 32 * 2 * nv, "conflict": e.flags()[1].astype(int).tolist(),
           "assignment": e.rows_assignment(np.arange(K, dtype=np.int32)).astype(int).tolist()}
    lits, off = [], [0]
    for s in random_assumptions(rng, nv, 200, wmax=4):
        lits += s
        off.append(len(lits))
    c, p, a, _ = e.check_sets(np.array(lits, np.int32), np.array(off, np.int64), assignments=True)
    out["check"] = [c.astype(int).tolist(), p.tolist(), a.astype(int).tolist()]
    return out


def _queue_workload(mode: str, shift: int) -> dict:
    """A flags-only check of sets so wide that a queued launch's job matrix (4 bytes a literal,
    one buffer) passes the limit at a hundred sets: the queue cuts its blocks to fit."""
    import random

    import numpy as np

    from gpap.engine import _core
    from tests.support import random_assumptions, random_cnf

    rng = random.Random(70)
    nv = 240
    f = _core.Formula.from_clauses(nv, random_cnf(rng, nv, 900, kmin=2, kmax=5))
    e = _core.Engine(f, mode=mode, force_shift=shift)
    lits, off = [], [0]
    for s in random_assumptions(rng, nv, 3000, wmax=40):
        lits += s
        off.append(len(lits))
    c, p, _, _ = e.check_sets(np.array(lits, np.int32), np.array(off, np.int64))
    return {"n": len(off) - 1, "width": max(b - a for a, b in zip(off, off[1:])),
            "conflict": c.astype(int).tolist(), "propagated": p.tolist(),
            "queue_mode": e.queue_mode(), "launches": list(e.queue_stats())}


def _child(args: list, limit: "int | str | None", tmp_path,
           name: str) -> subprocess.CompletedProcess:
    """Run `args` in a process of its own on the OpenCL backend, under `limit` if given, with
    none of the switches that pick a path (the kernel, the queue, CLEAN mode, a memory limit) and
    full queued launches whatever the device says of its watchdog, so both sides of a comparison
    take the same paths and a launch count is exact. Under Oclgrind (docs/OPENCL.md) the child
    writes a report of its own, checked here: Oclgrind empties its report each time a process
    creates a context, so a child left on the parent's report would erase what the tests before
    it found, and its own findings with the next child's."""
    env = dict(os.environ, GPAP_BACKEND="opencl", PYTHONPATH=str(REPO_ROOT),
               GPAP_QUEUE_WATCHDOG="0")
    for name in ("GPAP_KERNEL", "GPAP_QUEUE", "GPAP_CLEAN", "GPAP_MEM_LIMIT",
                 "GPAP_OPENCL_MAX_BUFFER"):
        env.pop(name, None)
    if limit:
        env["GPAP_OPENCL_MAX_BUFFER"] = str(limit)
    report = None
    if env.get("OCLGRIND_LOG"):
        report = tmp_path / f"oclgrind-{name}.log"
        env["OCLGRIND_LOG"] = str(report)
    p = subprocess.run([sys.executable] + args, cwd=REPO_ROOT, env=env, capture_output=True,
                       text=True, timeout=900)
    if report is not None and report.exists() and report.stat().st_size:
        pytest.fail(f"Oclgrind reported in {name}:\n" + report.read_text()[:3000])
    return p


def _run(workload: str, mode: str, shift: int, limit: "int | None", tmp_path) -> dict:
    name = f"{workload}-{mode}-{shift}-{limit or 0}"
    p = _child([__file__, workload, mode, str(shift)], limit, tmp_path, name)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("shift", [16, 8])
def test_row_buffers_in_pieces_answer_as_one_buffer(mode, shift, tmp_path):
    """Under a limit that holds a few rows a buffer, every call answers as it does in one
    buffer: flags, implied counts, assignments, every packed word of every row (so every piece
    boundary is read, and a last piece of one row), the CLEAN restore, selections and soundness,
    the chunked check with its assignments, the flags-only check and a width-2 probe sweep,
    which run on the queue under the limit, and the baseline after units are folded in and
    clauses added, which copy row 0 out of the pieces. And the batch really spans pieces: the
    engine's own batch, and the pinned one, hold more rows than one buffer does."""
    split = _run("main", mode, shift, LIMIT, tmp_path)
    whole = _run("main", mode, shift, None, tmp_path)
    assert split["rows_per_buffer"] >= 2 and 91 % split["rows_per_buffer"] != 0
    assert split["auto_batch"] > split["rows_per_buffer"], split["auto_batch"]
    assert 91 > 3 * split["rows_per_buffer"]
    # Under the limit the queue has fewer rows than the sweep has sets, so it runs there; with
    # its batch in one buffer the sweep has fewer sets than the queue's rows and runs in chunks.
    assert split["queue_mode"] is not None
    for key in whole:
        if key in ("auto_batch", "queue_mode"):
            continue                     # the batch, and with it the path, differ: the answers not
        assert split[key] == whole[key], key
    assert 0 < whole["complete"] < 91 and whole["unsound"] == 0
    assert 0 < sum(whole["conflict"]) < len(whole["conflict"])
    assert whole["flushed_units"] != whole["flushed"]      # the unit did move the baseline


@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_a_readout_whose_32_rows_pass_the_limit_is_cut_to_fit(mode, tmp_path):
    """Every buffer but the row state stays one buffer under the limit, a readout slice included:
    where 32 rows of a (rows, 2N) readout are past it, the slice is what one buffer holds, and
    the assignments, of the rows and of a chunked check, are the ones read in one buffer."""
    split = _run("wide", mode, 16, LIMIT, tmp_path)
    whole = _run("wide", mode, 16, None, tmp_path)
    assert split["slice_32"] > LIMIT
    for key in whole:
        if key != "slice_32":
            assert split[key] == whole[key], key


@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_the_queues_job_blocks_are_cut_to_one_buffer(mode, tmp_path):
    """A queued launch's job matrix is one buffer, so under the limit a launch takes no more sets
    than it holds (QueuedCall::begin). With full launches, a check of 3,000 sets of up to 40
    literals runs in exactly ceil(sets / (limit / (4 bytes x the widest set))) launches, and
    answers as the same check in one buffer."""
    split = _run("queue", mode, 16, LIMIT, tmp_path)
    whole = _run("queue", mode, 16, None, tmp_path)
    per_launch = LIMIT // (4 * split["width"])
    assert split["queue_mode"] is not None
    assert split["launches"] == [-(-split["n"] // per_launch), split["n"]]
    assert split["launches"][0] > 1
    for key in ("conflict", "propagated"):
        assert split[key] == whole[key], key
    assert 0 < sum(whole["conflict"]) < whole["n"]


def test_a_buffer_past_the_limit_is_refused_as_memory_with_the_limit_named(tmp_path):
    """Every buffer but the row state is one buffer, and the plug checks each against the limit
    itself, so on any runtime one past it fails as a memory error naming the limit. A formula's
    occurrence lists are wider than any one of its rows (8 bytes a variable, 4 an occurrence),
    so a formula too big for the limit is refused when its engine is created, before a batch is
    sized; a row past the limit fits no row (tests/engine/test_size_rows.py)."""
    code = (
        "import random\n"
        "from gpap.engine import _core\n"
        "from tests.support import random_cnf\n"
        "f = _core.Formula.from_clauses(300, random_cnf(random.Random(1), 300, 1500, kmin=3,"
        " kmax=4))\n"
        "try:\n"
        "    _core.Engine(f)\n"
        "except _core.GpapMemoryError as ex:\n"
        "    print('refused:', ex)\n"
    )
    p = _child(["-c", code], 4 << 10, tmp_path, "refused")
    assert "refused:" in p.stdout, (p.stdout, p.stderr[-2000:])
    assert "past the 4096 bytes this device allows in one buffer" in p.stdout, p.stdout


def test_a_malformed_limit_is_an_error(tmp_path):
    """GPAP_OPENCL_MAX_BUFFER is bytes: anything else fails the device listing, never runs
    unlimited."""
    code = "from gpap.engine import _core\n_core.Engine(_core.Formula.from_clauses(2, [[1, 2]]))\n"
    p = _child(["-c", code], "16k", tmp_path, "malformed")
    assert p.returncode != 0 and "GPAP_OPENCL_MAX_BUFFER" in p.stderr, p.stderr[-2000:]


if __name__ == "__main__":
    work = {"main": _main_workload, "wide": _wide_workload, "queue": _queue_workload}[sys.argv[1]]
    print(json.dumps(work(sys.argv[2], int(sys.argv[3]))))
