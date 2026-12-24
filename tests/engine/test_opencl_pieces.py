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

def _promised(c, p, a=None) -> list:
    """What a check promises (gpap.h, gpap_check_sets): every conflict flag, and the implied
    count and assignment of each set that did not conflict. On a set that conflicted those are a
    snapshot of where propagation stopped, which the batch may move, so they are masked out."""
    import numpy as np

    keep = ~np.asarray(c, dtype=bool)
    out = [np.asarray(c).astype(int).tolist(), np.where(keep, p, -1).tolist()]
    if a is not None:
        out.append(np.where(keep[:, None], a, -1).astype(int).tolist())
    return out


# A row of the first formula below: 4 bytes a long clause (677) in the packed words, 4 a variable
# in the trail. Under this limit a piece holds six packed rows and fifteen trail rows, so a batch
# of 91 spans sixteen packed pieces, the last of one row, and every other buffer stays under it.
LIMIT = 16 << 10
# The same for the int64 packed word (shift 32), whose row is twice as wide: a limit that again
# holds six packed rows of the first formula, and an odd number of trail rows (31), which the
# vivify test needs of both.
LIMIT_WIDE = 34_000


def _limit(shift: int) -> int:
    return LIMIT_WIDE if shift == 32 else LIMIT


def _word(shift: int) -> int:
    """Bytes of one packed word."""
    return 8 if shift == 32 else 4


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
    out = {"num_long": e.num_long,
           "rows_per_buffer": _limit(shift) // (_word(shift) * e.num_long)}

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
    out["check"] = _promised(c, p, a)
    launches = e.queue_stats()[0]
    c, p, _, _ = e.check_sets(lits, off)
    out["check_queued"] = _promised(c, p)
    out["check_queued_launches"] = e.queue_stats()[0] - launches
    # Small enough for the Oclgrind selection (docs/OPENCL.md), past the queue's rows.
    launches = e.queue_stats()[0]
    with e.probe_combinations(e.free_literals()[:48], 2) as sweep:
        out["probe2"] = sweep.conflicts().tolist()
    out["probe2_launches"] = e.queue_stats()[0] - launches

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
    out["check_after"] = _promised(c, p)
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
    out["check"] = _promised(c, p, a)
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
            "check": _promised(c, p), "queue_mode": e.queue_mode(),
            "launches": list(e.queue_stats())}


WIDE = (5, 10, 20, 50)


def _wide_sets_workload(mode: str, shift: int) -> dict:
    """Probe tuples and assumption sets of 5 to 50 literals on a formula with a planted model:
    per width, 600 tuples of distinct variables, half the model's literals (which never
    conflict) and half random, probed, checked flags-only, and checked with every row's
    assignment read back. The launches of each queued call are counted."""
    import random

    import numpy as np

    from gpap.engine import _core
    from tests.support import random_cnf

    rng = random.Random(71)
    nv = 240
    model = [v if rng.random() < 0.5 else -v for v in range(1, nv + 1)]
    clauses = [c if any(lit == model[abs(lit) - 1] for lit in c)
               else [model[abs(c[0]) - 1]] + c[1:]
               for c in random_cnf(rng, nv, 900, kmin=2, kmax=5)]
    e = _core.Engine(_core.Formula.from_clauses(nv, clauses), mode=mode, force_shift=shift)
    out = {"n": 600, "launches": {}}
    for k in WIDE:
        sets = []
        for i in range(out["n"]):
            vs = rng.sample(range(1, nv + 1), k)
            sets.append([model[v - 1] if i % 2 else (v if rng.random() < 0.5 else -v)
                         for v in vs])
        rng.shuffle(sets)
        tuples = np.array(sets, np.int32)
        before = e.queue_stats()
        with e.probe_tuples(tuples) as sweep:
            out[f"probe{k}"] = sweep.conflicts().tolist()
        after = e.queue_stats()
        out["launches"][f"probe{k}"] = [after[0] - before[0], after[1] - before[1]]
        lits = tuples.reshape(-1)
        off = np.arange(out["n"] + 1, dtype=np.int64) * k
        before = e.queue_stats()
        c, p, _, _ = e.check_sets(lits, off)
        after = e.queue_stats()
        out["launches"][f"check{k}"] = [after[0] - before[0], after[1] - before[1]]
        out[f"check{k}"] = _promised(c, p)
        out[f"chunk{k}"] = e.check_chunk_size(out["n"], k)
        c, p, a, _ = e.check_sets(lits, off, assignments=True)
        out[f"check{k}_rows"] = _promised(c, p, a)
    out["chunk100"] = e.check_chunk_size(out["n"], 100)   # sized only: the matrix sets the batch
    return out


# The fixpoint's rows: under the limit, more than three pieces of packed words on both formulas
# below, and no more than the sixteen a row buffer may span.
FIX_ROWS = 64


def _fixpoint_workload(mode: str, shift: int) -> dict:
    """The width-1 fixpoint on the queue's rows, on a chain of folds and on a fold that takes the
    rebase's streaming branch: each fold propagates the units on row 0, copies it out of the
    pieces as the new baseline and rebases every row across them. Per formula: the failed
    literals, the schedule's counts, the root and every row's packed words and assignment
    afterwards."""
    import random

    import numpy as np

    from gpap.engine import _core
    from tests.support import deep_fold, failed_chain

    out = {}
    for which in ("chain", "deep"):
        rng = random.Random(74)
        nv, clauses = (failed_chain(rng, links=30, noise=600)[:2] if which == "chain"
                       else deep_fold(rng))
        e = _core.Engine(_core.Formula.from_clauses(nv, clauses), mode=mode, force_shift=shift)
        with e.probe_fixpoint(batch=FIX_ROWS) as s:
            fx = s.fixpoint_stats()
            got = {"failed": s.conflicts().reshape(-1).tolist(), "probed": int(s.stats.probed),
                   "folds": int(fx.folds), "passes": int(fx.passes), "marked": int(fx.marked)}
        got["queued"] = e.queue_stats()[0]
        got["rows"] = e.K
        got["rows_per_buffer"] = _limit(shift) // (_word(shift) * e.num_long)
        got["root"] = e.flushed_assignment().astype(int).tolist()
        got["packed"] = e.packed_rows(np.arange(e.K, dtype=np.int32)).tolist()
        got["assignment"] = e.rows_assignment(np.arange(e.K, dtype=np.int32)).astype(int).tolist()
        out[which] = got
    return out


def _vivify_workload(mode: str, shift: int) -> dict:
    """gpap_vivify under each rule on the queue's rows: the walk, the windowed walk (program k
    runs work row 2k and base row 2k + 1) and the prefix rule, on 300 clauses the formula
    implies: its own clauses padded with other literals, and the negations of sets that
    propagate to a conflict (the pure-Python reference, so both sides vivify the same clauses).
    Per rule: the keep flags, the rows the call ran on and the kernel it ran; and, since the call
    marks, how many long clauses it left unmarked and whether an engine without them gives the
    same flags. And the rows one buffer holds of the packed words and of the trail under the
    limit."""
    import random

    import numpy as np

    from gpap.engine import _core
    from tests.reference.bcp import lit_idx, ref_bcp
    from tests.support import random_cnf

    rng = random.Random(106)
    nv = 240
    formula = random_cnf(rng, nv, 1000, kmin=2, kmax=5)
    e = _core.Engine(_core.Formula.from_clauses(nv, formula), mode=mode, force_shift=shift)
    clauses = []
    while len(clauses) < 300:
        if rng.random() < 0.5:
            base = rng.choice(formula)
            clause = list(base) + [v if rng.random() < 0.5 else -v
                                   for v in rng.sample(range(1, nv + 1), 4)
                                   if v not in {abs(x) for x in base}]
            rng.shuffle(clause)
            clauses.append(clause)
        else:
            s = [v if rng.random() < 0.5 else -v for v in rng.sample(range(1, nv + 1), 6)]
            if ref_bcp(formula, [lit_idx(x) for x in s])[0]:
                clauses.append([-x for x in s])
    lits = np.array([x for c in clauses for x in c], np.int32)
    off = np.cumsum([0] + [len(c) for c in clauses]).astype(np.int64)
    out = {"packed_rows": _limit(shift) // (_word(shift) * e.num_long),
           "trail_rows": _limit(shift) // (4 * _core.trail_cap(nv))}
    for rule, kw in (("walk", dict(window=1)), ("window", dict(window=8)),
                     ("prefix", dict(prefix=True))):
        call = len(out)
        keep, _ = e.vivify(lits, off, mark=call, **kw)
        out[rule] = keep.astype(int).tolist()
        out[rule + "_rows"] = e.K
        out[rule + "_kernel"] = e.queue_mode()
        unused = e.clause_ids()[e.clause_marks() < call]        # an earlier rule's mark too
        rest = _core.Engine(_core.Formula.from_clauses(nv, formula), mode=mode, force_shift=shift)
        rest.update_clauses(remove=unused)
        out[rule + "_unmarked"] = int(unused.size)
        out[rule + "_enough"] = bool(np.array_equal(rest.vivify(lits, off, **kw)[0], keep))
    return out


def _child(args: list, limit: "int | str | None", tmp_path, name: str,
           extra: "dict | None" = None) -> subprocess.CompletedProcess:
    """Run `args` in a process of its own on the OpenCL backend, under `limit` if given, with
    none of the switches that pick a path (the kernel, the queue, CLEAN mode, a memory limit) and
    full queued launches whatever the device says of its watchdog, so both sides of a comparison
    take the same paths and a launch count is exact. Under Oclgrind (docs/OPENCL.md) the child
    writes a report of its own, checked here: Oclgrind empties its report each time a process
    creates a context, so a child left on the parent's report would erase what the tests before
    it found, and its own findings with the next child's."""
    env = dict(os.environ, GPAP_BACKEND="opencl", PYTHONPATH=str(REPO_ROOT),
               GPAP_QUEUE_WATCHDOG="0")
    for switch in ("GPAP_KERNEL", "GPAP_QUEUE", "GPAP_CLEAN", "GPAP_MEM_LIMIT", "GPAP_SHIFT",
                   "GPAP_OPENCL_MAX_BUFFER", "GPAP_OPENCL_INT64_ATOMICS", "GPAP_QUEUE_CLOCK",
                   "GPAP_QUEUE_SLICE"):
        env.pop(switch, None)
    if limit:
        env["GPAP_OPENCL_MAX_BUFFER"] = str(limit)
    env.update(extra or {})
    report = None
    if env.get("OCLGRIND_LOG"):
        report = tmp_path / f"oclgrind-{name}.log"
        env["OCLGRIND_LOG"] = str(report)
    # A hung child (a planted off-by-one can deadlock PoCL) fails in minutes, not a quarter hour,
    # off Oclgrind, which runs a child many times slower.
    p = subprocess.run([sys.executable] + args, cwd=REPO_ROOT, env=env, capture_output=True,
                       text=True, timeout=900 if report is not None else 180)
    if report is not None and report.exists() and report.stat().st_size:
        pytest.fail(f"Oclgrind reported in {name}:\n" + report.read_text()[:3000])
    return p


def _run(workload: str, mode: str, shift: int, limit: "int | None", tmp_path,
         extra: "dict | None" = None) -> dict:
    tag = "-".join(f"{k}={v}" for k, v in sorted((extra or {}).items()))
    name = f"{workload}-{mode}-{shift}-{limit or 0}{'-' + tag if tag else ''}"
    p = _child([__file__, workload, mode, str(shift)], limit, tmp_path, name, extra)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("shift", [16, 8, 32])
def test_row_buffers_in_pieces_answer_as_one_buffer(mode, shift, tmp_path):
    """Under a limit that holds a few rows a buffer, every call answers as it does in one
    buffer: flags, implied counts, assignments (a check's where its set did not conflict, all
    that gpap.h promises when the batch differs), every packed word of every row (so every piece
    boundary is read, and a last piece of one row), the CLEAN restore, selections and soundness,
    the chunked check with its assignments, the flags-only check and a width-2 probe sweep,
    which run on the queue under the limit, and the baseline after units are folded in and
    clauses added, which copy row 0 out of the pieces. And the batch really spans pieces: the
    engine's own batch, and the pinned one, hold more rows than one buffer does."""
    split = _run("main", mode, shift, _limit(shift), tmp_path)
    whole = _run("main", mode, shift, None, tmp_path)
    assert split["rows_per_buffer"] >= 2 and 91 % split["rows_per_buffer"] != 0
    assert split["auto_batch"] > split["rows_per_buffer"], split["auto_batch"]
    assert 91 > 3 * split["rows_per_buffer"]
    # Under the limit the queue has fewer rows than the sweep has sets, so it runs there; with
    # its batch in one buffer the sweep has fewer sets than the queue's rows and runs in chunks.
    assert split["check_queued_launches"] > 0 and split["probe2_launches"] > 0, split
    for key in whole:
        if key in ("auto_batch", "check_queued_launches", "probe2_launches"):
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
    assert split["check"] == whole["check"]
    assert 0 < sum(whole["check"][0]) < whole["n"]


@pytest.mark.parametrize("mode", ["scalar", "wave"])
def test_wide_probes_and_checks_answer_as_one_buffer(mode, tmp_path):
    """Probe tuples and assumption sets of 5, 10, 20 and 50 literals under the limit: each queued
    launch holds as many as one buffer of their literals takes (81 at 50 literals), so a
    sweep or a flags-only check runs in exactly ceil(n / (limit / (4 bytes x the width)))
    launches; a chunked check's batch is at most what one buffer of its decision matrix holds (4
    bytes a literal too), and exactly that at 100 literals (40 rows), where the matrix and not
    the packed rows' sixteen pieces bound it; it reads every row's assignment back across the
    pieces; and every answer the check promises is the one given in one buffer. The planted
    model's half never conflicts and some of the random half does, at every width."""
    split = _run("wide_sets", mode, 16, LIMIT, tmp_path)
    whole = _run("wide_sets", mode, 16, None, tmp_path)
    n = split["n"]
    assert split["chunk100"] == LIMIT // (4 * 100)       # the decision matrix sets the batch
    for k in WIDE:
        per_launch = LIMIT // (4 * k)
        for call in (f"probe{k}", f"check{k}"):
            assert split["launches"][call] == [-(-n // per_launch), n], (call, split["launches"])
        assert split[f"chunk{k}"] <= LIMIT // (4 * k), (k, split[f"chunk{k}"])
        for key in (f"probe{k}", f"check{k}", f"check{k}_rows"):
            assert split[key] == whole[key], key
        conflicts = sum(whole[f"check{k}"][0])
        assert 0 < conflicts <= n // 2, (k, conflicts)
        assert len(whole[f"probe{k}"]) == conflicts


@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("shift", [16, 32])
def test_the_fixpoints_folds_move_rows_in_pieces_as_in_one_buffer(mode, shift, tmp_path):
    """The fixpoint folds on the queue's rows (QueuedCall::fold): row 0 propagates the units and
    is copied out as the new baseline, and the rebase kernel moves every row to it from row 0 of
    the trail, three row buffers a launch, as the probe kernel probes and marks on them. Under
    the limit, with the rows in more than three pieces, the failed literals, the schedule's
    counts, the root and every row's packed words and assignment are the ones given in one
    buffer, on a chain of folds and on a fold that takes the rebase's streaming branch, and
    every row ends at the new baseline: its packed words row 0's, its assignment the root.
    Which probes a mark answers is a race, so of the marks only that both runs mark is
    checked. On an int32 split and on the int64 word, whose probe and rebase kernels are
    built apart."""
    split = _run("fixpoint", mode, shift, _limit(shift), tmp_path)
    whole = _run("fixpoint", mode, shift, None, tmp_path)
    for which in ("chain", "deep"):
        s, w = split[which], whole[which]
        assert s["queued"] > 0 and s["folds"] >= 1, (which, s["queued"], s["folds"])
        assert s["rows"] == FIX_ROWS > 3 * s["rows_per_buffer"], (which, s["rows_per_buffer"])
        assert s["marked"] > 0 and w["marked"] > 0, (which, s["marked"], w["marked"])
        for key in w:
            if key not in ("queued", "marked"):   # the path's and the race's; not the answers
                assert s[key] == w[key], (which, key)
        assert all(row == s["packed"][0] for row in s["packed"]), which
        assert all(row == s["root"] for row in s["assignment"]), which


@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("shift", [16, 8, 32])
def test_vivify_keeps_in_pieces_what_it_keeps_in_one_buffer(mode, shift, tmp_path):
    """gpap_vivify on the queue's rows in pieces keeps the literals it keeps in one buffer, under
    the walk, the windowed walk and the prefix rule. The rows span more than three pieces of
    packed words and two of trail, and a piece holds an odd number of rows of each, so some of
    the windowed walk's programs have their work row and their base row in two pieces: each
    row of the pair must be found through its own piece (bcp.cl, gpap_row)."""
    split = _run("vivify", mode, shift, _limit(shift), tmp_path)
    whole = _run("vivify", mode, shift, None, tmp_path)
    packed, trail = split["packed_rows"], split["trail_rows"]
    assert packed % 2 == 1 and trail % 2 == 1, (packed, trail)
    for rule in ("walk", "window", "prefix"):
        rows = split[rule + "_rows"]
        assert rows > 3 * packed and rows > 2 * trail, (rule, rows, packed, trail)
        assert split[rule + "_kernel"] == whole[rule + "_kernel"] == mode, rule
        assert split[rule] == whole[rule], rule
        assert 0 < whole[rule].count(0) < len(whole[rule]), rule
        assert split[rule + "_unmarked"] > 0 and split[rule + "_enough"], rule
    assert whole["walk"] == whole["window"]


# Queued launches that stop themselves, each after one set (a watchdog's slice of 0), the next
# resuming it: these run the builds that stop, which only a launch with a deadline or a slice
# reaches. They need a device clock (NVIDIA's; PoCL's CPU device has none gpap uses).
STOP = {"GPAP_QUEUE_CLOCK": "1", "GPAP_QUEUE_WATCHDOG": "1", "GPAP_QUEUE_SLICE": "0"}
NO_ATOMICS = {"GPAP_OPENCL_INT64_ATOMICS": "0"}


def _has_clock(tmp_path) -> bool:
    code = ("from gpap.engine import _core\n"
            "print(_core.Engine(_core.Formula.from_clauses(2, [[1, 2]])).clock_hz)\n")
    p = _child(["-c", code], None, tmp_path, "clock")
    assert p.returncode == 0, p.stderr[-2000:]
    return float(p.stdout.strip().splitlines()[-1]) > 0


def _assert_same_answers(workload: str, split: dict, whole: dict) -> None:
    """What each workload's test compares, without the path, which differs with the batch: in
    one buffer the check's batch holds every set and runs in chunks, under the limit on the
    queue."""
    if workload == "queue":
        assert split["check"] == whole["check"]
    elif workload == "fixpoint":
        for which in ("chain", "deep"):
            for key in whole[which]:
                if key not in ("queued", "marked"):
                    assert split[which][key] == whole[which][key], (which, key)
    elif workload == "vivify":
        for rule in ("walk", "window", "prefix"):
            assert split[rule] == whole[rule], rule
            assert split[rule + "_kernel"] == whole[rule + "_kernel"], rule
            assert split[rule + "_enough"] and whole[rule + "_enough"], rule
    else:
        for key in whole:
            if key not in ("auto_batch", "check_queued_launches", "probe2_launches"):
                assert split[key] == whole[key], key


@pytest.mark.parametrize("mode", ["scalar", "wave"])
@pytest.mark.parametrize("shift", [16, 32])
def test_the_builds_that_stop_answer_in_pieces_as_in_one_buffer(mode, shift, tmp_path):
    """Queued launches that stop themselves, one set a launch, run the builds that stop: the
    check's queue kernel, the fixpoint's probe kernel and the three vivify kernels. On rows in
    pieces they answer as in one buffer, and both as the plain builds do, on an int32 split and
    on the int64 word, each built apart. Skipped on a device without a clock, which has no such
    builds."""
    if not _has_clock(tmp_path):
        pytest.skip("the device has no clock: no build that stops")
    for workload in ("queue", "fixpoint", "vivify"):
        split = _run(workload, mode, shift, _limit(shift), tmp_path, STOP)
        whole = _run(workload, mode, shift, None, tmp_path, STOP)
        plain = _run(workload, mode, shift, None, tmp_path)
        _assert_same_answers(workload, split, whole)
        _assert_same_answers(workload, whole, plain)
        if workload == "queue":
            assert split["queue_mode"] == mode, split["queue_mode"]
            assert split["launches"][0] == split["launches"][1] > 1, "one set a launch"


@pytest.mark.parametrize("stop", [False, True])
def test_the_int64_word_without_atomics_answers_in_pieces(stop, tmp_path):
    """$GPAP_OPENCL_INT64_ATOMICS=0: the int64 program a device without 64-bit atomics runs,
    built for row buffers in pieces, gives on rows in pieces the answers it gives in one buffer,
    and both those of the program with the atomics, with the scalar kernels: every call of the
    main workload, the fixpoint's folds and vivify's three rules, and with `stop` their builds
    that stop (on a device with a clock)."""
    if stop and not _has_clock(tmp_path):
        pytest.skip("the device has no clock: no build that stops")
    extra = dict(NO_ATOMICS, **(STOP if stop else {}))
    for workload in ("main", "fixpoint", "vivify"):
        split = _run(workload, "scalar", 32, _limit(32), tmp_path, extra)
        whole = _run(workload, "scalar", 32, None, tmp_path, extra)
        atomics = _run(workload, "scalar", 32, None, tmp_path)
        _assert_same_answers(workload, split, whole)
        _assert_same_answers(workload, whole, atomics)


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


@pytest.mark.parametrize("chunk", [0, 100])
def test_a_set_wider_than_one_buffer_is_refused_before_any_launch(chunk, tmp_path):
    """A queued launch's job matrix is one buffer, so a check whose widest set alone passes the
    limit can never run that set. It is refused before any set runs, whether the batch is the
    engine's or pinned (which skips the chunk sizing), not after the narrower sets before it ran,
    and the engine answers the next call."""
    code = (
        "import random\n"
        "import numpy as np\n"
        "from gpap.engine import _core\n"
        "from tests.support import random_assumptions, random_cnf\n"
        "rng = random.Random(72)\n"
        "e = _core.Engine(_core.Formula.from_clauses(240, random_cnf(rng, 240, 900, kmin=2,"
        " kmax=5)))\n"
        "sets = random_assumptions(rng, 240, 3000, wmax=4)\n"
        "sets[1500] = [1] * 5000\n"
        "lits = np.array([x for s in sets for x in s], np.int32)\n"
        "off = np.cumsum([0] + [len(s) for s in sets]).astype(np.int64)\n"
        "try:\n"
        f"    e.check_sets(lits, off, chunk={chunk})\n"
        "except _core.GpapMemoryError as ex:\n"
        "    print('refused:', ex)\n"
        "print('launches:', list(e.queue_stats()))\n"
        "c, p, _, _ = e.check_sets(lits[:off[1500]], off[:1501])\n"
        "print('after:', int(c.sum()), len(c))\n"
    )
    p = _child(["-c", code], LIMIT, tmp_path, f"wide-set-{chunk}")
    assert p.returncode == 0, p.stderr[-2000:]
    assert "refused:" in p.stdout and "allows in one buffer" in p.stdout, p.stdout
    assert "launches: [0, 0]" in p.stdout, p.stdout
    assert "after:" in p.stdout and p.stdout.split("after:")[1].split()[1] == "1500", p.stdout


def test_each_child_writes_an_oclgrind_report_of_its_own(monkeypatch, tmp_path):
    """Under Oclgrind each child's report is a file named for that child, so a finding names the
    child that made it and no child's report is another's (_child)."""
    monkeypatch.setenv("OCLGRIND_LOG", str(tmp_path / "parent.log"))
    p = _child(["-c", "import os; print(os.environ['OCLGRIND_LOG'])"], None, tmp_path, "who")
    assert p.stdout.strip() == str(tmp_path / "oclgrind-who.log"), p.stdout


def test_a_malformed_limit_is_an_error(tmp_path):
    """GPAP_OPENCL_MAX_BUFFER is bytes: anything else fails the device listing, never runs
    unlimited."""
    code = "from gpap.engine import _core\n_core.Engine(_core.Formula.from_clauses(2, [[1, 2]]))\n"
    p = _child(["-c", code], "16k", tmp_path, "malformed")
    assert p.returncode != 0 and "GPAP_OPENCL_MAX_BUFFER" in p.stderr, p.stderr[-2000:]


if __name__ == "__main__":
    work = {"main": _main_workload, "wide": _wide_workload, "queue": _queue_workload,
            "wide_sets": _wide_sets_workload, "fixpoint": _fixpoint_workload,
            "vivify": _vivify_workload}[sys.argv[1]]
    print(json.dumps(work(sys.argv[2], int(sys.argv[3]))))
