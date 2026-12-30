"""The gate's runner: `python -m gpap.gate.worker MANIFEST.json OUT_DIR`.

It makes, on the gpap it is imported from, every call its cases ask for, and writes the answers.
Each side of a comparison runs its OWN copy of this file, so a change that moves an interface
changes the call here with it, and what the two sides must share is only this:

  MANIFEST.json              {"protocol": 1, "cases": [cases.Case, ...]}
  OUT_DIR/meta.json          the protocol, the version, the build id, the backend, the device, the
                             calls this version has, and which package and library this is: the
                             driver checks it meant them
  OUT_DIR/progress           "<case> <call>", one line written BEFORE each call: after a crash it
                             names the call that was running
  OUT_DIR/results.jsonl      one line a call: status (ok, refused, error, unknown), message, code
                             (libgpap's status), seconds, features (what ran), notes (never
                             compared; `root_conflict` makes a refused vivification one by rule,
                             `scalar_only` says that the device has no such kernel: compare.outcome)
  OUT_DIR/answers/C.K.npz    the arrays of call K on case C

An answer holds only what the engine's contract fixes (gpap.h; docs/ENGINE.md): never the order
literals were propagated in, never what a conflicting row looked like when it stopped, never a
count of launches. A set that conflicts therefore contributes its flag alone.

An older version's runner is what it was, and stays the other side of every comparison with it:

- A call whose answer changes its form takes a new name, and the old name goes. The report names
  both, and every other call is still compared. Under the old name it would differ everywhere.
- PROTOCOL is for the files above and the exit status alone. Raise it and no older version can be
  compared any more.

Exit status: 0 with every call answered in some way, 3 where the driver speaks another protocol,
4 where the backend has no device, 5 after a GPU fault, which leaves the device unusable for the
rest of the process: the driver starts another for the calls that are left. 6 where a file of the
run could not be written: a full disk says nothing about this version, and ends the run.
"""
from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from gpap.gate.cases import Case, flatten, split

PROTOCOL = 1
REFUSALS = (3, 5, 6)            # GPAP_ERR_ENVELOPE, _KERNEL, _MEMORY: gpap's own "no"
_ERR_KERNEL = 5
GPU_FAULT = 2                   # GPAP_ERR_CUDA, on either backend
_ERR_MEMORY = 6
SAMPLES = 20_000
CHUNKS = 8
MINED = (1, 2, 3)               # clause widths
MINE_BYTES = 4 << 30            # of host memory for what one width finds, see `mine`


class Context:
    """What one call works with: the case, its inputs, and where it reports what ran."""

    def __init__(self, case: Case):
        self.case = case
        self.inputs = np.load(case.inputs)
        self.features: "dict[str, int]" = {}
        self.notes: dict = {}

    def saw(self, **counts) -> None:
        for name, n in counts.items():
            self.features[name] = self.features.get(name, 0) + int(n)

    def engine(self):
        """A `BCPEngine` on the case's formula, with what identifies it noted."""
        from gpap.engine import BCPEngine, CnfFormula
        f = CnfFormula()
        f.parse_cnf_file(self.case.cnf)
        eng = BCPEngine(f)
        self._note(eng._core)
        return eng

    def probe(self):
        from gpap.engine import LiteralProbe
        p = LiteralProbe.from_file(self.case.cnf)
        self._note(p.engine)
        return p

    def _note(self, core) -> None:
        self.notes["root_conflict"] = bool(core.flush_conflict)
        self.notes["shift"] = int(core.shift)
        self.saw(int64_engines=core.shift == 32)

    def ran(self, core) -> None:
        """Read the counters of an engine that has done its work."""
        launches, sets = core.queue_stats()
        self.saw(queued_launches=launches)
        c = core.counters()
        self.notes.update(rows=int(core.K), queued_sets=sets, ops=int(c.ops), props=int(c.props),
                          launches=int(c.launches))


def _implied(conflict, propagated) -> np.ndarray:
    """One number a set: how many literals it implied, or -1 where it conflicts."""
    return np.where(np.asarray(conflict, dtype=bool), -1,
                    np.asarray(propagated, dtype=np.int64)).astype(np.int32)


def _hash_rows(rows, conflict) -> np.ndarray:
    """An 8-byte hash of each row, 0 for a set that conflicts: its row is not specified."""
    out = np.zeros(len(rows), dtype=np.uint64)
    for i in np.flatnonzero(~np.asarray(conflict, dtype=bool)).tolist():
        out[i] = int.from_bytes(hashlib.blake2b(rows[i].tobytes(), digest_size=8).digest(),
                                "little")
    return out


def _sorted_rows(tuples) -> np.ndarray:
    """Tuples of literals as a set: each in ascending order, and the tuples in order."""
    t = np.sort(np.asarray(tuples, dtype=np.int32), axis=1)
    return t[np.lexsort(t.T[::-1])] if len(t) else t


# ------------------------------------------------------------------ the calls

def check(c: Context) -> dict:
    """Assumption sets, flags only: the queue."""
    eng = c.engine()
    conflict, implied, _, _ = eng.check_sets(c.inputs["check_lits"], c.inputs["check_off"])
    c.ran(eng._core)
    return {"implied": _implied(conflict, implied)}


def rows(c: Context) -> dict:
    """Assumption sets with their whole rows read back: in chunks, one set a row."""
    eng = c.engine()
    off = c.inputs["check_off"][:int(c.inputs["rows_n"]) + 1]
    conflict, implied, assignment, counts = eng.check_sets(
        c.inputs["check_lits"][:off[-1]], off, assignments=True, sat_count=True)
    c.ran(eng._core)
    return {"implied": _implied(conflict, implied), "assignment": _hash_rows(assignment, conflict),
            "counts": _hash_rows(counts, conflict)}


def apply(c: Context) -> dict:
    """One plain launch over a decision matrix, read through the engine's accessors, on an engine
    whose queue has run before and runs again after it. The queue takes rows for clean where the
    engine says so, and only rows it already holds: run once, it would take new ones and could not
    show that the launch had left the old ones dirty."""
    eng = c.engine()
    sets = c.inputs["check_lits"], c.inputs["check_off"]
    eng.check_sets(*sets)
    dec = c.inputs["apply_dec"]
    eng.reset(len(dec))
    eng.apply_and_propagate(dec)
    conflict = eng.conflict
    every = np.arange(len(dec))
    out = {"implied": _implied(conflict, eng.num_propagated),
           "assignment": _hash_rows(eng.assignment_rows(every), conflict),
           "counts": _hash_rows(eng.sat_rows(every), conflict)}
    conflict, implied, _, _ = eng.check_sets(*sets)
    out["after"] = _implied(conflict, implied)
    c.ran(eng._core)
    return out


def _probed(c: Context, p, r) -> dict:
    """The tuples that conflict, and whether that is all of them: `exhausted` is what lets a caller
    conclude that no other one does."""
    c.ran(p.engine)
    c.saw(conflicting_tuples=len(r))
    return {"conflicting": _sorted_rows(r.conflicting), "probed": np.int64(r.probed),
            "exhausted": np.bool_(r.exhausted)}


def _bound(c: Context):
    """How many probes a search over every literal may make. This budget stops it at the same one on
    every device (gpap.h; docs/ENGINE.md §3), where a time limit would not. The inputs of a driver
    from before the bound have none."""
    from gpap.engine.probe import ProbeBudget
    return ProbeBudget(max_tuples=int(c.inputs["max_probes"]) or None
                       if "max_probes" in c.inputs else None)


def probe1(c: Context) -> dict:
    """Every free literal by itself, or the first `max_probes` of them."""
    p = c.probe()
    r = p.probe(size=1, budget=_bound(c))
    c.saw(cut_searches=r.stopped == "max_tuples")
    return _probed(c, p, r)


def probe2(c: Context) -> dict:
    """Every pair over a pool of literals, enumerated by the core."""
    p = c.probe()
    return _probed(c, p, p.probe(pool=c.inputs["pool"], size=2))


def probe3(c: Context) -> dict:
    """Triples the caller names."""
    p = c.probe()
    return _probed(c, p, p.probe_tuples(c.inputs["triples"]))


def fixpoint(c: Context) -> dict:
    """Failed literals to the fixpoint. `root` depends on the formula alone; which literals were
    the ones to fail, and how many were asked, also depends on the schedule, which the engine keeps
    fixed (gpap.h: of its counts only `marked` and `launches` vary). So does the root of a search
    that `max_probes` cut."""
    p = c.probe()
    r = p.fixpoint(budget=_bound(c))
    c.ran(p.engine)
    c.saw(folds=r.folds, failed_literals=len(r), cut_searches=r.stopped == "max_tuples")
    c.notes.update(fixpoint_launches=r.launches)
    # A root that conflicts is a conflicting row like any other: where it stopped is not specified.
    root = [] if p.unsat else p.assigned_literals()
    return {"failed": np.sort(r.failed), "root": np.sort(np.asarray(root, dtype=np.int32)),
            "unsat": np.bool_(p.unsat), "exhausted": np.bool_(r.exhausted),
            "probed": np.int64(r.probed), "passes": np.int64(r.passes), "folds": np.int64(r.folds)}


def _vivified(c: Context, **how) -> dict:
    eng = c.engine()
    keep, stats = eng.vivify(c.inputs["viv_lits"], c.inputs["viv_off"], **how)
    c.ran(eng._core)
    c.saw(shortened=stats.shortened)
    return {"keep": np.asarray(keep, dtype=bool)}


def vivify(c: Context) -> dict:
    """The walk: each literal of a clause tested by itself."""
    return _vivified(c)


def vivify_prefix(c: Context) -> dict:
    """The prefix rule: one pass a clause."""
    return _vivified(c, prefix=True)


def marks(c: Context) -> dict:
    """What a caller reads from the marks to drop the clauses no call uses. Which clauses get a mark
    can change from run to run, so the marks stay out of the answer, which says whether what
    gpap.h promises of them held here:

    - `enough`: without the clauses a call left unmarked it finds the same again. The first removal
      is the largest a caller makes, often most of the formula. The second is by number, after a
      later call by the prefix rule on half of the clauses: what is left is what that one used.
    - `placed`: a mark is the number of the last call that used the clause and stays with it when
      others go, and only clauses of three literals or more have one.
    - `handed`: an added clause has no mark, one put in place of another has that one's, and
      neither moves a mark of the others."""
    from gpap.engine._core import MARK_NONE
    eng = c.engine()
    lits, off = c.inputs["viv_lits"], c.inputs["viv_off"]
    half = off[:len(off) // 2 + 1]
    some = lits[:half[-1]]

    def drop(which) -> bool:
        """Remove the clauses marked `which`; did the other marks stay where they were?"""
        mark = eng.clause_marks()
        eng.update_clauses(remove=eng.clause_ids()[mark == which])
        return np.array_equal(eng.clause_marks(), mark[mark != which])

    keep, _ = eng.vivify(lits, off, mark=2)
    mark = eng.clause_marks()
    c.saw(unmarked=(mark == 0).sum())
    placed = (np.isin(mark, (0, 2, MARK_NONE)).all()
              and (mark != MARK_NONE).sum() == eng.num_long and drop(0))
    enough = np.array_equal(keep, eng.vivify(lits, off)[0])
    later, _ = eng.vivify(some, half, prefix=True, mark=1)
    placed = placed and np.isin(eng.clause_marks(), (1, 2, MARK_NONE)).all() and drop(2)
    enough = enough and np.array_equal(later, eng.vivify(some, half, prefix=True)[0])
    handed = _handed(c, eng, split(lits, half), MARK_NONE)
    c.ran(eng._core)
    return {"keep": np.asarray(keep, dtype=bool), "enough": np.bool_(enough),
            "placed": np.bool_(placed), "handed": np.bool_(handed)}


def _handed(c: Context, eng, clauses, none: int) -> bool:
    """Do `clauses`, added to the engine, start without a mark, does each one that vivification
    shortens in place give the mark it got since to the clause that stands for it, and do all the
    others keep theirs? The new clauses take the next ids in the call's order (gpap.h), and ids
    ascend in every readout."""
    if not clauses:
        return True
    old, n = eng.clause_marks(), eng.num_clauses
    ids = np.arange(eng.next_clause_id, eng.next_clause_id + len(clauses))
    size = np.array([len(cl) for cl in clauses])
    eng.update_clauses(add=clauses)
    if not np.array_equal(eng.clause_marks(), np.concatenate([old, np.where(size > 2, 0, none)])):
        return False
    lits, off = flatten(clauses)
    eng.vivify(lits, off, mark=3)
    was = eng.clause_marks()
    keep, _ = eng.vivify(lits, off, replace=ids)
    left = np.add.reduceat(keep.astype(np.int64), off[:-1])
    short = left < size
    new = np.where(left > 2, was[n:], none)[short]
    c.saw(marks_handed=(new == 3).sum())
    return np.array_equal(eng.clause_marks(), np.concatenate([was[:n], was[n:][~short], new]))


def mine(c: Context) -> dict:
    """Entailed clauses of the three widths a caller gets by default, bounded by work and never by
    time. The third is mined on an engine that has been given what the second found. To drop what
    is derivable, mining reads a whole assignment back for each literal of each clause it found, at
    two bytes a variable, so on a formula of many variables fewer candidates are tried."""
    from gpap.engine import read_dimacs
    from gpap.mining import mine_entailed
    nv, clauses, _ = read_dimacs(c.case.cnf)
    m = mine_entailed(nv, clauses, None, widths=MINED, seconds=None, drop="derivable",
                      max_tuples={1: 0, 2: min(200_000, MINE_BYTES // (4 * nv)),
                                  3: min(100_000, MINE_BYTES // (6 * nv))})
    out = np.zeros((len(m.clauses), len(MINED)), dtype=np.int32)
    for i, cl in enumerate(m.clauses):
        out[i, :len(cl)] = cl
    out = out[np.lexsort(out.T[::-1])]              # a sweep promises no order (gpap.h)
    if -1 in m.skipped:
        # Mining keeps what it had when the device fails, which for its callers is a result. Here
        # it would be a short answer, and one that two failing sides agree on.
        from gpap.engine._core import GpapError
        raise GpapError(_ERR_MEMORY if "allocation failed" in m.skipped[-1] else GPU_FAULT,
                        "mining was cut short", m.skipped[-1])
    c.saw(mined=len(m.clauses))
    return {"clauses": out, "exhausted": np.array([m.exhausted.get(w, False) for w in MINED])}


def _clauses(p) -> tuple:
    """The clauses a `LiteralProbe` was created with, as its engine numbers them: literals back to
    back, and lengths. Read from the library and not from the file, or a file that two parsers
    understand differently is a fault of the engine. An empty clause is not among them."""
    from ctypes import c_int32
    from gpap.engine import _core
    f = p._formula
    lens, _ = f.clause_arrays()
    lits = np.empty(int(lens.sum(dtype=np.int64)), dtype=np.int32)
    _core.check(_core.load().gpap_formula_clauses(f.handle, _core._p(lits, c_int32), None),
                "clauses")
    return lits, lens


def _built(nv: int, lits, lens):
    """A `LiteralProbe` on clauses given back to back with their lengths. Its own constructor takes
    Python lists, which millions of clauses do not fit."""
    from ctypes import byref, c_int32, c_void_p
    from gpap.engine import LiteralProbe, _core
    lits, lens, h = _core.i32(lits), _core.i32(lens), c_void_p()
    _core.check(_core.load().gpap_formula_from_clauses(
        nv, _core._p(lits, c_int32), _core._p(lens, c_int32), len(lens), byref(h)), "build formula")
    p = LiteralProbe.__new__(LiteralProbe)
    p._init(_core.Formula(h), None, None)
    return p


def update(c: Context) -> dict:
    """One engine over three steps, as a solver drives it: clauses added, proven units folded in,
    the new clauses shortened in place, half of the step before's removed, and with them some of
    those the engine was created with. After each step a fresh engine is built on the clauses that
    should now be there, with the literals that should be fixed, and `fresh` says whether the two
    answer alike and fix the same: this call can fail with no other side to compare with. An engine
    once refuted stays refuted whatever is removed (gpap.h), so from then on what it should answer
    is a conflict for every set. Every clause added is implied by the whole formula, so what is
    proven here is sound whatever was removed."""
    p = c.probe()
    lits, lens = _clauses(p)
    stays = np.ones(len(lens), dtype=bool)          # by id: the clauses it was created with
    held: "dict[int, list[int]]" = {}               # id -> a clause added since, as it stands
    added = split(c.inputs["add_lits"], c.inputs["add_off"])
    step, drop = c.inputs["add_step"].tolist(), c.inputs["drop_step"].tolist()
    set_off = c.inputs["check_off"][:2001]
    sets = c.inputs["check_lits"][:set_off[-1]], set_off
    out = {"implied": [], "shortened": [], "fixed": [], "fresh": []}
    before: "list[int]" = []                        # what the last step left of its clauses
    # Fixed a step before, and taken since. The clause that fixed one may be the next to go.
    units = np.zeros(0, dtype=np.int32) if p.unsat else p.assigned_literals()
    for k in range(len(step) - 1):
        batch, refuted = added[step[k]:step[k + 1]], p.unsat
        gone = c.inputs["drop"][drop[k]:drop[k + 1]]
        ids = list(range(p.next_clause_id, p.next_clause_id + len(batch)))
        p.update_clauses(remove=[*before[::2], *gone.tolist()], add=batch)
        # Looked at here: what the engine forgot in the update, the probes below may prove again.
        kept = p.unsat or np.isin(units, p.assigned_literals()).all()
        c.saw(removed=len(before[::2]), created_removed=len(gone))
        stays[gone] = False
        for i in before[::2]:
            del held[i]
        held.update(zip(ids, batch))
        if not p.unsat:
            proven = -p.probe_tuples(c.inputs["live_probes"]).conflicting.reshape(-1)
            p.assume(proven)
            units = np.concatenate([units, proven])
        if not p.unsat:
            new = p.next_clause_id
            keep, stats = p.engine.vivify(*flatten(batch), replace=ids)
            c.saw(shortened=stats.shortened)
            at = 0
            for j, cl in enumerate(batch):
                left = [l for l, stay in zip(cl, keep[at:at + len(cl)]) if stay]
                at += len(cl)
                if len(left) < len(cl):             # the shorter clause takes the next id
                    del held[ids[j]]
                    held[new], ids[j] = left, new
                    new += 1
            p._refresh()                            # a unit put back moves the root
        before = ids
        implied = again = _implied(*p.engine.check_sets(*sets)[:2])
        if refuted:                                 # before this step
            fresh, twin_unsat = np.full(len(implied), -1, dtype=np.int32), True
        else:
            p.trim()                                # room for a second engine on a large formula
            more, more_off = flatten(held.values())
            twin = _built(p.num_vars, np.concatenate([lits[np.repeat(stays, lens)], more]),
                          np.concatenate([lens[stays], np.diff(more_off)]))
            # What the live engine has fixed it keeps, whatever clause fixed it and whether that
            # is still there (gpap.h). So the twin is given what the live one had fixed a step
            # before and the units it took since, never what it has now: an engine that forgot
            # some of it would then be held to one that never knew.
            twin.assume(units)
            fresh, twin_unsat = _implied(*twin.engine.check_sets(*sets)[:2]), twin.unsat
            settled = np.zeros(0, dtype=np.int32) if twin_unsat else twin.assigned_literals()
            del twin                                # its memory is the live engine's again
            again = _implied(*p.engine.check_sets(*sets)[:2])       # with its rows taken anew
        same = (kept and p.unsat == twin_unsat and np.array_equal(implied, fresh)
                and np.array_equal(implied, again))
        if not p.unsat:
            units = p.assigned_literals()
            same = same and np.array_equal(np.sort(units), np.sort(settled))
        out["implied"].append(implied)
        out["shortened"].append(sum(len(held[i]) < len(cl) for i, cl in zip(ids, batch)))
        out["fixed"].append(-1 if p.unsat else len(units))
        out["fresh"].append(bool(same))
    c.ran(p.engine)
    return {k: np.array(v) for k, v in out.items()}


def _sampled(c: Context, **how) -> dict:
    """The sampler, one configuration at a time: a pinned batch, one seed, a bound on chunks and
    none on time, so the rows are a function of the build."""
    from gpap.sampling.pipeline import portfolio
    from gpap.sampling.sampler import GPUSampler
    smp = GPUSampler.from_cnf_file(c.case.cnf, seed=5, **how)
    smp.pin_batch(int(c.inputs["batch"]))
    out = {}
    for name in ("b8", "b1", "s1"):
        smp.reseed(5)
        got, cols = smp.sample_bits(SAMPLES, config=tuple(portfolio(name)[0]), max_chunks=CHUNKS)
        out[f"rows_{name}"] = np.packbits(np.asarray(got, dtype=np.uint8), axis=1)
        out[f"count_{name}"] = np.int64(len(got))
        c.saw(models=len(got))
    out["cols"] = np.asarray(cols, dtype=np.int32)
    return out


def sample(c: Context) -> dict:
    """The sampler on the formula as it is."""
    return _sampled(c)


def sample_simplified(c: Context) -> dict:
    """The sampler as `gpap sample` runs it: on a smaller formula, without the variables that are
    settled or equal to another, whose rows are then written out for all of them."""
    return _sampled(c, simplify=True, els=True)


def encode(c: Context) -> dict:
    """The circuit encoders, on the host: the CNF a circuit becomes, clause by clause."""
    path, cycles = c.case.circuit
    if str(path).endswith(".bench"):
        from gpap.circuits.bench import build_cnf, parse_bench
        b, support, _, _ = build_cnf(parse_bench(path), cycles, 5)
    else:
        from gpap.circuits.aig2cnf import build_cnf_aig
        from gpap.circuits.aiger import read_aiger
        b, support, _, _ = build_cnf_aig(read_aiger(path), cycles, 5)
    lits, off = flatten(b.clauses)
    c.saw(encoded=1)
    return {"variables": np.int64(b.nv), "lits": lits, "off": off,
            "support": np.asarray(support, dtype=np.int64)}


RUNNERS = {f.__name__: f for f in (check, rows, apply, probe1, probe2, probe3, fixpoint, vivify,
                                   vivify_prefix, marks, mine, update, sample,
                                   sample_simplified, encode)}


# ------------------------------------------------------------------ the process

def answer_path(out: Path, case: str, call: str) -> Path:
    return out / "answers" / f"{case.replace(':', '_')}.{call}.npz"


def _meta() -> "dict | None":
    import gpap
    from gpap.engine import _core, device_count, device_info
    if not device_count():
        return None
    library = next(p for p in _core._candidates() if p.exists())        # the one load() took
    return {"protocol": PROTOCOL, "version": gpap.__version__, "build_id": _core.build_id(),
            "backend": _core.backend(), "device": device_info(None)["name"], "calls": list(RUNNERS),
            "package": str(Path(gpap.__file__).resolve().parent), "library": str(library)}


def _hold_device():
    """A tiny engine to keep for the life of the process. The library closes the device with its last
    engine and opens it again for the next, which takes longer than most calls here; None where even
    this fails, and the calls then say why themselves."""
    from gpap.engine import BCPEngine, CnfFormula
    try:
        f = CnfFormula()
        f.init_formula(2, [[1, 2]])
        return BCPEngine(f)
    except Exception:                                     # noqa: BLE001
        return None


def _scalar_only(e) -> bool:
    """Is this the refusal of an OpenCL device that has the scalar kernel alone (docs/OPENCL.md)?
    Its message then says to pin that one. On CUDA every kernel is there, so a missing one is a
    fault."""
    from gpap.engine import _core
    return (e.status == _ERR_KERNEL and "(GPAP_KERNEL=scalar)" in str(e)
            and _core.backend() == "opencl")


@contextlib.contextmanager
def _writing():
    """Around every write of the runner's own. The process ends there and then: an ordinary end
    would write once more, and fail with another status."""
    try:
        yield
    except OSError as e:
        with contextlib.suppress(OSError):
            print(f"{type(e).__name__}: {e}", file=sys.stderr, flush=True)
        os._exit(6)


def _one(case: Case, call: str, out: Path) -> dict:
    from gpap.engine._core import GpapError
    line = {"case": case.id, "call": call, "status": "ok", "message": "", "code": 0,
            "seconds": 0.0, "features": {}, "notes": {}}
    runner = RUNNERS.get(call)
    if runner is None:
        return dict(line, status="unknown", message=f"this version has no call {call!r}")
    t0 = time.perf_counter()
    c, arrays, scalar_only = None, None, False
    try:
        c = Context(case)
        arrays = runner(c)
    except GpapError as e:
        line.update(status="refused" if e.status in REFUSALS else "error", code=e.status,
                    message=str(e))
        scalar_only = _scalar_only(e)
    except Exception as e:                                # noqa: BLE001 — reported, never raised
        line.update(status="error", message=f"{type(e).__name__}: {e}")
    if c is not None:
        line.update(features=c.features, notes=c.notes)
    if scalar_only:
        line["notes"]["scalar_only"] = True
    if arrays is not None:
        with _writing():
            np.savez(answer_path(out, case.id, call), **arrays)
    line["seconds"] = round(time.perf_counter() - t0, 4)
    return line


def main(argv=None) -> int:
    manifest, out = (sys.argv[1:] if argv is None else argv)
    out = Path(out)
    with _writing():
        (out / "answers").mkdir(parents=True, exist_ok=True)
    job = json.loads(Path(manifest).read_text())
    if job["protocol"] != PROTOCOL:
        print(f"the driver speaks gate protocol {job['protocol']}, this version {PROTOCOL}",
              file=sys.stderr)
        return 3
    meta = _meta()
    if meta is None:
        print("gpap sees no device on this backend", file=sys.stderr)
        return 4
    with _writing():
        (out / "meta.json").write_text(json.dumps(meta))
    held = _hold_device()                               # noqa: F841
    with (out / "progress").open("a") as progress, (out / "results.jsonl").open("a") as results:
        for case in map(Case.from_dict, job["cases"]):
            for call in case.calls:
                with _writing():
                    print(case.id, call, file=progress, flush=True)
                line = _one(case, call, out)
                with _writing():
                    print(json.dumps(line), file=results, flush=True)
                if line["code"] == GPU_FAULT:
                    return 5
                gc.collect()                    # the engine's memory goes before the next call's
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
