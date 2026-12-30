"""The gate's driver: two sides, one set of inputs, a verdict.

    choose the cases -> prepare both sides -> write the inputs -> run each side's own worker
    -> compare -> run what differs again -> check the random cases against the reference
    -> run the new side under every setting, and the old side where it is needed -> report

A worker is a process of its own for each side and setting: the library reads some of its
environment once a process, and a crash then costs the one call that was running. Three things
keep a run from saying more than it saw:

- What a call shows is decided in compare.py, by one rule for the versions and one for the settings.
- The verdicts are of the calls that were asked for. A side has a line for each (`run_side`), and a
  call that is not made leaves its case with a reason (`Case.without`).
- The report exists from the first answers on, and each later step writes into it (`gate`). What
  goes wrong in a step ends that step alone, and a run with such a step is no pass.
"""
from __future__ import annotations

import contextlib
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import traceback
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from gpap import paths
from gpap.gate import formulas
from gpap.gate.cases import CALLS, Case, write_case
from gpap.gate.compare import BAD, SETTING, Verdict, diff_arrays, judge, outcome, settle
from gpap.gate.generate import random_formula
from gpap.gate.oracle import OWN_WORD, own_word, read_oracle
from gpap.gate.trees import (BuildFailed, NothingToCompare, Side,  # noqa: F401
                             default_base, hold, locked, prepare, prune)

PROTOCOL = 1
#: Settings that may change the engine's speed and never its answers (docs/ENGINE.md §8). The new
#: side runs under each and is held to its own default run.
SETTINGS = {
    "simple-kernel": {"GPAP_KERNEL": "scalar"},
    "parallel-kernel": {"GPAP_KERNEL": "wave"},
    "64-bit": {"GPAP_SHIFT": "32"},
    "no-queue": {"GPAP_QUEUE": "0"},
    "no-restore": {"GPAP_CLEAN": "0"},
    "resume": {"GPAP_QUEUE_WATCHDOG": "1", "GPAP_QUEUE_SLICE": "0.0005"},
    "no-shortcuts": {"GPAP_MARKS": "0", "GPAP_PACK": "0", "GPAP_QUEUE_CLOCK": "0",
                     "GPAP_SPLICE": "0"},
    "small-memory": {"GPAP_MEM_LIMIT": "512M"},
    "opencl": {"GPAP_BACKEND": "opencl"},
    "opencl-pieces": {"GPAP_BACKEND": "opencl", "GPAP_OPENCL_MAX_BUFFER": "4194304"},
}
#: The calls that are not made under a setting or on a backend, and why (gpap.h, docs/OPENCL.md). No
#: other refusal is taken for granted.
_NEEDS_QUEUE = dict.fromkeys(("vivify", "vivify_prefix", "marks", "update"),
                             "refused there by gpap.h")
NOT_THERE = {"no-queue": _NEEDS_QUEUE, "no-restore": _NEEDS_QUEUE}
NOT_ON = {"opencl": dict.fromkeys(("sample", "sample_simplified"), "not on opencl")}
#: Formulas up to this size run under every setting; larger ones on the default alone.
SETTING_CLAUSES = 100_000
#: What a run should have seen the engine do, by the call that does it. A gate in which one of
#: these never happened says nothing about it, and says so.
FEATURES = {"int64_engines": "check", "queued_launches": "check", "conflicting_tuples": "probe2",
            "folds": "fixpoint", "failed_literals": "fixpoint", "shortened": "vivify",
            "unmarked": "marks", "marks_handed": "marks", "mined": "mine", "removed": "update", "created_removed": "update",
            "models": "sample", "encoded": "encode"}
MAX_CRASHES = 8                 # workers a side may lose before it is given up
KEPT_ENV = ("GPAP_HOME", "GPAP_CUDA_LIB", "GPAP_OPENCL_LIB")
KEPT_RUNS = 5                   # reports kept, newest first, where the gate names the folder
EXPLAINED = 12                  # differences looked into; the rest are only listed


class NoDevice(RuntimeError):
    """The backend has no device, so nothing can run."""


class SideFailed(RuntimeError):
    """The new side's worker did not get as far as its first call, or a worker loaded another gpap
    than its side's."""


def checkout() -> Path:
    """The checkout to test: the one this package runs from. Refused where the caller stands in
    another checkout of gpap: they mean that one, and an installed command cannot see it."""
    repo = paths.repo_root()
    if repo is None:
        raise NothingToCompare("gpap gate builds gpap from its sources, and this is an installed "
                               "package: run it in a checkout")
    here = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / ".git").exists()), None)
    if (here is not None and (here / "gpap" / "__init__.py").is_file()
            and here.resolve() != repo.resolve()):
        raise NothingToCompare(f"this command tests {repo}, where it was installed from, and you "
                               f"are in {here}: to test that one, run `python -m gpap.cli gate` "
                               f"in {here}")
    return repo


def typed() -> str:
    """The command as it was started, for the commands this one prints: where `checkout` refuses
    the installed `gpap`, only the module can be typed."""
    return "python -m gpap.cli gate" if Path(sys.argv[0]).name == "cli.py" else "gpap gate"


@dataclass
class Options:
    base: "str | None" = None
    head: "str | None" = None
    which: str = "quick"
    random_n: int = 100
    seed: int = 1
    only: "str | None" = None
    no_base: bool = False
    settings: bool = True
    oracle: bool = True
    backend: "str | None" = None        # None: $GPAP_BACKEND, else cuda
    timeout: float = 900.0              # seconds one call may take
    shard: "tuple[int, int] | None" = None
    out: "str | None" = None            # where the run is kept; None: a folder of the gate's own


# ------------------------------------------------------------------ which cases

@dataclass(frozen=True)
class Pick:
    id: str
    entry: "formulas.Entry | None" = None
    draw: "tuple[int, int] | None" = None       # (seed, i) of a random formula
    saved: "Path | None" = None


def saved_dir() -> "Path | None":
    """Where past failures are kept, in the repository: every run replays them."""
    root = paths.repo_root()
    return root / "tests" / "test_data" / "gate" if root is not None else None


def fetch_command(which: str, only: "str | None") -> str:
    """What to type for formulas that are not here: one case, or its whole set."""
    what = f"--only {only}` gets it" if only is not None else f"--set {which}` gets them"
    return f"`{typed()} --fetch {what}"


def unchecked(opts: Options) -> "list[formulas.Entry]":
    """The formulas a run without an old side leaves out, unless one is asked for by name: nothing
    is there to hold their answers to. The reference is for small formulas, and the settings run
    up to SETTING_CLAUSES."""
    if not opts.no_base:
        return []
    return [e for e in formulas.entries(opts.which)
            if not opts.settings or e.clauses > SETTING_CLAUSES]


def choose(opts: Options) -> "tuple[list[Pick], list[formulas.Entry]]":
    """The cases a run is made of, and the formulas among them that are not fetched yet."""
    kept, out = saved_dir(), set(unchecked(opts))
    picks = [Pick(f"saved:{p.name.split('.')[0]}", saved=p)
             for p in (sorted(kept.iterdir()) if kept is not None and kept.is_dir() else [])
             if p.name.endswith((".cnf.xz", *CIRCUITS))]
    picks += [Pick(f"random:{opts.seed}:{i}", draw=(opts.seed, i)) for i in range(opts.random_n)]
    picks += [Pick(e.id, entry=e) for e in formulas.entries(opts.which) if e not in out]
    if opts.only is not None:
        if opts.only.startswith("random:"):
            _, seed, i = opts.only.split(":")
            picks = [Pick(opts.only, draw=(int(seed), int(i)))]
        else:
            picks += [Pick(e.id, entry=e) for e in formulas.entries("wide")]
            picks = [p for p in picks if p.id == opts.only][:1]
        if not picks:
            raise ValueError(f"no case called {opts.only!r}")
    if opts.shard is not None:
        i, n = opts.shard
        picks = picks[i - 1::n]
    return picks, [p.entry for p in picks
                   if p.entry is not None and formulas.locate(p.entry) is None]


CIRCUITS = (".bench", ".aag", ".aig")


def _write_cnf(path: Path, nv: int, clauses, note: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write(f"c {note}\np cnf {nv} {len(clauses)}\n")
        f.writelines(" ".join(map(str, c)) + " 0\n" if c else "0\n" for c in clauses)
    return path


def _circuit_cnf(source: Path, cycles: int, path: Path) -> Path:
    """The CNF of a circuit, by the driver's own encoder: an input like any other, which both sides
    read. The call `encode` is what compares the two sides' encoders."""
    if source.suffix == ".bench":
        from gpap.circuits.bench import build_cnf, parse_bench
        b, support, _, _ = build_cnf(parse_bench(str(source)), cycles, 5)
    else:
        from gpap.circuits.aig2cnf import build_cnf_aig
        from gpap.circuits.aiger import read_aiger
        b, support, _, _ = build_cnf_aig(read_aiger(str(source)), cycles, 5)
    ind = "".join(f"\nc ind {' '.join(map(str, support[i:i + 10]))} 0"
                  for i in range(0, len(support), 10))
    return _write_cnf(path, b.nv, b.clauses, f"{source.name}, {cycles} cycles{ind}")


def write(pick: Pick, folder: Path) -> Case:
    """Put the case's formula and inputs in `folder`."""
    stem = pick.id.replace(":", "_")
    if pick.draw is not None:
        shape, nv, clauses = random_formula(*pick.draw)
        cnf = _write_cnf(folder / f"{stem}.cnf", nv, clauses, f"{pick.id} {shape}")
        return write_case(pick.id, cnf, folder, pick.draw[0],
                          answer="sat" if shape == "planted" else "unknown")
    if pick.saved is not None:
        import lzma
        cnf, circuit = folder / f"{stem}.cnf", None
        folder.mkdir(parents=True, exist_ok=True)
        name = pick.saved.name.split(".")[0]
        about = json.loads(pick.saved.with_name(f"{name}.json").read_text())
        if pick.saved.suffix in CIRCUITS:
            circuit = str(pick.saved), about["cycles"]
            _circuit_cnf(pick.saved, about["cycles"], cnf)
        else:
            cnf.write_bytes(lzma.open(pick.saved).read())
        return write_case(pick.id, cnf, folder, about["seed"], answer=about["answer"],
                          circuit=circuit)
    e, source = pick.entry, formulas.locate(pick.entry)
    if e.cycles:
        cnf = _circuit_cnf(source, e.cycles, folder / f"{stem}.cnf")
        return write_case(e.id, cnf, folder, 1, answer=e.answer, circuit=(str(source), e.cycles))
    return write_case(e.id, source, folder, 1, answer=e.answer)


# ------------------------------------------------------------------ one side

def _worker_env(side: Side, extra: dict) -> dict:
    """What a worker is told: nothing the caller's shell pinned about the engine, only where the
    caller's files are, which side this is, and the setting under test."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPAP_") or k in KEPT_ENV}
    return {**env, "PYTHONPATH": str(side.root), "GPAP_LIB": str(side.lib), **extra}


def _lines(path: Path) -> "list[str]":
    """The whole lines of a file another process is writing."""
    text = path.read_text() if path.exists() else ""
    return text[:text.rfind("\n") + 1].splitlines()


def _died(code: int) -> str:
    if code >= 0:
        return f"the worker ended with status {code}"
    try:
        return f"the worker was killed by {signal.Signals(-code).name}"
    except ValueError:
        return f"the worker was killed by signal {-code}"


@dataclass
class SideRun:
    """What one side did: a line for EVERY call it was given, whatever happened to the worker that
    made it; what its last worker said of itself, None where none got that far; what went wrong with
    the side and not with one call; and whether there was no device from the start. Lines may be
    missing only where the run was `stopped`, by Ctrl-C or by a file that could not be written:
    whoever reads it then takes what there is into the report, and raises that exception after."""
    lines: "dict[tuple[str, str], dict]"
    meta: "dict | None" = None
    failed: "list[str]" = field(default_factory=list)
    no_device: bool = False
    stopped: "BaseException | None" = None

    def reached(self, asked: "list[tuple[str, str]]") -> "list[tuple[str, str]]":
        """Of the calls `asked`, those the side came to: all of them, unless it was stopped."""
        return [at for at in asked if at in self.lines or not self.stopped]


def run_side(side: Side, cases: "list[Case]", out: Path, extra: dict, *,
             timeout: float) -> SideRun:
    """Make every call of `cases` on one side, under the environment `extra`."""
    run = SideRun({})
    try:
        _make_calls(run, side, cases, out, extra, timeout)
    except (KeyboardInterrupt, OSError) as e:
        run.stopped = e
        with contextlib.suppress(OSError):
            _read_answers(run, side, out)
    return run


def _read_answers(run: SideRun, side: Side, out: Path) -> None:
    """Take in what the side's workers have written so far."""
    for ln in _lines(out / "results.jsonl"):
        with contextlib.suppress(json.JSONDecodeError):         # cut short: its call has no answer
            ln = json.loads(ln)
            run.lines[ln["case"], ln["call"]] = ln
    if not (out / "meta.json").exists():
        return
    with contextlib.suppress(json.JSONDecodeError):
        run.meta = json.loads((out / "meta.json").read_text())
    for what, meant in (("package", side.root / "gpap"), ("library", side.lib)):
        if run.meta is not None and Path(run.meta[what]).resolve() != meant.resolve():
            raise SideFailed(f"{side.label} was to load {meant} and loaded {run.meta[what]}")


def _make_calls(run: SideRun, side: Side, cases: "list[Case]", out: Path, extra: dict,
                timeout: float) -> None:
    """One worker after another, until every call has its line in `run`."""
    out.mkdir(parents=True, exist_ok=True)
    got = run.lines
    left = [(c, call) for c in cases for call in c.calls]
    env, crashes, attempt = _worker_env(side, extra), 0, 0

    def lost(case, call, status, message):
        got[case.id, call] = {"case": case.id, "call": call, "status": status, "code": 0,
                              "message": message, "seconds": 0.0, "features": {}, "notes": {}}

    def give_up(why, status="not tried"):
        for case, call in left:
            lost(case, call, status, why)

    while left:
        if crashes > MAX_CRASHES:
            give_up(f"{crashes} workers were lost before it")
            break
        by_case: "dict[str, Case]" = {}
        for case, call in left:
            by_case.setdefault(case.id, case.only(()))
            by_case[case.id].calls.append(call)
        manifest = out / f"manifest{attempt}.json"
        attempt += 1
        manifest.write_text(json.dumps({"protocol": PROTOCOL,
                                        "cases": [c.as_dict() for c in by_case.values()]}))
        for cut in (p for p in (out / "progress", out / "results.jsonl") if p.exists()):
            if not cut.read_bytes().endswith(b"\n"):        # a worker died in the middle of a line
                with cut.open("a") as f:
                    f.write("\n")
        started, stderr = len(_lines(out / "progress")), out / "stderr.txt"
        with stderr.open("a") as err:
            said = err.tell()
            p = subprocess.Popen([sys.executable, "-m", "gpap.gate.worker", str(manifest),
                                  str(out)], cwd=side.root, env=env, stdout=err, stderr=err)
            seen, since, hung = started, time.monotonic(), False
            try:
                while p.poll() is None:
                    time.sleep(0.05)
                    now = len(_lines(out / "progress"))
                    if now != seen:
                        seen, since = now, time.monotonic()
                    elif time.monotonic() - since > timeout:
                        hung = True
                        break
            finally:                            # whatever ends the wait, no worker keeps the GPU
                p.kill()
                p.wait()
        _read_answers(run, side, out)
        left = [(c, call) for c, call in left if (c.id, call) not in got]
        begun = _lines(out / "progress")[started:]
        with stderr.open(errors="replace") as err:
            err.seek(said)
            tail = err.read()[-1500:].strip()
        if p.returncode == 6:
            why = "".join(tail.splitlines()[-1:]) or "it could not say why either: a full disk?"
            raise OSError(f"{side.label}: a worker could not write its answers: {why}")
        if p.returncode == 0 and not hung:
            for case, call in left:
                lost(case, call, "crash", "the worker ended without a word about it")
            break
        ended = f"no answer after {timeout:g} s" if hung else _died(p.returncode)
        if p.returncode == 4 or not begun:
            why = (tail or "no device" if p.returncode == 4 else
                   f"{ended}, before its first call:\n{tail}")
            if p.returncode == 4 and attempt == 1:
                run.no_device = True
                give_up(why, "no device")
            else:                               # a device that was there and is gone is a failure
                run.failed.append(f"no worker could start: {why}")
                give_up(f"no worker could start: {why}")
            break
        case_id, call = begun[-1].split(" ")
        case = next((c for c, k in left if (c.id, k) == (case_id, call)), None)
        crashes += 1
        why = [ended, *tail.splitlines()[-1:]]
        status = "timeout" if hung else "crash"
        if case is not None:
            lost(case, call, status, ": ".join(why))
            left.remove((case, call))
        elif p.returncode != 5:                 # 5: it stopped itself after a fault it reported
            run.failed.append(f"after its last answer, {case_id} {call}: " + ": ".join(why))


def _answer(out: Path, line: "dict | None") -> "dict | None":
    """A result line with its arrays. A file that is not there or makes no sense is that call's
    failure; a disk that cannot be read is the gate's own, and is raised."""
    if line is None or line["status"] != "ok":
        return line
    name = f"{line['case'].replace(':', '_')}.{line['call']}.npz"
    try:
        with np.load(out / "answers" / name) as z:
            return {**line, "arrays": {k: z[k] for k in z.files}}
    except (FileNotFoundError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as e:
        return {**line, "status": "error",
                "message": f"its answer could not be read: {type(e).__name__}: {e}"}


# ------------------------------------------------------------------ the whole gate

@dataclass
class SettingRun:
    verdicts: "list[Verdict]" = field(default_factory=list)
    failed: "list[str]" = field(default_factory=list)       # what broke beside its calls
    skipped: str = ""                                       # why it did not run
    left_out: "dict[str, str]" = field(default_factory=dict)        # call -> why it is not made


def _no_room(verdicts) -> int:
    return sum(v.kind == "unanswered" for v in verdicts)


@dataclass
class Report:
    """What a run has found so far. `gate` makes it with the new side's answers and every step adds
    to it, so that it can be read, and is written, at any moment."""
    head: Side
    base: "Side | None"
    cases: "list[Case]"
    device: str
    scope: str                          # what of a whole gate was asked for
    replay: str                         # the command that makes this comparison
    folder: Path
    seed: "int | None"                  # None where the cases do not share one
    verdicts: "list[Verdict]" = field(default_factory=list)     # the default run
    settings: "dict[str, SettingRun]" = field(default_factory=dict)
    failed: "list[str]" = field(default_factory=list)           # what broke beside the calls
    wrong: "dict[str, list[str]]" = field(default_factory=dict)     # by the reference, by case
    checked: "set[tuple[str, str]]" = field(default_factory=set)    # (case, call) it looked at
    added: "set[str]" = field(default_factory=set)      # calls the old version does not have
    gone: "set[str]" = field(default_factory=set)       # calls the new version does not have
    features: "dict[str, int]" = field(default_factory=dict)
    warnings: "list[str]" = field(default_factory=list)
    seconds: "dict[str, float]" = field(default_factory=dict)
    stopped: "list[str]" = field(default_factory=list)  # steps of the gate itself that failed
    done: bool = False                                  # every step has had its turn

    def _bad(self) -> "list[Verdict]":
        every = self.verdicts + [v for s in self.settings.values() for v in s.verdicts]
        return [v for v in every if v.kind in BAD]

    def _failed(self) -> "list[str]":
        return self.failed + [f"under {n}: {f}" for n, s in self.settings.items() for f in s.failed]

    def _shown(self) -> "set[tuple[str, str]]":
        """The (case, call) pairs that show something. With an old side: those with an answer the
        two sides share, and nothing else counts, since the new side agreeing with itself or with
        the reference says nothing about the old one. Alone: those the reference checked, or that
        answered a setting as they did the default."""
        if self.base is not None:
            return {(v.case, v.call) for v in self.verdicts if v.kind == "same"}
        return self.checked | {(v.case, v.call) for s in self.settings.values()
                               for v in s.verdicts if v.kind == "same"}

    def _compared(self) -> "set[str]":
        return {case for case, _ in self._shown()}

    def _whole(self) -> "set[str]":
        """The cases of which every call shows something, and none that it is wrong."""
        shown = self._shown()
        return ({c.id for c in self.cases if all((c.id, k) in shown for k in c.calls)}
                - {v.case for v in self._bad()} - set(self.wrong))

    def _never(self) -> "list[str]":
        """The calls the run made and that show something on no case. One the old version does not
        have is left out: a change that adds a call could not pass otherwise. With no old side to
        say whether that is new, a call that fits on no case under a setting is one too."""
        made = {k for c in self.cases for k in c.calls} - self.added
        never = [k for k in CALLS if k in made - {call for _, call in self._shown()}]
        for name, s in self.settings.items() if self.base is None else ():
            never += [f"{k} under {name}" for k in CALLS if k not in never
                      and {v.kind for v in s.verdicts if v.call == k} == {"unanswered"}]
        return never

    def _same_sources(self) -> bool:
        return self.base is not None and self.base.key == self.head.key

    @property
    def exit_code(self) -> int:
        """1 where anything differed, failed or is wrong. 0 only where the run was finished, the
        sides are two versions, and every case and every kind of call was compared somewhere; a call
        that did not fit on one case is listed, and passes where it was compared on another."""
        if self._bad() or self._failed() or self.wrong:
            return 1
        whole = self.cases and self._compared() >= {c.id for c in self.cases}
        return 0 if (whole and self.done and not self.stopped and not self._never()
                     and not self._same_sources()) else 2

    @property
    def headline(self) -> str:
        bad, said = self._bad(), []
        different = [c for c in CALLS if any(v.call == c and v.kind == "different" for v in bad)]
        failed = [v for v in bad if v.kind == "broken"]
        broken = {v.case for v in failed if v.tried}
        untried = {v.case for v in failed} - broken
        if different:
            said.append(f"DIFFERENT: {', '.join(different)}")
        if self.wrong:
            said.append(f"WRONG: {len(self.wrong)} {_cases(len(self.wrong))}")
        if broken or self._failed():
            said.append("BROKEN: " + (f"{len(broken)} {_cases(len(broken))}" if broken
                                      else self._failed()[0].splitlines()[0])
                        + (f" ({len(untried)} not tried)" if untried else ""))
        unfinished = ["NOT FINISHED"] if self.stopped or not self.done else []
        if said:
            return "; ".join(said + unfinished)
        if not self._compared():
            return "; ".join(["NOTHING COMPARED", *unfinished])
        out = len(self.cases) - len(self._compared())
        but = [f"{out} {_cases(out).upper()} NOT COMPARED"] if out else []
        if self._never():
            but.append(f"NEVER COMPARED: {', '.join(self._never())}")
        if self._same_sources():
            but.append("BOTH SIDES ARE THE SAME SOURCES")
        good = "SAME ANSWERS" if self.base is not None else "NO ERROR FOUND"
        return good + (f", BUT {'; '.join(but + unfinished)}" if but + unfinished else "")

    @property
    def line(self) -> str:
        name = self.head.label + (" (uncommitted)" if self.head.dirty else "")
        sides = f"{self.base.label} -> {name}" if self.base is not None else f"{name} alone"
        parts, whole = [f"gate: {self.headline}", sides, self.scope], self._whole()
        for kind, prefix in (("formulas", ("formula:", "repo:")), ("random", ("random:",)),
                             ("saved", ("saved:",))):
            ids = {c.id for c in self.cases if c.id.startswith(prefix)}
            if ids:
                seed = f" seed {self.seed}" if kind == "random" and self.seed is not None else ""
                parts.append(f"{kind} {len(ids & whole)}/{len(ids)}{seed}")
        if self.base is not None:
            same = sum(v.kind == "same" for v in self.verdicts)
            parts.append(f"calls {same:,}/{len(_asked(self.cases)):,}")
        if self.settings:
            clean = sum(any(v.kind == "same" for v in s.verdicts) and not s.failed
                        and not any(v.kind in BAD for v in s.verdicts)
                        for s in self.settings.values())
            why = [f"{n}: {s.skipped}" for n, s in self.settings.items() if s.skipped]
            why += [f"{n}: {_no_room(s.verdicts)} calls not taken"
                    for n, s in self.settings.items() if _no_room(s.verdicts)]
            parts.append(f"settings {clean}/{len(self.settings)}"
                         + (f" ({'; '.join(why)})" if why else ""))
        made = {k for c in self.cases for k in c.calls}
        why = {k: sorted({c.left_out[k] for c in self.cases if k in c.left_out}) for k in CALLS}
        if none := [f"{k} ({'; '.join(w)})" for k, w in why.items() if w and k not in made]:
            parts.append(f"(not made: {', '.join(none)})")
        if self.base is not None and self.base.gate != self.head.gate:
            parts.append("(gate changed)")
        for what, calls in (("new here", self.added), ("gone here", self.gone)):
            if calls:
                parts.append(f"({what}: {', '.join(sorted(calls))})")
        return "  ".join([*parts, self.device])

    def _left_out(self) -> "list[str]":
        """Every call that was not made, by its reason."""
        out, by_case, by_setting = [], {}, {}
        for c in self.cases:
            for call, why in c.left_out.items():
                by_case.setdefault((call, why), []).append(c.id)
        same: "dict[tuple[str, int], list[str]]" = {}
        for (call, why), ids in by_case.items():
            same.setdefault((why, len(ids)), []).append(call)
        out += [f"not made on {n:,} {_cases(n)}: {', '.join(calls)}: {why}"
                for (why, n), calls in same.items()]
        for name, s in self.settings.items():
            for why in dict.fromkeys(s.left_out.values()):
                calls = tuple(k for k, w in s.left_out.items() if w == why)
                by_setting.setdefault((calls, why), []).append(name)
        for (calls, why), names in by_setting.items():
            where = "any setting" if len(names) == len(self.settings) else ", ".join(names)
            out.append(f"not made under {where}: {', '.join(calls)}: {why}")
        large = sum(c.clauses > SETTING_CLAUSES for c in self.cases)
        if self.settings and large:
            out.append(f"{large} {_cases(large)} over {SETTING_CLAUSES:,} clauses ran under the "
                       "default setting alone")
        return out

    @property
    def text(self) -> str:
        out, every = [], [("", self.verdicts),
                          *((f" under {n}", s.verdicts) for n, s in self.settings.items())]
        for where, verdicts in every:
            for v in verdicts:
                if v.kind in BAD and v.tried:
                    out.append(f"{v.kind.upper()}  {v.case}  {v.call}{where}\n    {v.text}\n"
                               f"    replay: {self.replay} --only {v.case}")
            left: "dict[str, int]" = {}
            for v in verdicts:
                if not v.tried:
                    left[v.text] = left.get(v.text, 0) + 1
            out += [f"BROKEN  {n} calls{where}: {why}" for why, n in left.items()]
        out += [f"BROKEN  {f}" for f in self._failed()]
        for case, found in self.wrong.items():
            out.append(f"WRONG  {case}, whoever it is compared with\n    " + "\n    ".join(found)
                       + f"\n    replay: {self.replay} --only {case}")
        out += [f"NOT FINISHED  {f}" for f in self.stopped]
        count = {k: sum(v.kind == k for v in self.verdicts) for k in ("same", "new", "unanswered")}
        out.append(f"calls: {count['same']:,} the same, {count['new']:,} with nothing to compare, "
                   f"{count['unanswered']:,} that the device could not take")
        for where, verdicts in every:
            why: "dict[tuple[str, str], list[str]]" = {}
            for v in verdicts:
                if v.kind in ("unanswered", "new") and v.text:
                    why.setdefault((v.call, v.text), []).append(v.case)
            out += [f"  {ids[0] if len(ids) == 1 else f'{len(ids)} cases'} {call}{where}: "
                    f"{text[:200]}" for (call, text), ids in why.items()]
        if self._never():
            out.append(f"never compared: {', '.join(self._never())}")
        out += self._left_out()
        out.append("ran: " + ", ".join(f"{k} {n:,}" for k, n in sorted(self.features.items())))
        out += [f"warning: {w}" for w in self.warnings]
        out.append("seconds: " + ", ".join(f"{k} {s:.0f}" for k, s in self.seconds.items()))
        out += [f"{name} side: {side.label}, {side.root}"
                for name, side in (("old", self.base), ("new", self.head)) if side is not None]
        out.append(f"answers and logs: {self.folder}")
        return "\n".join([*out, "", self.line])


def _cases(n: int) -> str:
    return "case" if n == 1 else "cases"


def _only(cases: "list[Case]", wanted) -> "list[Case]":
    """The cases with those of their calls that are among the (case, call) pairs `wanted`."""
    out = [c.only([k for k in c.calls if (c.id, k) in wanted]) for c in cases]
    return [c for c in out if c.calls]


def _asked(cases: "list[Case]") -> "list[tuple[str, str]]":
    return [(c.id, k) for c in cases for k in c.calls]


def scope(opts: Options, backend: str) -> str:
    """What of a whole gate was asked for, in the words of the last line: a reader who sees "same
    answers" should not have to guess that it was one share of eight."""
    said = ["one case" if opts.only is not None else
            {"none": "no formulas"}.get(opts.which, opts.which)]
    if opts.shard is not None:
        said.append(f"share {opts.shard[0]}/{opts.shard[1]}")
    if not opts.settings:
        said.append("no settings")
    if not opts.oracle:
        said.append("no reference")
    if backend != "cuda":
        said.append(f"on {backend}")
    return ", ".join(said)


def _no_effect(name: str, got: SideRun) -> str:
    """Why a setting's run shows that it was not in force, or "". For the settings whose effect a
    worker can see; without this, a variable the engine stopped reading would leave a second
    default run that passes for the setting's."""
    lines = list(got.lines.values())
    if name == "64-bit":
        narrow = {n for ln in lines if (n := ln["notes"].get("shift", 32)) != 32}
        return f"64-bit words were asked for and a call ran with shift {min(narrow)}" if narrow else ""
    if name == "no-queue":
        n = sum(ln["features"].get("queued_launches", 0) for ln in lines)
        return f"no queue was asked for and {n:,} launches were queued" if n else ""
    if got.meta["backend"] != SETTINGS[name].get("GPAP_BACKEND", got.meta["backend"]):
        return f"it ran on the {got.meta['backend']} backend"
    return ""


def _run_setting(opts, name: str, backend: str, new: SideRun, unshared: set, backends: set,
                 r: Report, res: SettingRun) -> None:
    """The new side under one setting, its result in `res`. A call that repeats the side's default
    answer passes, unless it is `unshared`: by default the old side had no answer to share with it.
    For every other the old side is asked, under the same setting, and `settle` decides. `backends`
    holds (side, backend) where that side has found a device in this run: one that is then gone is a
    failure of its own, on either side."""
    env = {"GPAP_BACKEND": backend, **SETTINGS[name]}
    why = {"encode": "it uses no engine", **NOT_THERE.get(name, {}),
           **NOT_ON.get(env["GPAP_BACKEND"], {})}
    res.left_out = {k: why[k] for k in CALLS if k in why and any(k in c.calls for c in r.cases)}
    small = [c.without(why) for c in r.cases if c.clauses <= SETTING_CLAUSES]
    small = [c for c in small if c.calls]
    if not small:
        res.skipped = "no case small enough"
        return
    there = {side: r.folder / f"{side}-{name}" for side in ("new", "old")}

    def run(side: str, cases: "list[Case]") -> SideRun:
        got = run_side(r.head if side == "new" else r.base, cases, there[side], env,
                       timeout=opts.timeout)
        whose, at = "the old side: " if side == "old" else "", (side, env["GPAP_BACKEND"])
        res.failed += [whose + f for f in got.failed]
        if got.stopped and got.meta is None:
            raise got.stopped
        if got.no_device and at in backends:
            res.failed.append(f"{whose}the device this run has used is gone: "
                              + next(iter(got.lines.values()))["message"])
        if got.meta is not None:
            backends.add(at)
        return got

    got = run("new", small)
    if got.no_device:
        if not res.failed and r.base is not None:
            least = min(small, key=lambda c: c.clauses)
            old = run("old", [least.only(least.calls[:1])])
            if not old.no_device:
                res.failed.append("no device, and the old version " + (
                    "finds one" if old.meta is not None else "does not start"))
            if old.stopped:
                raise old.stopped
        res.skipped = "" if res.failed else "no device"
        return
    if got.meta is not None and (said := _no_effect(name, got)):
        res.failed.append(f"the setting had no effect: {said}")

    def answers(at):
        return _answer(r.folder / "new", new.lines[at]), _answer(there["new"], got.lines[at])

    left: "dict[tuple[str, str], tuple[int, Verdict]]" = {}     # what the old side has a word in
    for at in got.reached(_asked(small)):
        if outcome(new.lines[at]) == "failed":
            continue                            # reported already, and nothing to hold this to
        default, under = answers(at)
        v = judge(*at, default, under, SETTING)
        if v.kind != "same" or at in unshared:
            if v.tried and at[1] not in r.added:
                left[at] = len(res.verdicts), v
            v = settle(v, default, None, under)     # as far as it goes without the old side
        res.verdicts.append(v)
    if got.stopped:
        raise got.stopped
    if r.base is None or not left:
        return
    _keep(r)
    old = run("old", _only(small, left))
    for at in old.reached(list(left)):
        (i, v), (default, under) = left[at], answers(at)
        res.verdicts[i] = settle(v, default, _answer(there["old"], old.lines[at]), under)
    if old.stopped:
        raise old.stopped


def _differing_items(call: str, v: Verdict, was: dict, now: dict) -> list:
    """What the oracle should look at in two answers that differ: tuples for a probe, else the
    position of the first item that does."""
    if call.startswith("probe") and "conflicting" in was and "conflicting" in now:
        a, b = ({tuple(t) for t in x["conflicting"].tolist()} for x in (was, now))
        return sorted(a ^ b)[:16]
    return [d.index for d in v.diffs if d.index is not None][:1]


def _explain(opts, env: dict, r: Report) -> None:
    """Look into the first few differences: does each side say the same thing twice, and which of
    the two does the reference agree with?"""
    bad = [v for v in r.verdicts if v.kind == "different" and v.diffs][:EXPLAINED]
    if not bad:
        return
    by_id = {c.id: c for c in r.cases}
    again = _only(r.cases, {(v.case, v.call) for v in bad})
    second = {}
    for name, side in (("old", r.base), ("new", r.head)):
        second[name] = run_side(side, again, r.folder / f"again-{name}", env, timeout=opts.timeout)
        if second[name].stopped:
            raise second[name].stopped
    oracles: dict = {}
    for v in bad:
        first = {n: _answer(r.folder / n, {"status": "ok", "case": v.case, "call": v.call})["arrays"]
                 for n in ("old", "new")}
        lines = {n: _answer(r.folder / f"again-{n}", second[n].lines[v.case, v.call])
                 for n in ("old", "new")}
        lost = [f"the {n} side's second run: {x['status']}: {x['message']}"
                for n, x in lines.items() if x["status"] != "ok"]
        moved = [n for n, x in lines.items() if x["status"] == "ok"
                 and diff_arrays(first[n], x["arrays"])]
        v.text += "".join(f"\n    {what}" for what in lost)
        if moved:
            v.text += (f"\n    does not repeat: the {' and the '.join(moved)} side answers "
                       "otherwise on a second run")
        elif not lost:
            v.text += "\n    the same on a second run of both sides"
        if v.case not in oracles:
            oracles[v.case] = read_oracle(by_id[v.case]) if opts.oracle else None
        o = oracles[v.case]
        if o is None or not o.can_check(v.call):
            continue
        items = _differing_items(v.call, v, first["old"], first["new"])
        inputs = np.load(by_id[v.case].inputs)
        wrong = {n: o.check(v.call, inputs, first[n], also=items) for n in ("old", "new")}
        said = {(True, False): "the old answer is wrong and the new one is not",
                (False, True): "the new answer is wrong", (True, True): "both answers are wrong",
                (False, False): "cannot tell: neither answer is wrong where it looked"}
        v.text += f"\n    the reference: {said[bool(wrong['old']), bool(wrong['new'])]}"
        for n in ("old", "new"):
            v.text += "".join(f"\n      {n}: {w[:200]}" for w in wrong[n][:2])


def _check(new: SideRun, r: Report) -> None:
    """Hold the new side's answers on the random and the saved cases to the reference, and read on
    every case what a call found by itself."""
    def note(case, call, found):
        r.checked.add((case, call))
        if found:
            more = f" (and {len(found) - 3} more)" if len(found) > 3 else ""
            r.wrong.setdefault(case, []).append(
                f"{call}: " + "; ".join(w[:200] for w in found[:3]) + more)

    for c in r.cases:
        o = read_oracle(c) if c.id.startswith(("random:", "saved:")) else None
        inputs = np.load(c.inputs) if o is not None else None
        for call in c.calls:
            line = _answer(r.folder / "new", new.lines[c.id, call])
            if o is None:
                if call in OWN_WORD and outcome(line) == "ok":
                    note(c.id, call, own_word(call, line["arrays"]))
            elif o.can_check(call) and outcome(line) == "ok":
                note(c.id, call, o.check(call, inputs, line["arrays"]))
            elif o.can_check(call) and outcome(line) == "rule":
                note(c.id, call, o.refused(call))


def _replay(opts: Options, backend: str) -> str:
    """The command that makes this comparison again, but for the case."""
    named = (("base", opts.base), ("head", opts.head),
             ("backend", opts.backend or (backend if backend != "cuda" else None)),
             ("timeout", f"{opts.timeout:g}" if opts.timeout != Options.timeout else None))
    return " ".join([typed(), *(f"--{k} {shlex.quote(v)}" for k, v in named if v is not None),
                     *(["--no-base"] if opts.no_base else [])])


def _run_folder(out: "str | None") -> tuple:
    """(a new folder for a run's inputs, answers and report, the `hold` on it). In the gate's own
    place the oldest runs make room for it, none that is still going on. A folder the caller names
    is theirs to clear, and has to be empty: a run adds to the files it finds."""
    if out is not None:
        folder = Path(out)
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise ValueError(f"{folder} is not empty: --out takes a new folder for each run")
        return folder.resolve(), None
    runs = paths.gate_dir() / "runs"
    with locked(runs):
        prune(runs, KEPT_RUNS - 1, age=lambda p: p.name)
        now = time.time_ns()                    # names sort by age, within one second too
        at = time.strftime("%Y%m%d-%H%M%S", time.localtime(now // 10**9))
        folder = runs / f"{at}-{now % 10**9 // 1000:06d}-{os.getpid()}"
        folder.mkdir()
        return folder, hold(folder)


def _inputs(opts: Options, backend: str, picks, folder: Path) -> "list[Case]":
    """The cases with their inputs written, and without the calls that nobody can make or judge."""
    why = dict(NOT_ON.get(backend, {}))
    if opts.no_base:
        why["encode"] = "no old side to hold it to"
    return [write(p, folder).without(why) for p in picks]


def gate(opts: Options, *, say=lambda s: None) -> Report:
    """Run the gate `opts` describe. Raises where there is nothing to report: NothingToCompare,
    NoDevice, SideFailed, trees.BuildFailed, and what the file system says before the new side has
    answered. After that whatever goes wrong is in the report, and never takes from it; Ctrl-C ends
    the run with the report as it stands."""
    repo = checkout()
    began = time.monotonic()
    seconds: "dict[str, float]" = {}

    def lap(name):
        nonlocal began
        now = time.monotonic()
        seconds[name] = seconds.get(name, 0.0) + now - began
        began = now

    backend = opts.backend or os.environ.get("GPAP_BACKEND") or "cuda"
    picks, missing = choose(opts)
    if missing:
        raise NothingToCompare(
            f"{len(missing)} of the formulas are not on this machine: "
            + fetch_command(opts.which, opts.only)
            + (", and `--set none` goes without" if opts.only is None else ""))
    base = None
    if not opts.no_base:
        spec = opts.base if opts.base is not None else default_base(repo, opts.head)
        say(f"old side: {spec}")
        base = prepare(spec, repo)
    head = prepare(opts.head, repo)
    lap("build")
    folder, held = _run_folder(opts.out)                                    # noqa: F841
    say(f"{len(picks)} cases in {folder}")
    cases = _inputs(opts, backend, picks, folder / "inputs")
    lap("inputs")
    env = {"GPAP_BACKEND": backend}
    say(f"new side: {head.label}")
    new = run_side(head, cases, folder / "new", env, timeout=opts.timeout)
    lap("new")
    if new.stopped and new.meta is None:
        raise new.stopped
    if cases and new.meta is None:
        why = new.lines[_asked(cases)[0]]["message"]
        raise NoDevice(why) if new.no_device else SideFailed(f"{head.label}: {why}")

    r = Report(head, base, cases, new.meta["device"] if cases else "no run", scope(opts, backend),
               _replay(opts, backend), folder, opts.seed if opts.only is None else None,
               seconds=seconds,
               failed=list(new.failed), features=_features(new),
               # its own failures: they need nobody to compare with
               verdicts=[v for v in (judge(*at, None, new.lines[at])
                                     for at in new.reached(_asked(cases))) if v.kind in BAD])
    if new.stopped and not (r._bad() or r._failed()):
        raise new.stopped                       # there is nothing to tell
    r.warnings += _warnings(opts, new, r.features)
    _keep(r)
    if r._bad() or r._failed():
        say(f"so far: {r.line}")

    def step(name, f, *args) -> bool:
        """One step after the new side has answered; did it end? It writes what it finds into the
        report as it goes, so an error in it, or in a later one, takes nothing back."""
        said = len(r.stopped)
        try:
            f(*args)
        except Exception as e:                            # noqa: BLE001 -- told in the report
            at = traceback.extract_tb(e.__traceback__)[-1]
            r.stopped.append(f"{name}: {type(e).__name__}: {e} ({Path(at.filename).name}:"
                             f"{at.lineno})")
        lap(name)
        _keep(r)
        return len(r.stopped) == said

    def steps():
        if base is not None:
            say(f"old side: {base.label}")
        compared = step("old", _compare, opts, env, new, r)
        say(f"so far: {r.line}")
        if compared and base is not None:
            step("differences", _explain, opts, env, r)
        if opts.oracle:
            say("the reference propagator")
            step("reference", _check, new, r)
        if compared and opts.settings and cases:    # an old side that did not run cannot be asked
            backends = {("new", backend), ("old", backend)}
            unshared = {(v.case, v.call) for v in r.verdicts if v.kind in ("new", "unanswered")
                        and base is not None and v.call not in r.added}
            for name, pins in SETTINGS.items():
                if pins == env:
                    continue                    # the default run was this one
                say(f"{head.label}: {name}")
                r.settings[name] = SettingRun()
                step(name, _run_setting, opts, name, backend, new, unshared, backends, r,
                     r.settings[name])
        r.done = True

    try:
        if new.stopped:
            raise new.stopped
        steps()
    except KeyboardInterrupt:
        r.stopped.append("interrupted")
    except OSError as e:                        # the new side's own: `step` keeps every other
        r.stopped.append(f"new: {type(e).__name__}: {e}")
    _keep(r)
    return r


def _keep(r: Report) -> None:
    """Write the report as it stands: a run that is stopped from outside leaves what it had."""
    try:
        (r.folder / "report.txt").write_text(r.text + "\n")
    except OSError as e:
        said = f"report.txt could not be written: {e}"
        r.warnings += [said] if said not in r.warnings else []


def _compare(opts: Options, env: dict, new: SideRun, r: Report) -> None:
    """The old side's default run, and the verdict on every call asked for, one by one: what was
    found stays where the next answer cannot be read. The new side's own failures are there
    already, and no old answer changes them."""
    asked, old = _asked(r.cases), SideRun({})
    if r.base is not None and asked:
        old = run_side(r.base, r.cases, r.folder / "old", env, timeout=opts.timeout)
        if old.stopped and old.meta is None:
            raise old.stopped
        if old.meta is None:
            raise SideFailed(f"the old side did not run: {old.lines[asked[0]]['message']}")
        r.failed += [f"the old side: {f}" for f in old.failed]
        r.added = {call for (_, call), line in old.lines.items() if line["status"] == "unknown"}
        r.gone = set(old.meta.get("calls", ())) - set(new.meta.get("calls", ()))
    failed = {(v.case, v.call) for v in r.verdicts}
    for at in old.reached(asked):
        if at not in failed:
            r.verdicts.append(judge(*at, _answer(r.folder / "old", old.lines.get(at)),
                                    _answer(r.folder / "new", new.lines[at])))
    if old.stopped:
        raise old.stopped


def _features(new: SideRun) -> "dict[str, int]":
    out: "dict[str, int]" = {}
    for line in new.lines.values():
        for name, n in line["features"].items():
            out[name] = out.get(name, 0) + n
    return out


def _warnings(opts: Options, new: SideRun, features: "dict[str, int]") -> "list[str]":
    """What the run says nothing about: features that never ran, and formulas left out."""
    called = {call for _, call in new.lines}
    said = [f"no {name.replace('_', ' ')} in the whole run: this says nothing about them"
            for name, call in FEATURES.items() if call in called and not features.get(name)]
    if cut := features.get("cut_searches"):
        said.append(f"{cut:,} search{'es were' if cut > 1 else ' was'} cut at a fixed number of "
                    "probes, for the formula's size: the rest is not compared")
    out = unchecked(opts) if opts.only is None else []
    if out:
        said.append(f"{len(out)} formula{'s' if len(out) > 1 else ''} left out: with no old side "
                    "there is nothing to hold them to"
                    + (f" above {SETTING_CLAUSES:,} clauses" if opts.settings else ""))
    return said
