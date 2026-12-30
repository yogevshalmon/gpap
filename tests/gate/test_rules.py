"""When a run may pass: the rules once more, written as a table (`agreed`), and the real `gate()`
held to it in every combination of what two versions can do with a call, by default and under a
setting. Only the workers are replaced, by a table, so that all of them take seconds. States tried
one at a time are not enough: a rule bent for one opens another. Then what an error of the gate's own
does to a verdict."""
import itertools
from pathlib import Path

import numpy as np
import pytest

from gpap.gate import run as gate_run
from gpap.gate.cases import Case
from gpap.gate.run import Options, SideRun, gate
from gpap.gate.trees import Side

ANSWERS = ("A", "B", "rule")            # two different answers, and the refusal gpap.h fixes
CALLS = (*ANSWERS, "room", "scalar", "refused", "crash")    # what a side can do with one call
SIDES = ("no device", "no start", "dies")       # and with all: the last after answering A to each
CASES = ("random:1:0", "random:1:1")


def line(case, call, did):
    out = {"case": case, "call": call, "status": "ok", "code": 0, "message": did, "seconds": 0.0,
           "features": {}, "notes": {"shift": 32}, "value": did}
    out.update({"room": {"status": "refused", "code": 6},
                "scalar": {"status": "refused", "code": 5, "notes": {"scalar_only": True}},
                "rule": {"status": "refused", "code": 5, "notes": {"root_conflict": True}},
                "refused": {"status": "refused", "code": 5}, "crash": {"status": "crash"},
                "absent": {"status": "unknown"}, "no device": {"status": "no device"},
                "no start": {"status": "not tried"}}.get(did, {}))
    return out


class Table:
    """What each side does with the call `vivify`, by default and under the one setting: `did` maps
    (side, under the setting) to an outcome above. `check` is always answered alike."""

    def __init__(self):
        self.did, self.on, self.asked = {}, CASES, []

    def run_side(self, side, cases, out, extra, *, timeout):
        under = extra != {"GPAP_BACKEND": "cuda"}
        did = self.did[side.label, under]
        self.asked.append((side.label, under))
        if did in ("no device", "no start"):
            return SideRun({(c.id, k): line(c.id, k, did) for c in cases for k in c.calls},
                           failed=["no start"] if did == "no start" else [],
                           no_device=did == "no device")
        return SideRun({(c.id, k): line(c.id, k, did if k == "vivify" and c.id in self.on
                                        and did != "dies" else "A") for c in cases for k in c.calls},
                       {"backend": extra["GPAP_BACKEND"], "device": "Fake GPU"},
                       failed=["died after its last answer"] if did == "dies" else [])


@pytest.fixture
def table(tmp_path, monkeypatch):
    t = Table()
    monkeypatch.delenv("GPAP_BACKEND", raising=False)
    monkeypatch.setattr(gate_run, "run_side", t.run_side)
    monkeypatch.setattr(gate_run, "_answer", lambda out, ln: ln if ln is None or ln["status"] != "ok"
                        else {**ln, "arrays": {"x": np.array(ln["value"])}})
    monkeypatch.setattr(gate_run, "prepare", lambda spec, repo: Side(
        "old" if spec else "new", Path("/x"), Path("/x/lib"), False, "gate", spec or "new"))
    monkeypatch.setattr(gate_run, "choose", lambda opts: (CASES, []))
    monkeypatch.setattr(gate_run, "write", lambda name, folder: Case(
        name, "f.cnf", "i.npz", ["check", "vivify"], clauses=10))
    monkeypatch.setattr(gate_run, "_run_folder", lambda out: (tmp_path, None))

    def go(old, new, old_under=None, new_under=None, **opts):
        t.did = {("old", False): old, ("new", False): new, ("old", True): old_under,
                 ("new", True): new_under}
        t.asked.clear()
        return gate(Options(**{"base": "old", "settings": new_under is not None, "oracle": False,
                               "which": "none", **opts}))
    t.go = go
    return t


FAILS = ("crash", "refused", "no start", "dies")


def agreed(old, new, old_u, new_u, used, everywhere):
    """The status of a run in which one kind of call went like this: `old` and `new` by default (old
    is None: there is no old side, and the reference agrees with the new one), `old_u` and `new_u`
    under the setting, whose backend the run has `used` before or not, on every case or on one."""
    if new in FAILS or new_u in FAILS or old in ("crash", "dies"):
        return 1                                # a failure, whatever the other side does
    if old in ANSWERS and new != old:
        return 1                                # by default: another answer, or none any more
    if new in ANSWERS and new_u in ANSWERS and new_u != new:
        return 1                                # a setting never moves an answer
    if new_u == "no device":
        if used or old is not None and old_u != "no device":
            return 1                            # it was there, or the old version finds it
    elif old not in ("absent", None) and not (old in ANSWERS and new_u == new):
        # No answer that the versions share, so the old one is asked under the setting.
        if old_u in ("crash", "no start", "dies") or used and old_u == "no device":
            return 1
        if old_u in ANSWERS and new_u != old_u:
            return 1
    if everywhere and old not in (*ANSWERS, "absent", None):
        return 2                                # by default no case compares it
    return 2 if everywhere and old is None and {new, new_u} & {"room", "scalar"} else 0


@pytest.mark.parametrize("everywhere", [True, False], ids=["every case", "one case of two"])
@pytest.mark.parametrize("used", [True, False], ids=["a backend in use", "another backend"])
@pytest.mark.parametrize("alone", [False, True], ids=["two versions", "alone"])
def test_every_combination_ends_as_agreed(table, monkeypatch, alone, used, everywhere):
    """A pass where the table has none hides a change; a failure where it has none stops a correct
    one."""
    monkeypatch.setattr(gate_run, "SETTINGS", {
        "it": {"GPAP_SHIFT": "32"} if used else {"GPAP_BACKEND": "opencl"}})
    monkeypatch.setattr(gate_run, "NOT_ON", {})
    monkeypatch.setattr(gate_run, "_keep", lambda r: None)
    monkeypatch.setattr(gate_run, "_check", lambda new, r: r.checked.update(
        at for at, ln in new.lines.items() if gate_run.outcome(ln) in ("ok", "rule")))
    table.on = CASES if everywhere else CASES[:1]
    olds = [(None, "A")] if alone else [
        *itertools.product((*ANSWERS, "room", "refused", "crash", "dies"), (*CALLS, *SIDES)),
        *itertools.product(["absent"], ["absent", *SIDES])]
    news = [*itertools.product((*ANSWERS, "room", "scalar"), (*CALLS, *SIDES)),
            *itertools.product(FAILS[:2], ["A"])]
    other, n = [], 0
    for (old, old_u), (new, new_u) in itertools.product(olds, news):
        if old == "dies" and new_u != new:
            continue                            # a failure by default: the rest changes nothing
        got = table.go(old, new, old_u, new_u, no_base=alone, base=None if alone else "old",
                       oracle=alone).exit_code
        want, n = agreed(old, new, old_u, new_u, used, everywhere), n + 1
        if got != want:
            other.append(f"{old} -> {new}, under the setting {old_u} -> {new_u}: {got}, not {want}")
    assert not other, f"{len(other)} of {n}: " + "; ".join(other[:8])
    assert n > (45 if alone else 3000)


def test_the_old_side_is_asked_only_where_it_decides(table, monkeypatch):
    """Two versions that agree cost no second run of the old one under any setting."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"it": {"GPAP_SHIFT": "32"}})
    table.go("A", "A", "A", "A")
    assert ("old", True) not in table.asked
    table.go("absent", "A", "absent", "A")
    assert ("old", True) not in table.asked, "nor is it asked for a call it does not have"
    table.go("A", "A", "room", "room")
    assert ("old", True) in table.asked


def test_the_report_says_what_the_old_version_did(table, monkeypatch):
    """The words beside a setting's failure are what was seen of the old side, no more."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"it": {"GPAP_SHIFT": "32"}})
    for old, new, old_u, new_u, said in (
            ("rule", "rule", "rule", "crash", "the old version there: refuses it by rule"),
            ("A", "A", "A", "crash", "the old version there: it answers"),
            ("A", "A", "no device", "room", "the old side: the device this run has used is gone"),
            ("room", "room", "dies", "room", "the old side: died after its last answer"),
            ("room", "A", "no start", "A", "BROKEN: under it: the old side: no start")):
        r = table.go(old, new, old_u, new_u)
        assert r.exit_code == 1 and said in r.text, (old, new, old_u, new_u)
    r = table.go(None, "room", None, "A", base=None, no_base=True)
    assert "vivify under it: no answer from the default run: room" in r.text


STEPS = {"_compare": "old", "_explain": "differences", "_check": "reference", "_run_setting": "it"}


@pytest.mark.parametrize("error", [OSError(28, "No space left on device"), ValueError("bad"),
                                   KeyError("gone"), MemoryError()], ids=lambda e: type(e).__name__)
@pytest.mark.parametrize("step", STEPS)
def test_an_error_of_the_gates_own_takes_nothing_back(table, monkeypatch, step, error):
    """Whatever breaks after the new side has answered: a failure already found is told, with status
    1, and a run that had found nothing says that it was not finished. It is never a pass."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"it": {"GPAP_SHIFT": "32"}})
    monkeypatch.setattr(gate_run, "_check", lambda new, r: None)

    def broken(*a, **k):
        raise error
    monkeypatch.setattr(gate_run, step, broken)
    r = table.go("A", "A", "A", "A", oracle=True)
    assert r.exit_code == 2 and "NOT FINISHED" in r.line
    assert f"NOT FINISHED  {STEPS[step]}: {type(error).__name__}" in r.text
    r = table.go("A", "crash", "A", "crash", oracle=True)
    assert r.exit_code == 1 and "BROKEN: 2 cases; NOT FINISHED" in r.line
    r = table.go("A", "B", "A", "B", oracle=True)
    if step == "_compare":
        assert r.exit_code == 2 and "SAME" not in r.line, "nothing had been compared yet"
    else:
        assert r.exit_code == 1 and "DIFFERENT: vivify; NOT FINISHED" in r.line


def test_a_later_setting_does_not_undo_an_earlier_one(table, monkeypatch):
    """The first setting finds a difference and the second breaks."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"one": {"GPAP_SHIFT": "32"},
                                               "two": {"GPAP_QUEUE": "0"}})
    real = table.run_side

    def run_side(side, cases, out, extra, *, timeout):
        if "GPAP_QUEUE" in extra:
            raise OSError(28, "No space left on device")
        return real(side, cases, out, extra, timeout=timeout)
    monkeypatch.setattr(gate_run, "run_side", run_side)
    r = table.go("A", "A", "A", "B")
    assert r.exit_code == 1 and "vivify under one" in r.text and "NOT FINISHED  two" in r.text


def test_what_a_setting_moved_outlives_the_question_to_the_old_side(table, monkeypatch, tmp_path):
    """The old side is asked just when something was found. The answer that a setting moved is told
    when that run fails, and is in the file while it goes on; a call that did not fit is left open,
    since nobody has said whether that is new."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"it": {"GPAP_SHIFT": "32"}})
    real, written = table.run_side, []

    def run_side(side, cases, out, extra, *, timeout):
        if side.label == "old" and "GPAP_SHIFT" in extra:
            written.append((tmp_path / "report.txt").read_text())
            raise OSError(28, "No space left on device")
        return real(side, cases, out, extra, timeout=timeout)
    monkeypatch.setattr(gate_run, "run_side", run_side)
    r = table.go("A", "A", "A", "B")
    assert r.exit_code == 1 and "DIFFERENT: vivify; NOT FINISHED" in r.line
    assert "DIFFERENT: vivify; NOT FINISHED" in written[0]
    r = table.go("A", "A", "A", "room")
    assert r.exit_code == 2 and "SAME ANSWERS, BUT NOT FINISHED" in r.line


@pytest.mark.parametrize("new, code", [("A", 2), ("crash", 1)])
def test_a_run_stopped_in_the_old_side_tells_of_the_new_one(table, monkeypatch, tmp_path, new, code):
    """The old side takes as long as the new one did. What the new side did wrong is in the file
    before that starts."""
    real, written = table.run_side, []

    def run_side(side, *a, **k):
        if side.label == "old":
            written.append((tmp_path / "report.txt").read_text())
            raise KeyboardInterrupt
        return real(side, *a, **k)
    monkeypatch.setattr(gate_run, "run_side", run_side)
    r = table.go("A", new)
    assert r.exit_code == code and "NOT FINISHED  interrupted" in r.text
    assert ("BROKEN" in written[0]) == ("BROKEN" in r.line) == (new == "crash")


def test_a_disk_that_fails_in_the_middle_keeps_what_was_read(table, monkeypatch):
    """That is the gate's own trouble and no failure of a side, so alone it is status 2. What had
    been compared before it stands."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"it": {"GPAP_SHIFT": "32"}})
    real = gate_run._answer

    def answer(out, ln):
        if ln is not None and ln["case"] == CASES[1] and ln["call"] == "vivify" and (
                out.name == where):
            raise OSError(5, "Input/output error")
        return real(out, ln)
    monkeypatch.setattr(gate_run, "_answer", answer)
    for where, moved in (("old", ("A", "B", "A", "B")), ("new-it", ("A", "A", "A", "B"))):
        r = table.go(*moved)
        assert r.exit_code == 1 and "DIFFERENT: vivify; NOT FINISHED" in r.line
        assert table.go("A", "A", "A", "A").exit_code == 2


def test_a_run_stopped_in_the_middle_tells_what_it_had(table, monkeypatch):
    """Two calls hang for a quarter of an hour each, and the user has seen enough. What had crashed
    or differed until then is in the report, on whichever side and under whichever setting; what had
    not come yet is no failure."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"it": {"GPAP_SHIFT": "32"}})
    real, how = table.run_side, KeyboardInterrupt()

    def stop(label, under):
        def run_side(side, cases, out, extra, *, timeout):
            got = real(side, cases, out, extra, timeout=timeout)
            if (side.label, "GPAP_SHIFT" in extra) == (label, under):
                got.stopped = how
                for call in ("check", "vivify"):
                    got.lines.pop((CASES[1], call), None)
            return got
        monkeypatch.setattr(gate_run, "run_side", run_side)
    for at, did, said in (
            (("new", False), ("A", "crash", "A", "A"), "BROKEN: 1 case"),
            (("old", False), ("A", "B", "A", "B"), "DIFFERENT: vivify"),
            (("old", False), ("crash", "A", "A", "A"), "BROKEN: 1 case"),
            (("old", False), ("A", "crash", "A", "A"), "BROKEN: 2 cases"),
            (("new", False), ("A", "refused", "A", "A"), "BROKEN: 1 case"),
            (("new", False), ("A", "dies", "A", "A"), "BROKEN: died after its last answer"),
            (("new", True), ("A", "A", "A", "crash"), "BROKEN: 1 case"),
            (("new", True), ("A", "A", "A", "B"), "DIFFERENT: vivify"),
            (("old", True), ("A", "A", "A", "room"), "DIFFERENT: vivify")):
        stop(*at)
        r = table.go(*did)
        assert r.exit_code == 1 and f"gate: {said}; NOT FINISHED" in r.line, (at, did, r.line)
        assert "NOT FINISHED  interrupted" in r.text
    for at in (("old", False), ("new", True)):
        stop(*at)
        assert table.go("A", "A", "A", "A").exit_code == 2
    for how in (KeyboardInterrupt(), OSError(28, "No space left on device")):
        stop("new", False)
        with pytest.raises(type(how)):
            table.go("A", "A", "A", "A")
        r = table.go("A", "crash", "A", "A")
        assert r.exit_code == 1 and "BROKEN: 1 case; NOT FINISHED" in r.line
        stop("new", True)
        r = table.go("A", "A", "A", "B")
        assert r.exit_code == 1 and "DIFFERENT: vivify; NOT FINISHED" in r.line


@pytest.mark.parametrize("where", ["again-old", "old-it"])
def test_a_stop_is_one_wherever_it_comes(table, monkeypatch, where):
    """While differences are looked into again, or the old side is asked for a device: nothing more
    is started, and the report says that the run was stopped."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"it": {"GPAP_BACKEND": "opencl"},
                                               "next": {"GPAP_SHIFT": "32"}})
    real, ran = table.run_side, []

    def run_side(side, cases, out, extra, *, timeout):
        got = real(side, cases, out, extra, timeout=timeout)
        ran.append(out.name)
        if out.name == where:
            got.stopped = KeyboardInterrupt()
        return got
    monkeypatch.setattr(gate_run, "run_side", run_side)
    r = table.go("A", "B", "A", "B") if where == "again-old" else table.go(
        "A", "A", "A", "no device")
    assert ran[-1] == where and "NOT FINISHED  interrupted" in r.text and r.exit_code == 1


def test_a_device_the_old_side_found_before_is_missed(table, monkeypatch):
    """OpenCL under the first setting and none under the second: the old side lost it in between, so
    what the new side could not take there has nobody to excuse it."""
    monkeypatch.setattr(gate_run, "SETTINGS", {
        "opencl": {"GPAP_BACKEND": "opencl"},
        "opencl-pieces": {"GPAP_BACKEND": "opencl", "GPAP_OPENCL_MAX_BUFFER": "1"}})
    real = table.run_side

    def run_side(side, cases, out, extra, *, timeout):
        table.did["old", True] = "no device" if "GPAP_OPENCL_MAX_BUFFER" in extra else "room"
        return real(side, cases, out, extra, timeout=timeout)
    monkeypatch.setattr(gate_run, "run_side", run_side)
    r = table.go("A", "A", "room", "room")
    assert r.exit_code == 1
    assert "under opencl-pieces: the old side: the device this run has used is gone" in r.text


def test_a_run_that_is_stopped_leaves_its_report(table, monkeypatch, tmp_path):
    """Ctrl-C, or a cluster's time limit, in the middle of the settings ends the run there and
    then. The report holds the difference and says that the run was not finished, so it cannot be
    taken for a pass, and its status is that of what was found."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"it": {"GPAP_SHIFT": "32"}})

    def stopped(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(gate_run, "_run_setting", stopped)
    for new, said, code in (("B", "DIFFERENT: vivify; NOT FINISHED", 1),
                            ("A", "SAME ANSWERS, BUT NOT FINISHED", 2)):
        r = table.go("A", new, "A", new)
        assert r.exit_code == code and said in r.line and not r.done
        assert said in (tmp_path / "report.txt").read_text()


@pytest.mark.parametrize("how", ["no device", "no start"])
def test_an_old_side_that_does_not_run_hides_nothing(table, monkeypatch, how):
    """Nothing can be compared, and what the new side did wrong by itself is still told."""
    r = table.go(how, "A")
    assert r.exit_code == 2 and "NOTHING COMPARED; NOT FINISHED" in r.line
    assert "the old side did not run" in r.text
    assert table.go(how, "crash").exit_code == 1
    monkeypatch.setattr(gate_run, "_check", lambda new, r: r.wrong.update(x=["wrong"]))
    assert table.go(how, "A", oracle=True).exit_code == 1
