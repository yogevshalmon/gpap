"""The gate's driver (gpap/gate/run.py): what a crash, a hang, a refusal or an empty run does to the
verdict, and what a worker is and is not told. The sides here are small fake packages whose runner
does what each test needs, so nothing below touches a GPU or a real library."""
import textwrap

import pytest

from gpap.gate import run as gate_run
from gpap.gate.cases import Case
from gpap.gate.run import Options, choose, gate, run_side
from gpap.gate.trees import Side

#: A stand-in for a side's gpap/gate/worker.py: it keeps the protocol and answers with `behave`.
FAKE = '''
import atexit, json, os, signal, sys, time
from pathlib import Path
import numpy as np

def main():
    {at_start}
    manifest, out = sys.argv[1:]
    out = Path(out)
    (out / "answers").mkdir(parents=True, exist_ok=True)
    if {no_device!r}:
        print("no device here", file=sys.stderr)
        return 4
    meta = {{"protocol": 1, "version": "0", "build_id": "b", "device": "Fake GPU",
            "backend": os.environ.get("GPAP_BACKEND", "cuda"),
            "calls": {calls!r},
            "package": str(Path(__file__).resolve().parents[1]), "library": os.environ["GPAP_LIB"]}}
    (out / "meta.json").write_text(json.dumps(meta))
    for case in json.loads(Path(manifest).read_text())["cases"]:
        for call in case["calls"]:
            with (out / "progress").open("a") as f:
                f.write(f"{{case['id']}} {{call}}\\n")
            status, value, code, features, notes = "ok", 0, 0, {{"folds": 1}}, {{}}
            message, more = "", {{}}
{behave}
            np.savez(out / "answers" / f"{{case['id'].replace(':', '_')}}.{{call}}.npz",
                     implied=np.array([value]), **more)
            with (out / "results.jsonl").open("a") as f:
                f.write(json.dumps({{"case": case["id"], "call": call, "status": status,
                                    "message": message, "seconds": 0.0, "code": code,
                                    "features": features, "notes": notes}}) + "\\n")
            if code == 2:
                return 5
    return 0

raise SystemExit(main())
'''


@pytest.fixture
def no_saved(tmp_path, monkeypatch):
    """Leave the repository's kept cases out: a count here is of what the test asked for."""
    monkeypatch.setattr(gate_run, "saved_dir", lambda: tmp_path / "no-saved-cases")


@pytest.fixture
def side(tmp_path):
    """Make a side out of the lines its runner adds."""
    def make(name, behave="pass", no_device=False, at_start="pass", calls=()):
        root = tmp_path / name
        (root / "gpap" / "gate").mkdir(parents=True)
        (root / "gpap" / "__init__.py").write_text("")
        (root / "gpap" / "gate" / "__init__.py").write_text("")
        (root / "gpap" / "gate" / "worker.py").write_text(
            FAKE.format(behave=textwrap.indent(textwrap.dedent(behave), " " * 12),
                        no_device=no_device, at_start=at_start, calls=list(calls)))
        return Side(name, root, root / "libgpap.so", False, gate="gate", key=name)
    return make


@pytest.fixture
def gated(side, no_saved, tmp_path, monkeypatch):
    """`gate()` between two fake sides on two small random cases."""
    monkeypatch.setenv("GPAP_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("GPAP_BACKEND", raising=False)   # the suite also runs under opencl

    runs = []

    def go(old, new, **opts):
        n = len(runs)
        runs.append(n)
        made = {"old": None if old is None else side(f"old{n or ''}", **old),
                None: side(f"new{n or ''}", **new)}
        monkeypatch.setattr(gate_run, "prepare", lambda spec, repo: made[spec])
        opts = {"base": "old", "no_base": old is None, "which": "none", "random_n": 2,
                "settings": False, "oracle": False, **opts}
        return gate(Options(**opts))
    return go


def cases(n, calls=("check", "rows")):
    return [Case(f"c:{i}", "f.cnf", "i.npz", list(calls)) for i in range(n)]


def test_a_crash_costs_one_call(side, tmp_path):
    """The worker is killed inside one call: that call is a crash with its signal named, and every
    other call, after it too, is answered."""
    s = side("s", "if case['id'] == 'c:1' and call == 'check': os.kill(os.getpid(), 9)")
    got = run_side(s, cases(3), tmp_path / "out", {}, timeout=60).lines
    assert len(got) == 6
    assert {k for k, v in got.items() if v["status"] != "ok"} == {("c:1", "check")}
    assert got["c:1", "check"]["status"] == "crash" and "SIGKILL" in got["c:1", "check"]["message"]


def test_a_gpu_fault_costs_one_call(side, tmp_path):
    """After a memory fault the device answers nothing more in that process. The runner stops
    there, and the calls that are left get a new one."""
    s = side("s", """
        if case['id'] == 'c:0' and call == 'check': status, code = 'error', 2
    """)
    got = run_side(s, cases(3), tmp_path / "out", {}, timeout=60).lines
    assert len(got) == 6
    assert [k for k, v in got.items() if v["status"] != "ok"] == [("c:0", "check")]


def test_a_worker_that_dies_after_its_last_answer_is_reported(gated):
    """Every answer was right and the process then crashed or hung on its way out: closing the
    device is part of what is being checked, and on either side it fails the run."""
    last = "case['id'] == 'random:1:1' and call == case['calls'][-1]"
    for end in ("os.kill(os.getpid(), 9)", "time.sleep(600)"):
        dies = {"behave": f"if {last}: atexit.register(lambda: {end})"}
        r = gated({}, dies, timeout=1.5)
        assert r.exit_code == 1 and "BROKEN" in r.line and "after its last answer" in r.text
    r = gated(dies, {}, timeout=1.5)
    assert r.exit_code == 1 and "the old side" in r.text


def test_the_side_that_was_loaded_is_the_side_that_was_meant(side, tmp_path):
    """A copy that lost its package would import another gpap from the environment, and the gate
    would compare that: the worker says what it loaded, and anything else is no verdict."""
    s = side("s")
    w = s.root / "gpap" / "gate" / "worker.py"
    w.write_text(w.read_text().replace("str(Path(__file__).resolve().parents[1])",
                                       "'/usr/lib/python3/gpap'"))
    with pytest.raises(gate_run.SideFailed, match="/usr/lib/python3/gpap"):
        run_side(s, cases(1), tmp_path / "out", {}, timeout=60)


def test_a_hang_costs_one_call(side, tmp_path):
    """A call that never ends is stopped at the limit and the rest go on. The limit is on one call,
    so a long run of short ones is not a hang."""
    s = side("s", "time.sleep(600 if case['id'] == 'c:0' and call == 'rows' else 0.3)")
    got = run_side(s, cases(3), tmp_path / "out", {}, timeout=1.2).lines
    assert {k: v["status"] for k, v in got.items() if v["status"] != "ok"} == {
        ("c:0", "rows"): "timeout"}
    assert len(got) == 6


def test_a_worker_that_hangs_at_its_start_was_stopped_by_the_limit(side, tmp_path):
    """Killed by SIGKILL and nothing more reads like the system's doing."""
    got = run_side(side("s", at_start="time.sleep(600)"), cases(1), tmp_path / "out", {},
                   timeout=0.5)
    assert "no answer after 0.5 s, before its first call" in got.failed[0]


def test_bytes_that_are_no_text_are_no_failure(side, tmp_path):
    """A driver library writes what it likes to stderr."""
    s = side("s", "sys.stderr.buffer.write(b'Ger\\xe4t'); sys.stderr.flush()")
    got = run_side(s, cases(2), tmp_path / "out", {}, timeout=60)
    assert len(got.lines) == 4 and {ln["status"] for ln in got.lines.values()} == {"ok"}


def test_a_line_cut_short_costs_its_own_call(side, tmp_path):
    """A worker that is killed in the middle of a line leaves it without an end. The next worker's
    first answer goes on a line of its own."""
    s = side("s", """
        if case['id'] == 'c:0' and call == 'rows':
            with (out / 'results.jsonl').open('a') as f: f.write('{"case": "c:0", "ca')
            os.kill(os.getpid(), 9)
    """)
    got = run_side(s, cases(2), tmp_path / "out", {}, timeout=60).lines
    assert {k: ln["status"] for k, ln in got.items() if ln["status"] != "ok"} == {
        ("c:0", "rows"): "crash"}


def test_an_answer_that_cannot_be_read_costs_one_call(gated):
    """A file cut short on one case hides no difference on another."""
    cut = {"behave": """
        value = int(call == 'mine')
        if case['id'] == 'random:1:0' and call == 'check': more = {'o': np.array([{}])}
    """}
    r = gated({}, cut)
    assert r.exit_code == 1 and "DIFFERENT: mine; BROKEN: 1 case" in r.line
    assert "its answer could not be read" in r.text


def test_a_stopped_driver_stops_its_worker(side, tmp_path, monkeypatch):
    """Ctrl-C can reach the driver alone. A worker left behind keeps the GPU. What it had answered
    counts."""
    from types import SimpleNamespace
    started = []
    real = gate_run.subprocess.Popen

    def interrupted(s):
        if started[-1].poll() is None and gate_run._lines(tmp_path / "out" / "results.jsonl"):
            raise KeyboardInterrupt
    monkeypatch.setattr(gate_run.subprocess, "Popen",
                        lambda *a, **k: started.append(real(*a, **k)) or started[-1])
    monkeypatch.setattr(gate_run, "time", SimpleNamespace(monotonic=gate_run.time.monotonic,
                                                          sleep=interrupted))
    got = run_side(side("s", "time.sleep(600 if call == 'rows' else 0)"), cases(1),
                   tmp_path / "out", {}, timeout=60)
    assert isinstance(got.stopped, KeyboardInterrupt) and started[0].poll() is not None
    assert list(got.lines) == [("c:0", "check")]


def test_a_disk_that_fills_up_keeps_what_a_side_had_done(side, tmp_path, monkeypatch):
    """A worker crashes and the next cannot be given its list of calls: the crash and the answers
    before it are there, with what stopped the rest."""
    real = gate_run.Path.write_text

    def full(self, *a, **k):
        if self.name == "manifest1.json":
            raise OSError(28, "No space left on device")
        return real(self, *a, **k)
    monkeypatch.setattr(gate_run.Path, "write_text", full)
    s = side("s", "if case['id'] == 'c:1': os.kill(os.getpid(), 9)")
    got = run_side(s, cases(3), tmp_path / "out", {}, timeout=60)
    assert {k: ln["status"] for k, ln in got.lines.items()} == {
        ("c:0", "check"): "ok", ("c:0", "rows"): "ok", ("c:1", "check"): "crash"}
    assert got.stopped.errno == 28 and got.meta is not None


def test_a_worker_that_could_not_write_is_nobodys_failure(gated, monkeypatch):
    """The disk is full on whichever side and wherever in the run: two versions that agree are not
    called broken for it, and a run that was cut is no pass. A difference found before it stands."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"64-bit": {"GPAP_SHIFT": "32"}})
    full = ("if case['id'] == 'random:1:1' and call == 'mine'{}: "
            "print('OSError: [Errno 28] No space left on device', file=sys.stderr); return 6")
    under = {"behave": full.format(" and os.environ.get('GPAP_SHIFT')")}
    always = {"behave": full.format("")}
    for old, new in ((always, {}), ({}, under)):
        r = gated(old, new, settings=True)
        assert r.exit_code == 2 and "SAME ANSWERS, BUT NOT FINISHED" in r.line
        assert "No space left on device" in r.text and "BROKEN" not in r.text
    with pytest.raises(OSError, match="No space left"):
        gated({}, always)
    with pytest.raises(OSError, match="a full disk?"):
        gated({}, {"at_start": "return 6"})     # its stderr is on that disk too
    under["behave"] = ("value = int(call == 'check' and bool(os.environ.get('GPAP_SHIFT')))\n"
                       + under["behave"])
    r = gated({}, under, settings=True)
    assert r.exit_code == 1 and "DIFFERENT: check; NOT FINISHED" in r.line


def test_only_a_file_that_makes_no_sense_is_the_sides_fault(tmp_path, monkeypatch):
    """No file, or half of one, where the worker said "ok": that call failed. A disk that cannot be
    read says nothing about the side, and ends the step."""
    ln = {"case": "c:0", "call": "check", "status": "ok"}
    (tmp_path / "answers").mkdir()
    assert gate_run._answer(tmp_path, ln)["status"] == "error"
    (tmp_path / "answers" / "c_0.check.npz").write_bytes(b"PK half")
    assert "could not be read" in gate_run._answer(tmp_path, ln)["message"]

    def broken(path):
        raise OSError(5, "Input/output error")
    monkeypatch.setattr(gate_run.np, "load", broken)
    with pytest.raises(OSError, match="Input/output"):
        gate_run._answer(tmp_path, ln)


def test_a_side_that_always_crashes_is_given_up(side, tmp_path):
    """A broken driver or library does not cost one process start for every call there is."""
    s = side("s", "os.kill(os.getpid(), 9)")   # no core dump to wait for
    got = run_side(s, cases(40), tmp_path / "out", {}, timeout=60).lines
    assert len(got) == 80 and {v["status"] for v in got.values()} == {"crash", "not tried"}
    assert len(list((tmp_path / "out").glob("manifest*.json"))) <= gate_run.MAX_CRASHES + 1


def test_a_callers_pins_do_not_reach_a_worker(side, tmp_path, monkeypatch):
    """What the shell pins for one experiment must not decide what both sides answer; where the
    caller's folders and driver libraries are does reach them, and so does the setting under test."""
    monkeypatch.setenv("GPAP_KERNEL", "scalar")
    monkeypatch.setenv("GPAP_MEM_LIMIT", "1G")
    kept = {"GPAP_HOME": str(tmp_path), "GPAP_CUDA_LIB": "/c.so", "GPAP_OPENCL_LIB": "/o.so"}
    for name, value in kept.items():
        monkeypatch.setenv(name, value)
    s = side("s", """
        notes = {k: v for k, v in os.environ.items() if k.startswith(("GPAP_", "PYTHONPATH"))}
    """)
    got = run_side(s, cases(1, ["check"]), tmp_path / "out", {"GPAP_SHIFT": "32"}, timeout=60).lines
    assert got["c:0", "check"]["notes"] == {**kept, "GPAP_SHIFT": "32", "GPAP_LIB": str(s.lib),
                                           "PYTHONPATH": str(s.root)}


def test_the_same_answers_pass_and_one_other_answer_does_not(gated):
    """The whole path, sides to exit code, both ways."""
    good = gated({}, {})
    assert good.exit_code == 0 and good.line.startswith("gate: SAME ANSWERS  old -> new")
    assert "random 2/2 seed 1" in good.line and "Fake GPU" in good.line


def test_a_difference_fails_and_names_its_call(gated):
    """One call that differs in one case is the verdict of the whole run."""
    bad = gated({}, {"behave": "value = int(call == 'probe2' and case['id'] == 'random:1:1')"})
    assert bad.exit_code == 1 and "DIFFERENT: probe2" in bad.line and "random 1/2" in bad.line
    assert "random:1:1" in bad.text and "implied[0]: 0 before, 1 now" in bad.text


def test_nothing_compared_is_never_a_pass(gated):
    """Every call refused for want of memory on both sides, or no case at all, is exit 2."""
    memory = {"behave": "status, code = 'refused', 6"}
    r = gated(memory, memory)
    assert r.exit_code == 2 and "NOTHING COMPARED" in r.line
    r = gated({}, {}, random_n=0)
    assert r.exit_code == 2 and "NOTHING COMPARED" in r.line


def test_an_old_side_that_answered_nothing_is_no_comparison(gated, monkeypatch):
    """The new side agreeing with itself under a setting, or with the reference, says nothing about
    the old one."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"64-bit": {"GPAP_SHIFT": "32"}})
    r = gated({"behave": "status, code = 'refused', 6"}, {}, settings=True)
    assert r.exit_code == 2 and "NOTHING COMPARED" in r.line and "SAME ANSWERS" not in r.line


def test_a_case_nobody_compared_is_counted_out(gated):
    """One formula of two did not fit at all: the headline says so and the status is not a pass.
    Where a case lost only some of its calls, the line counts the calls."""
    big = {"behave": "if case['id'] == 'random:1:1': status, code = 'refused', 6"}
    r = gated(big, big)
    assert r.exit_code == 2 and "1 CASE NOT COMPARED" in r.line and "random 1/2" in r.line
    part = {"behave": "if case['id'] == 'random:1:1' and call != 'check': "
                      "status, code = 'refused', 6"}
    r = gated(part, part)
    assert r.exit_code == 0 and "random 1/2" in r.line and "calls 13/24" in r.line


def test_a_call_compared_on_no_case_is_no_pass(gated, monkeypatch):
    """Every case shares some answer and one kind of call has none: the run says nothing about that
    call, names it, and does not pass. Why the old side has no answer is said too."""
    part = {"behave": "if call == 'rows': status, code, message = 'refused', 6, 'no 9 GB here'"}
    r = gated(part, part)
    assert r.exit_code == 2 and "NEVER COMPARED: rows" in r.line and "calls 22/24" in r.line
    r = gated(part, {})
    assert r.exit_code == 2 and "NEVER COMPARED: rows" in r.line
    assert "the old side" in r.text and "no 9 GB here" in r.text
    monkeypatch.setattr(gate_run, "SETTINGS", {"64-bit": {"GPAP_SHIFT": "32"}})
    r = gated(None, part, settings=True)
    assert r.exit_code == 2 and "NO ERROR FOUND, BUT NEVER COMPARED: rows" in r.line


def test_a_call_the_old_version_does_not_have_is_named(gated):
    """A change that adds a call to the gate has nothing to compare it with. That is said, and does
    not keep the change from passing."""
    r = gated({"behave": "if call == 'update': status = 'unknown'"}, {})
    assert r.exit_code == 0 and "SAME ANSWERS" in r.line and "(new here: update)" in r.line


def test_a_set_without_its_files_does_not_start(gated, monkeypatch):
    """Formulas that were never fetched are no silent gap in a pass."""
    monkeypatch.setattr(gate_run.formulas, "locate", lambda e: None)
    with pytest.raises(gate_run.NothingToCompare, match="--fetch"):
        gated({}, {}, which="quick")


def test_a_refusal_without_a_known_reason_is_broken(gated):
    """Two versions that both refuse a call no rule excuses have proved nothing: a missing kernel
    must not pass because it was missing before."""
    kernel = {"behave": "if call == 'vivify': status, code = 'refused', 5"}
    r = gated(kernel, kernel)
    assert r.exit_code == 1 and "BROKEN" in r.line and "vivify" in r.text


def test_vivification_may_be_refused_where_the_root_conflicts(gated):
    """gpap.h names the one formula it refuses to vivify on."""
    excused = {"behave": "if call == 'vivify': "
                         "status, code, notes = 'refused', 5, {'root_conflict': True}"}
    assert gated(excused, excused).exit_code == 0


def test_a_setting_never_moves_an_answer(gated, monkeypatch):
    """A setting that may change only speed changes an answer: the run fails whatever the old
    version does there, and the report says what that is, with nothing concluded from it."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"64-bit": {"GPAP_SHIFT": "32"}})
    under = "if os.environ.get('GPAP_SHIFT') and call == 'mine': "
    new = {"behave": under + "value = 1"}
    for old, said in (("pass", "another answer: implied[0]: 0 before, 1 now"),
                      ("value = 1", "this same answer"), ("value = 5", "another answer"),
                      ("os.kill(os.getpid(), 9)", "crash: the worker was killed by SIGKILL"),
                      ("status, code, message = 'refused', 6, 'no 9 GB'", "refused: no 9 GB")):
        r = gated({"behave": under + old}, new, settings=True)
        assert r.exit_code == 1 and "DIFFERENT: mine" in r.line
        assert "mine under 64-bit\n    implied[0]: 0 by default, 1 under the setting" in r.text
        assert f"the old version there: {said}" in r.text
    r = gated({"at_start": "if os.environ.get('GPAP_SHIFT'): return 4"}, new, settings=True)
    assert r.exit_code == 1 and "the old version there: no device" in r.text


def test_the_old_side_is_asked_what_no_longer_fits(gated, monkeypatch):
    """Under a memory limit a call may fit in neither version: it is counted, and is no difference.
    One that fitted before and does not now is the regression the setting is there to show."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"small-memory": {"GPAP_MEM_LIMIT": "1M"}})
    limited = "status, code = ('refused', 6) if os.environ.get('GPAP_MEM_LIMIT'){} else ('ok', 0)"
    rows, every = ({"behave": limited.format(x)} for x in (" and call == 'rows'", ""))
    r = gated(rows, rows, settings=True)
    assert r.exit_code == 0 and "settings 1/1 (small-memory: 2 calls not taken)" in r.line
    r = gated(every, every, settings=True)
    assert r.exit_code == 0 and "settings 0/1" in r.line
    r = gated({}, rows, settings=True)
    assert r.exit_code == 1 and "DIFFERENT: rows" in r.line and "settings 0/1" in r.line
    assert "answered before, and the device could not take it now" in r.text
    monkeypatch.setitem(gate_run.SETTINGS, "no-queue", {"GPAP_QUEUE": "0"})
    r = gated(None, rows, settings=True)
    assert r.exit_code == 2 and "BUT NEVER COMPARED: rows under small-memory  " in r.line


def test_a_lost_kernel_is_not_the_devices(gated, monkeypatch):
    """The new version refuses a call because its device has the scalar kernel alone, it says. The
    old one answers it on that device, so the kernel was lost, not missing."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"opencl": {"GPAP_BACKEND": "opencl"}})
    lost = {"behave": """
        if os.environ['GPAP_BACKEND'] == 'opencl' and call == 'update':
            status, code, notes = 'refused', 5, {'scalar_only': True}
    """}
    r = gated({}, lost, settings=True)
    assert r.exit_code == 1 and "DIFFERENT: update" in r.line
    r = gated(lost, lost, settings=True)
    assert r.exit_code == 0 and "opencl: 2 calls not taken" in r.line


def test_a_setting_is_judged_where_the_default_refused(gated, monkeypatch):
    """The default refuses vivification by rule here. A setting that crashes there, or answers, is
    a failure and not a call without a counterpart."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"64-bit": {"GPAP_SHIFT": "32"}})
    for then in ("os.kill(os.getpid(), 9)", "status = 'ok'"):
        b = {"behave": f"""
            if call == 'vivify':
                status, code, notes = 'refused', 5, {{'root_conflict': True}}
                if os.environ.get('GPAP_SHIFT'): {then}
        """}
        r = gated(b, b, settings=True)
        assert r.exit_code == 1 and "vivify under 64-bit" in r.text


def test_a_setting_that_cannot_start_keeps_the_report(gated, monkeypatch):
    """The default run already found a difference: a setting whose worker dies at once is one more
    failure, and does not throw the first away."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"64-bit": {"GPAP_SHIFT": "32"}})
    dies = {"behave": "value = int(call == 'mine')", "at_start":
            "if os.environ.get('GPAP_SHIFT'): os.kill(os.getpid(), 9)"}
    r = gated({}, dies, settings=True)
    assert r.exit_code == 1 and "DIFFERENT: mine" in r.line and "64-bit" in r.text
    assert "--only every case" not in r.text, "the replay command must be one that can be typed"


def test_a_setting_without_its_device_is_named_not_passed(gated, monkeypatch):
    """No OpenCL here: the line counts the setting as not run and says why."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"opencl": {"GPAP_BACKEND": "opencl"}})
    no = {"at_start": "if os.environ['GPAP_BACKEND'] == 'opencl': return 4"}
    for old in (no, None):
        r = gated(old, no, settings=True, oracle=old is None)
        assert "settings 0/1 (opencl: no device)" in r.line
        assert r.exit_code == (0 if old else 1), "alone, the fake answers are wrong"
    r = gated({}, no, settings=True)
    assert r.exit_code == 1 and "no device, and the old version finds one" in r.text
    r = gated({"at_start": "if os.environ['GPAP_BACKEND'] == 'opencl': os.kill(os.getpid(), 9)"},
              no, settings=True)
    assert r.exit_code == 1 and "the old version does not start" in r.text


#: A side whose worker finds no device once `gone` exists; `lose` makes it so and dies.
GONE = "if Path(sys.argv[1]).exists() and os.path.exists({!r}): print('no device', file=sys.stderr); return 4"
LOSE = "open({!r}, 'w').close(); os.kill(os.getpid(), 9)"


def test_a_crash_outlives_the_device_it_took(gated, tmp_path, monkeypatch):
    """A crash can take the GPU with it, and the worker started next finds none. What was found
    before stays found: neither the crash nor a wrong answer turns into a setting that did not
    run."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"64-bit": {"GPAP_SHIFT": "32"},
                                               "no-queue": {"GPAP_QUEUE": "0"}})
    gone = str(tmp_path / "gone")
    r = gated({}, {"at_start": GONE.format(gone), "behave": f"""
        if os.environ.get('GPAP_SHIFT'):
            value = 1
            if call == 'probe2': {LOSE.format(gone)}
    """}, settings=True)
    assert r.exit_code == 1 and "BROKEN" in r.line and "DIFFERENT: check" in r.line
    assert "SIGKILL" in r.text and "probe2 under 64-bit" in r.text
    assert "no device" in r.text and "settings 0/2" in r.line


def test_a_crash_that_took_the_device_is_a_verdict(gated, tmp_path):
    """The same in the default run, where no device at the start is no verdict at all: here the new
    side crashed first, on a machine the old side then finds without a device too."""
    gone = str(tmp_path / "gone")
    dies = {"at_start": GONE.format(gone),
            "behave": f"if call == 'probe2': {LOSE.format(gone)}"}
    r = gated({"at_start": GONE.format(gone)}, dies)
    assert r.exit_code == 1 and "BROKEN" in r.line and "SIGKILL" in r.text
    assert "the old side did not run" in r.text and "SAME" not in r.line


def test_a_device_that_was_there_is_not_a_missing_one(gated, monkeypatch):
    """Only a backend this run has not used may have no device. The default run's, or one an earlier
    setting ran on, had one: a setting that finds none is a failure."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"64-bit": {"GPAP_SHIFT": "32"}})
    no = "if os.environ.get({!r}): print('no device', file=sys.stderr); return 4"
    r = gated({}, {"at_start": no.format("GPAP_SHIFT")}, settings=True)
    assert r.exit_code == 1 and "BROKEN" in r.line
    monkeypatch.setattr(gate_run, "SETTINGS", {
        "opencl": {"GPAP_BACKEND": "opencl"},
        "opencl-pieces": {"GPAP_BACKEND": "opencl", "GPAP_OPENCL_MAX_BUFFER": "1"}})
    r = gated({}, {"at_start": no.format("GPAP_OPENCL_MAX_BUFFER")}, settings=True)
    assert r.exit_code == 1 and "under opencl-pieces: the device this run has used is gone" in r.text
    assert "settings 1/2" in r.line and "under opencl:" not in r.text


def test_calls_nobody_tried_are_counted_not_listed(gated):
    """After too many crashes the rest of the calls are given up. They are no failures of their
    own: the headline counts the cases that did fail, and the report has one line for the rest."""
    r = gated({}, {"behave": "os.kill(os.getpid(), 9)"}, random_n=4)
    assert r.exit_code == 1 and "BROKEN: 1 case (3 not tried)" in r.line
    assert r.text.count("BROKEN  random") == gate_run.MAX_CRASHES + 1
    left = len(r.verdicts) - gate_run.MAX_CRASHES - 1
    assert f"BROKEN  {left} calls: not tried: 9 workers were lost before it" in r.text
    r = gated({"behave": "os.kill(os.getpid(), 9)"}, {}, random_n=4)
    assert f"BROKEN  {left} calls: the old side: not tried: " in r.text


def test_a_setting_that_changed_nothing_did_not_run(gated, monkeypatch):
    """The setting asks for 64-bit words and the engine reports others: a variable it no longer
    reads leaves the setting a second default run, which must not count as one that passed."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"64-bit": {"GPAP_SHIFT": "32"}})
    r = gated({}, {"behave": "notes = {'shift': 21}"}, settings=True)
    assert r.exit_code == 1 and "no effect" in r.text and "settings 0/1" in r.line
    r = gated({}, {"behave": "notes = {'shift': 32}"}, settings=True)
    assert r.exit_code == 0 and "settings 1/1" in r.line
    monkeypatch.setattr(gate_run, "SETTINGS", {"no-queue": {"GPAP_QUEUE": "0"}})
    r = gated({}, {"behave": "features = {'queued_launches': 5}"}, settings=True)
    assert r.exit_code == 1 and "no effect" in r.text and "settings 0/1" in r.line
    monkeypatch.setattr(gate_run, "SETTINGS", {"opencl": {"GPAP_BACKEND": "opencl"}})
    r = gated({}, {"at_start": "os.environ['GPAP_BACKEND'] = 'cuda'"}, settings=True)
    assert r.exit_code == 1 and "no effect" in r.text and "settings 0/1" in r.line


def test_what_a_call_says_of_itself_is_read_on_every_formula(gated):
    """`update` holds its engine to a fresh one and `marks` to what it found with every clause, and
    each answers whether they agree. Both sides say that they do not, on a real formula: the same
    answer twice, and wrong."""
    def says(fresh=(True, True, True), **no):
        marks = {k: no.get(k, True) for k in ("enough", "placed", "handed")}
        return {"behave": f"""
            if call == 'update': more = {{'fresh': np.array({list(fresh)})}}
            if call == 'marks': more = {{k: np.bool_(v) for k, v in {marks}.items()}}
        """}

    def go(old, new):
        return gated(old, new, only="repo:10.sk_1_46", oracle=True)

    for name in ("enough", "placed", "handed"):
        bad = says(**{name: False})
        r = go(bad, bad)
        assert r.exit_code == 1 and "WRONG: 1 case" in r.line and "marks: " in r.text
    bad = says(fresh=(True, False, False))
    for old in (bad, None):
        r = go(old, bad)
        assert r.exit_code == 1 and "WRONG: 1 case" in r.line and "step 2" in r.text
    assert go(says(), says()).exit_code == 0


def test_the_line_says_what_was_asked_for(gated, monkeypatch):
    """A share of a split run, a run without settings or on one case reads like a whole gate
    otherwise."""
    monkeypatch.setattr(gate_run, "SETTINGS", {"64-bit": {"GPAP_SHIFT": "32"}})
    said = {(): "no formulas, no settings, no reference", ("settings",): "no formulas, no reference",
            ("shard",): "no formulas, share 1/2, no settings, no reference",
            ("only",): "one case, no settings, no reference"}
    values = {"settings": True, "shard": (1, 2), "only": "random:3:4"}
    for given, words in said.items():
        r = gated({}, {}, **{k: values[k] for k in given})
        assert r.line.split("  ")[2] == words
    assert gate_run.scope(Options(), "cuda") == "quick"


def test_a_change_of_the_gate_is_named(gated, side, monkeypatch):
    """The side that judges is the new one's own: a call dropped there, or a looser rule, passes."""
    from dataclasses import replace
    old, new = side("old_gate"), replace(side("new_gate"), gate="another")
    for head, said in ((new, True), (replace(new, gate=old.gate), False)):
        monkeypatch.setattr(gate_run, "prepare", lambda spec, repo: old if spec else head)  # noqa: B023
        r = gate(Options(base="v1", which="none", random_n=2, settings=False, oracle=False))
        assert r.exit_code == 0 and ("(gate changed)" in r.line) == said


def test_a_refusal_is_a_rules_only_where_gpap_h_has_the_rule(gated):
    """The formula's units conflict, and gpap.h refuses to vivify there and nothing else. Any other
    call that says so has lost its answer, in both versions perhaps."""
    no = "if case['id'] == 'random:1:1' and call == {!r}: " \
         "status, code, notes = 'refused', 5, {{'root_conflict': True}}"
    for call, code in (("vivify", 0), ("check", 1), ("mine", 1)):
        b = {"behave": no.format(call)}
        r = gated(b, b)
        assert r.exit_code == code and ("BROKEN" in r.line) == bool(code), call


def test_a_call_that_went_is_named(gated):
    """A new call gives an answer a new form, and the old name goes: both are in the line, and
    neither keeps the change from passing."""
    r = gated({"behave": "if call == 'update': status = 'unknown'", "calls": ["check", "live"]},
              {"calls": ["check", "update"]})
    assert r.exit_code == 0 and "(new here: update)  (gone here: live)" in r.line


def test_the_default_old_side_is_the_new_sides_own(gated, monkeypatch):
    """`--head work` with no --base: where that branch left main, not where the checkout did."""
    asked = []
    monkeypatch.setattr(gate_run, "default_base", lambda repo, head: asked.append(head) or "old")
    monkeypatch.setattr(gate_run, "checkout", lambda: "here")
    made = gated({}, {})                        # the fixture's `prepare` is in place after it
    monkeypatch.setattr(gate_run, "prepare", lambda spec, repo: made.base if spec == "old"
                        else made.head)
    gate(Options(head="work", which="none", random_n=1, settings=False, oracle=False))
    assert asked == ["work"]


def test_a_version_held_to_itself_is_no_pass(gated, side, monkeypatch):
    """Both names were given and mean the same sources: the run goes on, to show that the gate is
    quiet, and its status is not that of two versions that agree."""
    one = side("one")
    monkeypatch.setattr(gate_run, "prepare", lambda spec, repo: one)
    r = gate(Options(base="v1", head="v1", which="none", random_n=2, settings=False, oracle=False))
    assert r.exit_code == 2 and "BOTH SIDES ARE THE SAME SOURCES" in r.line
    assert "calls 24/24" in r.line


def test_a_feature_that_never_ran_is_a_warning(gated):
    """A gate whose fixpoints never folded says so: its pass is no evidence about folding."""
    r = gated({}, {"behave": "features = {'folds': 0, 'mined': 3}"})
    assert r.exit_code == 0
    assert any("folds" in w for w in r.warnings) and not any("mined" in w for w in r.warnings)
    assert any("shortened" in w for w in r.warnings), "never reported is never seen"
    assert "warning: no folds in the whole run" in r.text


def test_a_search_that_was_cut_is_a_warning(gated):
    """On a large formula a search stops after a number of probes. The answers are compared up to
    there, and the report says that nothing after it was."""
    cut = {"behave": "features = {'cut_searches': int(call == 'probe1')}"}
    r = gated({}, cut)
    assert r.exit_code == 0 and "warning: 2 searches were cut at a fixed number" in r.text
    assert "warning: 1 search was cut at" in gated({}, cut, only="random:7:1").text
    assert "cut at a fixed number" not in gated({}, {}).text


def test_without_a_gpu_there_is_no_verdict(gated):
    """A hidden or missing GPU is exit 2 with the reason, not an empty pass."""
    with pytest.raises(gate_run.NoDevice, match="no device here"):
        gated({}, {"no_device": True})


def test_alone_a_version_is_not_called_the_same(gated):
    """With no old side the line says what was checked and claims no comparison."""
    r = gated(None, {}, oracle=False)
    assert r.exit_code == 2 and "NOTHING COMPARED" in r.line and "new alone" in r.line
    r = gated(None, {"behave": "value = 7"}, oracle=True)
    assert r.exit_code == 1 and "WRONG" in r.line


def test_the_replay_command_replays_this_comparison(gated):
    """What the report tells to type names the sides and the backend it ran, and the line's seed is
    the case's own."""
    r = gated({}, {"behave": "value = 1"}, only="random:7:1", backend="cuda")
    assert "gpap gate --base old --backend cuda --only random:7:1" in r.text
    assert "seed" not in r.line


def test_what_it_tells_to_type_works_where_it_is_read(gated, monkeypatch):
    """In a checkout the installed command does not belong to, the gate runs as a module, and
    `gpap gate` is refused there: a command it prints starts as this one did."""
    monkeypatch.setattr("sys.argv", ["/somewhere/gpap/cli.py", "gate"])
    r = gated({}, {"behave": "value = 1"})
    assert "replay: python -m gpap.cli gate --base old" in r.text
    monkeypatch.setattr(gate_run.formulas, "locate", lambda e: None)
    with pytest.raises(gate_run.NothingToCompare, match="python -m gpap.cli gate --fetch"):
        gated({}, {}, which="quick")
    monkeypatch.setattr("sys.argv", ["/usr/bin/gpap", "gate"])
    with pytest.raises(gate_run.NothingToCompare, match="`gpap gate --fetch --set quick`"):
        gated({}, {}, which="quick")
    wide = next(e for e in gate_run.formulas.entries("wide") if e.set == "wide")
    with pytest.raises(gate_run.NothingToCompare, match=f"--fetch --only {wide.id}` gets it") as e:
        gated({}, {}, only=wide.id)
    assert "--set none" not in str(e.value), "that is no way to run this case"


def test_a_command_it_prints_can_be_typed():
    """A version can be a folder, or a git name, with a space in it."""
    import shlex
    said = gate_run._replay(Options(base="main@{1 day ago}", head="a b"), "opencl")
    assert shlex.split(said)[-6:] == ["--base", "main@{1 day ago}", "--head", "a b", "--backend",
                                      "opencl"]
    assert gate_run._replay(Options(no_base=True), "cuda").endswith("gate --no-base")
    # A call that was given longer needs it again; the usual time is not worth typing.
    assert gate_run._replay(Options(timeout=3000.0), "cuda").endswith("gate --timeout 3000")


def test_alone_nothing_is_run_that_nothing_could_check(gated, monkeypatch):
    """With no old side a formula is held to the settings, and those run up to a size. The larger
    ones are left out and counted, so that the default set can pass; so is the encoders' call."""
    def left(**kw):
        return {p.id for p in choose(Options(random_n=0, **kw))[0] if p.entry is not None}
    every = {e.id: e for e in gate_run.formulas.entries("quick")}
    small = {i for i, e in every.items() if e.clauses <= gate_run.SETTING_CLAUSES}
    assert left() == set(every) and left(no_base=True) == small < set(every)
    assert left(no_base=True, settings=False) == set()
    assert left(no_base=True, only="repo:div") == {"repo:div"}, "asked for by name"
    few = [e for e in every.values() if e.id in ("repo:10.sk_1_46", "repo:div")]
    monkeypatch.setattr(gate_run.formulas, "entries", lambda which: few)
    monkeypatch.setattr(gate_run, "SETTINGS", {"64-bit": {"GPAP_SHIFT": "32"}})
    r = gated(None, {}, which="quick", random_n=0, settings=True)
    assert r.exit_code == 0 and "formulas 1/1" in r.line
    assert any("1 formula" in w and "left out" in w for w in r.warnings)


def test_a_gate_typed_in_another_checkout_is_refused(tmp_path, monkeypatch):
    """An installed command tests the checkout it was installed from. Typed in another checkout of
    gpap, a worktree say, it would pass a change it never saw."""
    other = tmp_path / "worktree"
    (other / "gpap").mkdir(parents=True)
    (other / "gpap" / "__init__.py").write_text("")
    (other / ".git").write_text("gitdir: elsewhere\n")
    (other / "docs").mkdir()
    for at in (other, other / "docs"):
        monkeypatch.chdir(at)
        with pytest.raises(gate_run.NothingToCompare, match="python -m gpap.cli gate") as e:
            gate(Options(which="none", random_n=0))
        assert str(other) in str(e.value)
    elsewhere = tmp_path / "paper"
    (elsewhere / ".git").mkdir(parents=True)
    monkeypatch.chdir(elsewhere)
    assert gate_run.checkout() == gate_run.paths.repo_root(), "no gpap here to be mistaken for"


def test_a_running_gates_folder_is_not_cleared(tmp_path, monkeypatch):
    """Later runs make room by removing old reports, never the folder a gate still writes to; one
    that ended is an old report like any other."""
    monkeypatch.setenv("GPAP_HOME", str(tmp_path))
    first, held = gate_run._run_folder(None)
    later = [gate_run._run_folder(None)[0] for _ in range(gate_run.KEPT_RUNS + 2)]
    assert len({first, *later}) == len(later) + 1, "two gates started in one second share nothing"
    assert first.is_dir() and not later[0].exists() and later[-1].is_dir()
    del held
    gate_run._run_folder(None)
    assert not first.exists()


def test_a_gate_keeps_its_own_folder_to_the_end(gated, monkeypatch):
    """The same through a whole run: enough others start in the middle of it to clear the old ones,
    and its inputs are there when its report is written."""
    real, others = gate_run.run_side, []

    def crowded(*a, **k):
        others.extend(gate_run._run_folder(None)[0] for _ in range(gate_run.KEPT_RUNS + 2))
        return real(*a, **k)
    monkeypatch.setattr(gate_run, "run_side", crowded)
    r = gated({}, {})
    assert r.exit_code == 0 and not others[0].exists()
    assert (r.folder / "inputs").is_dir() and (r.folder / "report.txt").is_file()


def test_a_folder_of_the_callers_own(gated, tmp_path):
    """Shares of one run each keep their report where the caller says. A folder with an earlier run
    in it is refused: its answers would be read as this one's."""
    old, new = {}, {"behave": "value = int(call == 'mine')"}
    r = gated(old, old, out=str(tmp_path / "share1"))
    assert r.exit_code == 0 and (tmp_path / "share1" / "report.txt").is_file()
    with pytest.raises(ValueError, match="not empty"):
        gated(old, new, out=str(tmp_path / "share1"))


def test_a_full_disk_does_not_take_the_verdict(gated, monkeypatch):
    """The report cannot be written, or a setting cannot: what was found is still returned."""
    real = gate_run.Path.write_text

    def full(self, *a, **k):
        if self.name == "report.txt" or "new-64-bit" in str(self):
            raise OSError(28, "No space left on device")
        return real(self, *a, **k)
    monkeypatch.setattr(gate_run.Path, "write_text", full)
    monkeypatch.setattr(gate_run, "SETTINGS", {"64-bit": {"GPAP_SHIFT": "32"}})
    r = gated({}, {"behave": "value = int(call == 'mine')"}, settings=True)
    assert r.exit_code == 1 and "DIFFERENT: mine" in r.line and "No space left" in r.text
    r = gated({}, {})
    assert r.exit_code == 0 and any("No space left" in w for w in r.warnings)


def test_what_is_not_made_is_said_with_its_reason(gated, monkeypatch):
    """A call leaves a run for the formula's size, for the backend or for a setting. The report says
    which, on how many cases and why, and the last line names a call that no case had."""
    monkeypatch.setattr("gpap.gate.cases.LIST_CLAUSES", 100)
    monkeypatch.setattr(gate_run, "SETTINGS", {k: gate_run.SETTINGS[k] for k in (
        "64-bit", "no-queue", "no-restore")})
    r = gated({}, {"behave": "notes = {'shift': 32}"}, settings=True)
    assert "not made on 2 cases: mine: over 100 clauses" in r.text
    assert "not made under no-queue, no-restore: vivify, vivify_prefix, marks, update: refused there" in r.text
    assert "mine (over 100 clauses)" in r.line
    monkeypatch.setattr(gate_run, "SETTING_CLAUSES", 100)
    r = gated({}, {}, settings=True)
    assert "2 cases over 100 clauses ran under the default setting alone" in r.text
    assert "settings 0/3 (64-bit: no case small enough; " in r.line and r.exit_code == 0


def test_a_backend_without_the_sampler_says_so(gated, monkeypatch):
    """On OpenCL nothing samples, so a pass there says nothing about the sampler: the line names the
    call and the backend, wherever the backend was asked for, and so does the replay command."""
    r = gated({}, {}, only="repo:10.sk_1_46")
    assert "not made" in r.line and "sample" not in r.line, "a formula known to have a model"
    monkeypatch.setenv("GPAP_BACKEND", "opencl")
    r = gated({}, {"behave": "value = int(call == 'mine')"}, only="repo:10.sk_1_46")
    assert "sample (not on opencl)" in r.line and "on opencl" in r.line.split("  ")[2]
    assert "--backend opencl" in r.text


def test_every_kind_of_gate_is_in_a_kept_circuit():
    """The encoders' code is one branch a kind of gate. The circuits a run replays hold them all,
    with two inputs and with three where a kind takes any number, and latches of both resets."""
    from gpap.circuits.aiger import read_aiger
    from gpap.circuits.bench import parse_bench
    kept = {p.id: p for p in choose(Options(which="none", random_n=0))[0]}
    _, _, dffs, gates = parse_bench(kept["saved:every-gate"].saved)
    sizes = {}
    for op, ins in gates.values():
        sizes.setdefault(op, set()).add(len(ins))
    assert sizes == {**dict.fromkeys(("NOT", "BUFF", "BUF"), {1}),
                     **dict.fromkeys(("AND", "NAND", "OR", "NOR", "XOR", "XNOR"), {2, 3})}
    fed = {gates[d][0] if d in gates else "DFF" if d in dffs else "INPUT" for d in dffs.values()}
    assert fed == {"INPUT", "DFF", "XNOR", "NOT"}
    aig = read_aiger(str(kept["saved:every-latch"].saved))
    assert {r for _, _, r in aig.latches} == {0, 1} and any(n & 1 for _, n, _ in aig.latches)
    assert any(x in (0, 1) for _, *ins in aig.ands for x in ins)


@pytest.mark.parametrize("op", ["NOT", "BUFF", "BUF", "AND", "NAND", "OR", "NOR", "XOR", "XNOR"])
def test_a_gate_encoded_one_clause_short_shows(tmp_path, monkeypatch, op):
    """What the kept circuit is for: an encoder that loses a clause of any one kind of gate gives
    another answer to `encode`."""
    from gpap.circuits.bench import CnfBuilder
    from gpap.gate import worker
    from gpap.gate.compare import diff_arrays
    pick, = [p for p in choose(Options(which="none", random_n=0))[0] if p.id == "saved:every-gate"]
    case = gate_run.write(pick, tmp_path)
    assert "encode" in case.calls and case.answer == "sat"
    right = worker.encode(worker.Context(case))
    whole = CnfBuilder.tseitin

    def short(self, kind, o, ins):
        whole(self, kind, o, ins)
        if kind == op:
            self.clauses.pop()
    monkeypatch.setattr(CnfBuilder, "tseitin", short)
    assert diff_arrays(right, worker.encode(worker.Context(case)))


#: Slips in the circuit code, each planted alone: (module, what is there, what is put instead).
SLIPS = [
    ("bench", "return all(vals)", "return any(vals)"),
    ("bench", "return not all(vals)", "return all(vals)"),
    ("bench", "return any(vals)", "return all(vals)"),
    ("bench", "return not any(vals)", "return any(vals)"),
    ("bench", "return not vals[0]", "return vals[0]"),
    ("bench", "return vals[0]", "return not vals[0]"),
    ("bench", "r ^= bool(v)", "r |= bool(v)"),
    ("bench", 'return r if op == "XOR" else not r', "return r"),
    ("bench", 'return r if op == "XOR" else not r', "return not r"),
    ("bench", 'if op == "OR":\n        return any(vals)', 'if op == "OR":\n        return sum(vals) % 2'),
    ("bench", 'if op == "OR":\n        return any(vals)', 'if op == "OR":\n        return any(vals[:2])'),
    ("bench", "return all(vals)", "return all(vals[:2])"),
    ("bench", "return not all(vals)", "return not all(vals[:2])"),
    ("bench", "return not any(vals)", "return not sum(vals) % 2"),
    ("bench", "for v in vals:", "for v in vals[:2]:"),
    ("bench", 'return r if op == "XOR" else not r', 'return r if op == "XOR" else len(set(vals)) == 1'),
    ("bench", "vals[inp] = in_seq[t][inp]", "vals[inp] = in_seq[0][inp]"),
    ("bench", "state = {d: False for d in dffs}", "state = {d: True for d in dffs}"),
    ("bench", "state = {d: ev(din) for d, din in dffs.items()}", "pass"),
    ("bench", "    for t in range(T):\n        vals", "    for t in range(1, T):\n        vals"),
    ("bench", "v = false_var if t == 0", "v = -false_var if t == 0"),
    ("aig2cnf", "state = {cur >> 1: bool(r) for", "state = {cur >> 1: False for"),
    ("aig2cnf", "state = {cur >> 1: bool(r) for", "state = {cur >> 1: True for"),
    ("aig2cnf", "state = {cur >> 1: ev(nxt) for cur, nxt, _r in aig.latches}", "pass"),
    ("aig2cnf", "state = {cur >> 1: ev(nxt)", "state = state if not t else {cur >> 1: ev(nxt)"),
    ("aig2cnf", "    for t in range(T):\n        values", "    for t in range(1, T):\n        values"),
    ("aig2cnf", "values[r0 >> 1] ^ bool(r0 & 1)", "values[r0 >> 1]"),
    ("aig2cnf", "values[r1 >> 1] ^ bool(r1 & 1)", "values[r1 >> 1]"),
    ("aig2cnf", "return values[v] ^ bool(lit & 1)", "return values[v]"),
    ("aig2cnf", "values = {0: False}", "values = {0: True}"),
    ("aig2cnf", "= in_seq[t][k]", "= in_seq[0][k]"),
    ("aig2cnf", "= in_seq[t][k]", "= in_seq[t][-1 - k]"),
    ("aig2cnf", "and (values[r1 >> 1]", "or (values[r1 >> 1]"),
    ("aig2cnf", "-false_var if r else false_var", "false_var"),
    ("aig2cnf", "b.add(y, -a, -c)", "pass"),
    ("aiger", "_latch_reset(f[0], f[2:], path)", "0"),
    ("aiger", "_latch_reset(cur, f[1:], path)", "0"),
]


@pytest.fixture(scope="module")
def encoded(tmp_path_factory):
    """What `encode` answers on every kept circuit."""
    from gpap.gate import worker
    folder = tmp_path_factory.mktemp("circuits")
    picks = [p for p in choose(Options(which="none", random_n=0))[0]
             if p.saved.suffix in gate_run.CIRCUITS]
    kept = [gate_run.write(p, folder) for p in picks]
    return [(c, worker.encode(worker.Context(c))) for c in kept]


@pytest.mark.parametrize("module, right, wrong", SLIPS)
def test_a_slip_in_the_circuit_code_shows(encoded, monkeypatch, module, right, wrong):
    """The CNF of a circuit pins its outputs to simulated values, so a mistake in the simulation or
    in a reader is as bad as one in a clause: some kept circuit answers `encode` otherwise."""
    import importlib
    import sys
    import types
    from gpap.gate import worker
    from gpap.gate.compare import diff_arrays
    real = importlib.import_module(f"gpap.circuits.{module}")
    source = open(real.__file__).read()
    assert right in source, "the code moved: plant the slip where it is now"
    planted = types.ModuleType(real.__name__)
    planted.__file__ = real.__file__
    monkeypatch.setitem(sys.modules, real.__name__, planted)
    exec(compile(source.replace(right, wrong, 1), real.__file__, "exec"), planted.__dict__)
    assert any(diff_arrays(was, worker.encode(worker.Context(c))) for c, was in encoded)


def test_a_circuit_without_latches_is_asked_for_two_cycles(tmp_path):
    """Its copies would be independent, so the encoder makes one whatever it is asked. Asked for one
    it could forget that unseen; the listed clause count is the single copy's."""
    div, = [e for e in gate_run.formulas.entries("quick") if e.name.endswith("div.aig")]
    assert div.cycles > 1
    assert gate_run.write(gate_run.Pick(div.id, entry=div), tmp_path).clauses == div.clauses


def test_the_shares_of_a_split_run_are_the_whole(no_saved):
    """Splitting a large set over machines loses no case and repeats none."""
    ids = [p.id for i in (1, 2, 3)
           for p in choose(Options(which="none", random_n=8, shard=(i, 3)))[0]]
    assert sorted(ids) == [f"random:1:{i}" for i in range(8)]


def test_one_case_can_be_asked_for_by_name():
    """The command the report prints replays that case and no other, whatever the default count."""
    only, _ = choose(Options(which="none", random_n=5, only="random:7:123"))
    assert [p.id for p in only] == ["random:7:123"]
    with pytest.raises(ValueError, match="nope"):
        choose(Options(which="quick", only="nope"))
