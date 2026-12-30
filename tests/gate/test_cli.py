"""`gpap gate` as it is typed: what its flags become, its exit status, and one whole run on the
backend the suite runs on."""
import os
import subprocess
import sys

import pytest

from gpap import cli
from gpap.gate import formulas
from gpap.gate import run as gate_run
from tests.conftest import REPO_ROOT


@pytest.fixture
def seen(monkeypatch):
    """Record the options a command line becomes, and answer with a fixed exit status."""
    got = []

    class Report:
        text, line, exit_code, folder = "the report", "the line", 0, "somewhere"

    def fake(opts, say=None):
        got.append(opts)
        return Report

    monkeypatch.setattr(gate_run, "gate", fake)
    return got, Report


def call(*argv):
    with pytest.raises(SystemExit) as e:
        cli.main(["gate", *argv])
    return e.value.code


def test_the_flags_reach_the_run(seen):
    """Every option of the command is one of the run's."""
    got, _ = seen
    assert call() == 0
    assert call("--base", "v1", "--head", "x", "--set", "wide", "--random", "7", "--seed", "3",
                "--only", "random:3:1", "--no-settings", "--backend", "opencl", "--timeout", "5",
                "--shard", "2/8", "--out", "f") == 0
    plain, full = got
    assert plain == gate_run.Options()
    assert full == gate_run.Options(base="v1", head="x", which="wide", random_n=7, seed=3,
                                    only="random:3:1", settings=False, backend="opencl",
                                    timeout=5.0, shard=(2, 8), out="f")
    assert call("--no-base") == 0 and got[-1].no_base


@pytest.mark.parametrize("argv", [["--shard", "9/8"], ["--shard", "0/2"], ["--shard", "x"],
                                  ["--no-base", "--base", "v1"], ["--set", "all"]])
def test_a_command_line_that_means_nothing_is_refused(seen, argv):
    """A share past the last, or an old side both named and declined, is a usage error."""
    assert call(*argv) == 2 and not seen[0]


def test_the_exit_status_is_the_reports(seen, capsys):
    """A script can act on it: 1 for a difference, 2 for no verdict."""
    _, report = seen
    report.exit_code = 1
    assert call() == 1 and "the report" in capsys.readouterr().out


@pytest.mark.parametrize("error", [gate_run.NoDevice("no GPU"), gate_run.SideFailed("no start"),
                                   gate_run.NothingToCompare("nothing changed"),
                                   gate_run.BuildFailed("does not build"),
                                   ValueError("no version called 'mian' here"),
                                   OSError("no space left")])
def test_a_run_that_could_not_be_made_is_status_2(monkeypatch, capsys, error):
    """No device, no build, a mistyped version and a full disk are not a verdict: status 1 is a
    difference and nothing else. The reason is one line."""
    def fail(opts, say=None):
        raise error
    monkeypatch.setattr(gate_run, "gate", fail)
    assert call() == 2
    assert str(error) in capsys.readouterr().err


def test_a_report_that_cannot_be_printed_keeps_its_status(tmp_path):
    """`gpap gate > file` on a full disk, or into a pipe that closed: the status is the verdict's,
    and stderr has the last line and where the report is."""
    code = ("import sys; from types import SimpleNamespace as S; from gpap import cli;"
            "from gpap.gate import run;"
            "run.gate = lambda opts, say=None: S(text='x' * {n}, line='gate: DIFFERENT: mine',"
            "exit_code=1, folder='/the/folder'); cli.main(['gate'])")
    for n in (10, 100_000):
        with open("/dev/full", "w") as full:
            r = subprocess.run([sys.executable, "-c", code.format(n=n)], stdout=full,
                               stderr=subprocess.PIPE, text=True,
                               env=dict(os.environ, PYTHONPATH=REPO_ROOT))
        assert r.returncode == 1 and "gate: DIFFERENT: mine" in r.stderr
        assert "/the/folder/report.txt" in r.stderr


def test_nobody_left_to_read_is_no_verdict_of_its_own():
    """`gpap gate 2>&1 | tee log`, and Ctrl-C kills `tee` first."""
    code = ("from types import SimpleNamespace as S; from gpap import cli; from gpap.gate import run;"
            "run.gate = lambda opts, say=None: say('on it') or S(text='x', line='y', exit_code={n},"
            "folder='f'); cli.main(['gate'])")
    for n in (0, 1, 2):
        with open("/dev/full", "w") as full:
            r = subprocess.run([sys.executable, "-c", code.format(n=n)], stdout=full, stderr=full,
                               env=dict(os.environ, PYTHONPATH=REPO_ROOT))
        assert r.returncode == n


def test_a_jobs_time_limit_is_a_stop_like_any_other():
    """A batch system sends SIGTERM and waits a little: the gate ends as it does on Ctrl-C."""
    code = ("import os, signal, time; from gpap import cli; from gpap.gate import run;"
            "run.gate = lambda opts, say=None: os.kill(os.getpid(), signal.SIGTERM)"
            " or time.sleep(60); cli.main(['gate'])")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=50,
                       env=dict(os.environ, PYTHONPATH=REPO_ROOT))
    assert r.returncode == 2 and "no verdict: interrupted" in r.stderr


def test_a_run_stopped_before_it_found_anything_is_status_2(monkeypatch, capsys):
    """Ctrl-C while the sides are built: status 1 would say that an answer changed."""
    def stopped(opts, say=None):
        raise KeyboardInterrupt
    monkeypatch.setattr(gate_run, "gate", stopped)
    assert call() == 2 and "no verdict: interrupted" in capsys.readouterr().err


def test_an_error_of_the_gates_own_is_not_a_difference(monkeypatch, capsys):
    """A script reads status 1 as "an answer changed", which is Python's own for a traceback."""
    def fail(opts, say=None):
        raise KeyError("surprise")
    monkeypatch.setattr(gate_run, "gate", fail)
    assert call() == 2
    assert "KeyError: 'surprise'" in (err := capsys.readouterr().err) and "no verdict" in err


def test_fetch_gets_the_set_and_says_what_it_could_not(monkeypatch, capsys):
    """`--fetch` downloads and stops: it takes no GPU, so it can run anywhere beforehand."""
    asked = []
    monkeypatch.setattr(formulas, "fetch", lambda es, say=None: asked.extend(es) or [es[0].name])
    assert call("--fetch", "--set", "quick") == 1
    assert {e.set for e in asked} == {"quick", "sampler"}
    assert asked[0].name[:8] in capsys.readouterr().err
    wide = next(e for e in formulas.entries("wide") if e.set == "wide")
    asked.clear()
    assert call("--fetch", "--only", wide.id) == 1 and asked == [wide], "one of the wide set alone"


def test_fetch_in_another_checkout_is_refused(tmp_path, monkeypatch, capsys):
    """Each checkout keeps its own formulas. Typed in another one, `--fetch` would fill this one's
    folder and report success, and a gate over there would ask for it again."""
    (tmp_path / "gpap").mkdir()
    (tmp_path / "gpap" / "__init__.py").write_text("")
    (tmp_path / ".git").write_text("gitdir: elsewhere\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(formulas, "fetch", lambda es, say=None: [])
    assert call("--fetch") == 2 and "python -m gpap.cli gate" in capsys.readouterr().err


def test_a_case_is_kept_under_a_name(tmp_path, monkeypatch, capsys):
    """`--save` puts a case where every later run finds it, and a name taken once is taken."""
    monkeypatch.setenv("GPAP_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(gate_run, "saved_dir", lambda: tmp_path / "kept")
    cli.main(["gate", "--save", "random:5:3", "lost-clause"])
    assert (tmp_path / "kept" / "lost-clause.cnf.xz").is_file()
    picks, _ = gate_run.choose(gate_run.Options(which="none", random_n=0))
    assert [p.id for p in picks] == ["saved:lost-clause"]
    assert "already" in str(call("--save", "random:5:3", "lost-clause"))


@pytest.mark.engine
def test_one_whole_run(tmp_path):
    """The command, its own process, on real answers: every shape once, this version alone, held to
    the reference propagator."""
    env = dict(os.environ, PYTHONPATH=REPO_ROOT, GPAP_HOME=str(tmp_path))
    r = subprocess.run([sys.executable, "-m", "gpap.cli", "gate", "--no-base", "--head", REPO_ROOT,
                        "--set", "none", "--random", "12", "--no-settings"],
                       env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    last = r.stdout.strip().splitlines()[-1]
    assert last.startswith("gate: NO ERROR FOUND") and "random 12/12 seed 1" in last
