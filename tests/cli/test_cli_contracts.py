"""Contracts of the CLI's print and plumbing layer: argument validation, mining budgets,
delivery and accounting, UNSAT reporting, the soundness tri-state, writers and defaults shared
across faces. Each guards a failure that would mislead rather than crash.
"""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gpap.cli import main as cli_main
from tests.conftest import REPO_ROOT


def _cnf(tmp_path, text, name="f.cnf"):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


SMALL = "p cnf 4 2\n1 2 0\n-1 3 0\n"
UNSAT = "p cnf 1 2\n1 0\n-1 0\n"


# ------------------------------------------------------------------ argument validation (host)

@pytest.mark.parametrize("argv", [
    ["sample", "X", "-n", "0"],
    ["sample", "X", "-n", "-5"],
    ["sample", "X", "--time-limit", "-1"],
    ["sample", "X", "--cycles", "0"],
    ["sample", "X", "--n-cov", "-1"],
    ["sample", "X", "--max-samples", "-1"],
    ["mine", "X", "--max-tuples", "-1"],
    ["mine", "X", "--seconds", "-1"],
    ["sample", "X", "--time-limit", "nan"],         # nan < lo is False, so it passes any bound
    ["sample", "X", "--time-limit", "inf"],         # a cap that means "never" is not a cap
    ["mine", "X", "--seconds", "nan"],
    ["bench", "X", "--time-limit", "0"],            # 0 would also be the rival's timeout
])
def test_degenerate_numbers_are_refused_at_parse_time(tmp_path, argv):
    argv = [a if a != "X" else _cnf(tmp_path, SMALL) for a in argv]
    with pytest.raises(SystemExit) as e:
        cli_main(argv)
    assert e.value.code != 0          # an argparse error, not a run


def test_missing_input_and_output_dir_fail_before_any_work(tmp_path, monkeypatch):
    """A missing input or output directory is refused before the device check; the devices are
    stubbed away to pin that order."""
    from gpap.engine import _core
    monkeypatch.setattr(_core, "device_count", lambda: 0)
    with pytest.raises(SystemExit) as e:
        cli_main(["sample", str(tmp_path / "nope.cnf")])
    assert "does not exist" in str(e.value)
    # `mine` checks its --out directory before the sweep, not after.
    with pytest.raises(SystemExit) as e:
        cli_main(["mine", _cnf(tmp_path, SMALL), "--out", str(tmp_path / "no" / "dir" / "x.cnf")])
    assert "--out" in str(e.value) and "does not exist" in str(e.value)


# ------------------------------------------------------------------ mining budget + accounting

def test_the_default_mining_path_never_caps_width_1():
    """The pipeline's mining budgets leave width 1 unbounded. A budget dict without an explicit
    `1: 0` falls back to DEFAULT_MAX_TUPLES and silently truncates the backbone fixpoint."""
    from gpap.mining import _ceiling
    from gpap.sampling.pipeline import STAGE1_MAX_TUPLES, STAGE2_MAX_TUPLES
    for name, budget in (("STAGE1", STAGE1_MAX_TUPLES), ("STAGE2", STAGE2_MAX_TUPLES)):
        assert _ceiling(budget, 1) == 0, (
            f"{name} caps width 1 at {_ceiling(budget, 1):,} — the backbone must stay unbounded; "
            f"give it an explicit `1: 0`")


@pytest.mark.gpu
def test_max_tuples_binds_at_width_1(tmp_path):
    """`max_tuples` binds at width 1, and a truncated sweep says so."""
    from gpap.mining import mine_entailed
    from gpap.engine import read_dimacs
    nv, cls, _ = read_dimacs(_cnf(tmp_path, SMALL))
    dev = 0
    r = mine_entailed(nv, cls, dev, widths=(1,), max_tuples=2, seconds=None)
    assert r.probed[1] <= 2
    assert not r.exhausted[1]                       # a truncated sweep is not a proof of absence
    assert 1 in r.skipped                           # ...and says so
    full = mine_entailed(nv, cls, dev, widths=(1,), max_tuples=0, seconds=None)
    assert full.exhausted[1] and full.probed[1] > 2  # 0 still means unbounded


@pytest.mark.gpu
def test_width_1_totals_are_reconcilable_with_the_pool(tmp_path):
    """`candidates[1]` and `probed[1]` are both the probes of the whole fixpoint (the core's,
    gpap_probe_fixpoint), so they can exceed the pool; the passes are reported with them, and a
    reached fixpoint is exhaustive."""
    from gpap.mining import mine_entailed
    from gpap.engine import read_dimacs
    nv, cls, _ = read_dimacs(_cnf(tmp_path, SMALL))
    dev = 0
    r = mine_entailed(nv, cls, dev, widths=(1,), seconds=None)
    assert r.rounds[1] >= 1
    assert r.candidates[1] == r.probed[1] > 0
    assert r.exhausted[1]
    # the summary line has no cross-width total (it would mix incomparable counts)
    assert "of" not in r.summary().split("probed")[-1].split("in")[0]


# ------------------------------------------------------------------ delivery contracts

@pytest.mark.gpu
def test_never_writes_more_samples_than_models_delivered(tmp_path, capsys):
    """The output file holds no more rows than the run delivered models, or than -n."""
    out = str(tmp_path / "s.bits")
    cli_main(["sample", _cnf(tmp_path, SMALL), "-n", "300", "--out", out, "--k-cap", "64"])
    txt = capsys.readouterr().out
    rows = [ln for ln in open(out).read().splitlines() if not ln.startswith("c")]
    n_models = int(txt.split(" models in")[0].split()[-1].rstrip("<").replace(",", ""))
    assert len(rows) <= n_models
    assert len(rows) <= 300


@pytest.mark.gpu
def test_delivery_delivers_what_it_collected(tmp_path):
    """The lower bound: a run that met its target delivers every requested row. The upper-bound
    test above cannot see under-delivery."""
    from gpap.sampling.pipeline import sample_file
    info = sample_file(_cnf(tmp_path, SMALL), 0, n_time=4000, out_cap=1500,
                       k_cap=64, seed=5, time_limit=60.0, mine=False)
    assert not info["chunk_capped"], "precondition: the run met its target, so nothing was cut"
    assert info["stop"] == "target", "a run that met its target must say so, not merely not-capped"
    assert info["n_models"] >= 1500
    assert len(info["samples"]) == 1500, "asked for 1,500 deliverable rows and got fewer"


@pytest.mark.gpu
def test_delivery_bound_holds_when_a_valve_other_than_the_clock_stops_the_run(tmp_path):
    """The delivery bound also holds when a valve other than --time-limit ends the run
    (max_chunks, the zero-progress stop).

    And the row says WHICH valve. `chunk_capped` is one boolean over four outcomes -- spent the
    clock, hit the chunk ceiling, gave up on zero yield -- which read as one fact and are not:
    the first is a property of the instance and the last of our stopping rule. The pair of
    asserts here and in the target test above is what makes the field discriminate rather than
    merely exist."""
    from gpap.sampling.pipeline import sample_file
    info = sample_file(_cnf(tmp_path, SMALL), 0, n_time=1_000_000,
                       out_cap=5000, k_cap=64, time_limit=30.0, max_chunks=2, mine=False)
    assert info["chunk_capped"]
    assert info["stop"] == "chunks", \
        f"the chunk ceiling ended this run, not the clock; row says {info['stop']!r}"
    assert len(info["samples"]) <= info["n_models"]


@pytest.mark.gpu
@pytest.mark.parametrize("extra", [{}, {"n_cov": 300}, {"verify_sound": True}],
                         ids=["off", "cov", "verify"])
def test_phases_account_for_the_whole_reported_wall(tmp_path, extra):
    """`phases` sums to `wall_total_s` with and without the opt-in readouts (--n-cov,
    --verify-sound), which are billed to `phases_diag` instead. Each test runs in a fresh process
    first, where loading the library and the first report cost milliseconds that once went
    unbilled. The sum is checked to 5% or 2 ms, whichever is larger, so host noise on a run of a
    few tens of milliseconds cannot fail it; a readout billed to `phases` as well is caught by
    name below, whatever its size."""
    from gpap.sampling.pipeline import sample_file
    info = sample_file(_cnf(tmp_path, SMALL), 0, n_time=3000, out_cap=300,
                       k_cap=64, time_limit=30.0, mine=False, **extra)
    assert sum(info["phases"].values()) == pytest.approx(info["wall_total_s"], rel=0.05,
                                                         abs=2e-3)
    assert not {"verify_sound", "coverage"} & set(info["phases"])
    # The readout must show up in phases_diag: billing it nowhere would also pass the sum above.
    if extra.get("verify_sound"):
        assert info["phases_diag"]["verify_sound"] == pytest.approx(info["verify_sound_s"])
    if extra.get("n_cov"):
        assert info["phases_diag"]["coverage"] > 0


@pytest.mark.gpu
def test_emitted_rows_come_from_one_config(tmp_path):
    """Rows collected during the timed run come from one config (the winner's), never a mixture
    of the bandit's arms."""
    from gpap.sampling.pipeline import sample_file, CIRCUIT_PORTFOLIO
    info = sample_file(_cnf(tmp_path, SMALL), 0, n_time=500, out_cap=200,
                       k_cap=64, time_limit=30.0, configs=CIRCUIT_PORTFOLIO)
    assert info["out_config"] is not None
    assert list(info["out_config"]) == [info["tuned_rv"], info["tuned_b"], info["tuned_la"]]


@pytest.mark.gpu
def test_unsat_is_reported_as_a_proof_not_as_zero_models(tmp_path, capsys):
    """An UNSAT formula is reported as UNSAT, not as "0 models"."""
    cli_main(["sample", _cnf(tmp_path, UNSAT, "u.cnf"), "-n", "10"])
    out = capsys.readouterr().out
    # Once: construction proves it here, and the CLI's second site (UNSAT found by mining) must
    # not also fire.
    assert out.count("UNSAT") == 1
    # Not marked '<' (cut short of -n): 0 models is the complete answer, so `chunk_capped`
    # excludes it.
    assert "0<" not in out


def test_zero_models_on_a_satisfiable_formula_says_why(tmp_path, capsys, monkeypatch):
    """0 models on a satisfiable formula (GPAP discards conflicted trajectories) prints a hint
    and does not read as UNSAT. Uses a stubbed result: no unit-test-sized instance reliably gets
    0% success."""
    from gpap.sampling import pipeline

    def _fake(path, device, **kw):
        return {"samples_per_s": 0.0, "success_rate": 0.0, "nv": 3, "n_clauses": 4,
                "sup1": [1, 2, 3], "sps_e2e_total": 0.0, "phases": {},
                "n_models": 0, "chunk_capped": True, "wall_timed_s": 1.0, "wall_total_s": 1.0,
                "mined": None, "support_size": 3, "gpu_sound": True, "unsat": False,
                "samples": np.zeros((0, 3), np.uint8), "cols": [1, 2, 3], "wire_map": {},
                "out_requested": 0, "n_collected": 0}
    import gpap.cli as _cli
    monkeypatch.setattr(pipeline, "sample_file", _fake)      # _sample_run imports it from here
    monkeypatch.setattr(_cli, "_require_engine", lambda a: None)
    cli_main(["sample", _cnf(tmp_path, SMALL), "-n", "10"])
    out = capsys.readouterr().out
    assert "no models" in out and "--portfolio" in out
    assert "UNSAT" not in out                    # the opposite fact must not be implied


# --------------------------------------------------------------- the order the run happened in

@pytest.mark.gpu
def test_each_phase_is_printed_where_it_happened(tmp_path, capsys):
    """The formula and mining lines print before the throughput line, in the order they happen
    (the pipeline reports them through `progress=`)."""
    cli_main(["sample", _cnf(tmp_path, SMALL), "-n", "10", "--mine", "on"])
    out = capsys.readouterr().out.splitlines()
    where = {k: next(i for i, ln in enumerate(out) if k in ln)
             for k in ("N=4 M=2", "mined", "models in")}
    assert where["N=4 M=2"] < where["mined"] < where["models in"], out


@pytest.mark.gpu
def test_mine_stats_record_the_probe_resets(tmp_path):
    """`gpap mine --stats` records the probe engines' resets, full and lite, so a finished run
    says whether CLEAN mode's lite resets fired."""
    import json
    stats = tmp_path / "s.json"
    cli_main(["mine", str(Path(REPO_ROOT) / "benchmarks/sampling/10.sk_1_46.cnf"),
              "--stats", str(stats)])
    d = json.loads(stats.read_text())
    assert d["resets_full"] > 0 and d["resets_lite"] > 0, d


def test_the_mining_line_says_when_stage_two_failed(capsys):
    """A device error in mining's stage 2 keeps stage 1's clauses (pipeline.py), and the console
    says so under the mining line, whose counts are then stage 1's alone; also when stage 1
    found nothing. No line without the error."""
    from gpap.cli import _sample_progress
    report = _sample_progress(None)
    mined = {"n_units": 1, "n_binary": 0, "n_ternary": 0, "seconds": 0.5, "kept": True,
             "gain": None, "k_before": None, "support_size": None,
             "stage2_error": "device error"}
    report("mined", mined)
    report("mined", {**mined, "n_units": 0})
    out = capsys.readouterr().out
    assert out.count("mining stage 2 stopped after a device error: device error") == 2, out
    report("mined", {**mined, "stage2_error": None})
    assert "stage 2" not in capsys.readouterr().out


@pytest.mark.gpu
def test_the_mining_line_prints_both_factors_of_its_gain(tmp_path, capsys):
    """The keep-or-revert score is K x completion rate, so a gain of 1.00x alone cannot say which
    one did not move: the console prints both, before and after. x1 is entailed but not by BCP,
    so mining proves it."""
    cli_main(["sample", _cnf(tmp_path, "p cnf 3 3\n1 2 0\n1 -2 0\n2 3 0\n"), "-n", "10",
              "--mine", "on"])
    line = next(ln for ln in capsys.readouterr().out.splitlines() if "mined" in ln)
    assert "1 units" in line and "projected models/chunk" in line, line
    assert re.search(r"K [\d,]+ → [\d,]+, completion \d\.\d\d → \d\.\d\d", line), line


@pytest.mark.gpu
def test_the_mining_line_prints_the_factors_when_there_is_no_gain(tmp_path, capsys):
    """With no completion before mining the score has no baseline and no gain, which is when
    the factors say the most: they still print. Each pair (x | y), (x | ~y) entails x, and a row
    that decides x false before y conflicts, so 60 pairs leave 1,024 trial rows with nothing."""
    pairs = 60
    text = f"p cnf {2 * pairs} {2 * pairs}\n" + "".join(
        f"{x} {x + pairs} 0\n{x} -{x + pairs} 0\n" for x in range(1, pairs + 1))
    cli_main(["sample", _cnf(tmp_path, text), "-n", "10", "--mine", "on"])
    line = next(ln for ln in capsys.readouterr().out.splitlines() if "mined" in ln)
    assert "projected models/chunk" not in line, line        # no baseline, so no gain
    assert re.search(r"K [\d,]+ → [\d,]+, completion 0\.00 → \d\.\d\d", line), line


@pytest.mark.gpu
def test_a_formula_only_mining_refutes_is_reported_as_unsat(tmp_path, capsys):
    """Every 3-literal clause over 3 variables: construction cannot refute it, but mining fails
    every literal, so UNSAT is known only after mining. The real-pipeline half of the stubbed
    test below."""
    cnf = "p cnf 3 8\n" + "".join(f"{a} {b} {c} 0\n"
                                  for a in (1, -1) for b in (2, -2) for c in (3, -3))
    cli_main(["sample", _cnf(tmp_path, cnf, "u3.cnf"), "-n", "10", "--mine", "on"])
    out = capsys.readouterr().out
    assert "UNSAT" in out, out
    assert out.count("UNSAT") == 1, out
    assert "0<" not in out, out             # nothing was cut short; there was nothing to find


def test_unsat_proved_after_construction_is_still_printed(tmp_path, capsys, monkeypatch):
    """UNSAT proved after construction (by mining) is still printed, once. Stubbed so that
    construction reports satisfiable and the run reports UNSAT."""
    from gpap.sampling import pipeline

    def _fake(path, device, progress=None, **kw):
        progress("formula", {"nv": 3, "n_clauses": 8, "n_support": 3, "support_size": 3,
                             "unsat": False})                      # construction proved nothing
        return {"samples_per_s": 0.0, "success_rate": 0.0, "nv": 3, "n_clauses": 8,
                "sup1": [1, 2, 3], "sps_e2e_total": 0.0, "phases": {},
                "n_models": 0, "chunk_capped": False, "wall_timed_s": 1.0, "wall_total_s": 1.0,
                "mined": None, "support_size": 3, "unsat": True,   # ...mining did
                "samples": np.zeros((0, 3), np.uint8), "cols": [1, 2, 3], "wire_map": {},
                "out_requested": 0, "n_collected": 0}
    import gpap.cli as _cli
    monkeypatch.setattr(pipeline, "sample_file", _fake)
    monkeypatch.setattr(_cli, "_require_engine", lambda a: None)
    cli_main(["sample", _cnf(tmp_path, SMALL), "-n", "10"])
    out = capsys.readouterr().out
    assert out.count("UNSAT") == 1               # said once, by the site that learned it


# ------------------------------------------------------------- the soundness tri-state
# `pipeline.sound_verdict` reads a row's verdict and `merge_sound_check` folds two. Every
# consumer (the bench table, the CLI, a paper's tables) imports them.

def test_the_verdict_readers_import_without_numpy():
    """`gpap.verdict` loads with the standard library alone, so a script can build a table from
    recorded rows on a machine with neither numpy nor an engine. In a subprocess that blocks numpy,
    and checks that the block works."""
    probe = ("import sys\n"
             "sys.modules['numpy'] = None\n"
             "import gpap.verdict\n"
             "try:\n"
             "    import gpap.sampling.pipeline\n"
             "except ImportError:\n"
             "    print('ok')\n")
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                         cwd=REPO_ROOT, timeout=120)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr[-2000:]


def test_the_three_states_are_read_back_verbatim():
    from gpap.sampling.pipeline import SOUND_BAD, SOUND_OFF, SOUND_OK, sound_verdict
    for state in (SOUND_OK, SOUND_BAD, SOUND_OFF):
        assert sound_verdict({"sound_check": state}) == state


def test_a_row_with_no_verdict_at_all_reads_off_not_ok():
    """A missing or unrecognised verdict reads as `off`: "not run" is not "passed"."""
    from gpap.sampling.pipeline import SOUND_OFF, sound_verdict
    assert sound_verdict({}) == SOUND_OFF
    assert sound_verdict({"sound_check": "yes"}) == SOUND_OFF     # junk is not a verdict
    assert sound_verdict({"sound_check": None}) == SOUND_OFF


def test_the_legacy_bool_is_a_verdict_in_both_directions():
    """Legacy rows carry `gpu_sound: bool` from a check that always ran, so the bool is the
    verdict, False included."""
    from gpap.sampling.pipeline import SOUND_BAD, SOUND_OK, sound_verdict
    assert sound_verdict({"gpu_sound": True}) == SOUND_OK
    assert sound_verdict({"gpu_sound": False}) == SOUND_BAD
    # a row with both keys is a new row; the new key wins
    assert sound_verdict({"sound_check": SOUND_OK, "gpu_sound": False}) == SOUND_OK


def test_unsound_dominates_the_merge():
    """Folding the timed and coverage verdicts: UNSOUND dominates, then evidence beats absence."""
    from gpap.sampling.pipeline import SOUND_BAD, SOUND_OFF, SOUND_OK, merge_sound_check
    assert merge_sound_check(SOUND_OK, SOUND_BAD) == SOUND_BAD
    assert merge_sound_check(SOUND_BAD, SOUND_OK) == SOUND_BAD    # order must not matter
    assert merge_sound_check(SOUND_OFF, SOUND_BAD) == SOUND_BAD
    # ...and evidence beats absence, in both orders
    assert merge_sound_check(SOUND_OK, SOUND_OFF) == SOUND_OK
    assert merge_sound_check(SOUND_OFF, SOUND_OK) == SOUND_OK
    # nothing ran, or nothing was passed at all
    assert merge_sound_check(SOUND_OFF, SOUND_OFF) == SOUND_OFF
    assert merge_sound_check() == SOUND_OFF
    assert merge_sound_check(None, "") == SOUND_OFF


@pytest.mark.gpu
def test_verify_requested_but_never_reached_reads_off(tmp_path):
    """`--verify-sound` on a run that completes nothing reports "off", not "ok": the check runs
    over completed rows, so it never ran, and `sound_rows_checked` is 0."""
    from gpap.sampling.sampler import GPUSampler
    smp = GPUSampler.from_clauses(1, [[1], [-1]], 0, k_cap=16, seed=1)
    out = smp.sample(10, max_chunks=5, collect=False, verify_sound=True)
    assert out["n_models"] == 0, "fixture: this run must complete nothing"
    assert out["sound_rows_checked"] == 0
    assert out["sound_check"] == "off", "an un-run check must not be published as a passing one"


# ------------------------------------------------------------------ writers

@pytest.mark.parametrize("n,c,dtype,scale", [
    (7, 5, np.uint8, 1),
    (5000, 11, np.uint8, 1),          # crosses the block boundary
    (500, 37, np.int32, 1),           # a caller's own int array
    (300, 11, np.uint8, 255),         # nonzero is true: a 0/255 mask
])
def test_dimacs_writer_matches_the_reference_tokens(tmp_path, n, c, dtype, scale):
    """The vectorised writer is token-identical to a per-row loop, including reading any nonzero
    value as true (it indexes a length-2 table, so values outside {0,1} need the `!= 0`)."""
    from gpap.sampling.output import write_dimacs
    rng = np.random.default_rng(n)
    m = ((rng.random((n, c)) > 0.5).astype(dtype)) * scale
    cols = sorted(rng.choice(np.arange(1, 9999), c, replace=False).tolist())
    p = str(tmp_path / "d.cnf")
    write_dimacs(p, m, cols)
    got = [ln.split() for ln in open(p)]
    want = [[str(v if b else -v) for v, b in zip(cols, row)] + ["0"] for row in m]
    assert got == want


def test_bench_forwards_every_flag_it_declares(tmp_path, monkeypatch):
    """`gpap bench` passes every flag it declares through to the driver. `_cmd_bench` copies
    them into an argv by hand, so the check is on the argv the driver receives."""
    from gpap import benchmark
    seen = {}
    monkeypatch.setattr(benchmark, "main", lambda argv: seen.update(argv=argv))
    cnf = _cnf(tmp_path, SMALL)
    cli_main(["bench", cnf, "--allow-soft", "--twise", "--no-els", "--resume",
              "--tag", "t", "--seeds", "1", "2", "--encoders", "tseitin", "abc:fast",
              "--pin-outputs", "0", "--n-cov", "7", "--cycles", "3", "-n", "11"])
    argv = seen["argv"]
    for flag in ("--allow-soft", "--twise", "--no-els", "--resume"):
        assert flag in argv, f"{flag} declared on `gpap bench` but never forwarded"
    for flag, val in (("--tag", "t"), ("--n-cov", "7"), ("--cycles", "3"),
                      ("--n-time", "11"), ("--pin-outputs", "0")):
        assert argv[argv.index(flag) + 1] == val, flag


@pytest.mark.gpu
def test_out_cap_does_not_change_the_run(tmp_path):
    """`--out` does not change which models a seed finds: the projection draws its don't-care
    bits from its own generator, not the sampler's."""
    from gpap.sampling.pipeline import sample_file, portfolio
    dev = 0
    cnf = _cnf(tmp_path, SMALL)
    runs = [sample_file(cnf, dev, n_time=2000, out_cap=oc, k_cap=64, seed=5, time_limit=30.0,
                        configs=portfolio("b8"), mine=False) for oc in (0, 500, 2000)]
    assert len({r["n_models"] for r in runs}) == 1
    assert len({round(r["success_rate"], 12) for r in runs}) == 1


@pytest.mark.gpu
def test_emitted_rows_are_sound(tmp_path):
    """Every row on the `gpap sample --out` path (timed-run chunks, per config) extends to a full
    model. test_output.py covers `sample_bits`, which is a different path."""
    from pysat.formula import CNF
    from pysat.solvers import Solver
    from gpap.sampling.pipeline import sample_file
    cnf = _cnf(tmp_path, SMALL)
    info = sample_file(cnf, 0, n_time=2000, out_cap=1500, k_cap=64,
                       seed=5, time_limit=30.0, mine=False)
    mat, cols = info["samples"], info["cols"]
    assert len(mat) > 0
    clauses = [[1, 2], [-1, 3]]
    s = Solver(name="cadical195", bootstrap_with=CNF(from_clauses=clauses))
    for row in mat:                      # every emitted row must extend to a full model
        assert s.solve(assumptions=[v if b else -v for v, b in zip(cols, row)])
    s.delete()


def test_the_two_faces_agree_on_the_decision_batch_default():
    """Every face has the same default decision batch B, which sets both throughput and
    uniformity. The values are independent literals, so only a test keeps them equal. The C++
    default is read from the header text: no build needed, and it is what C++ callers compile."""
    import inspect
    import re
    from pathlib import Path

    from gpap.sampling.pipeline import DEFAULT_PORTFOLIO, sample_clauses
    from gpap.sampling.sampler import GPUSampler

    def default(fn, name):
        return inspect.signature(fn).parameters[name].default

    hpp = (Path(REPO_ROOT) / "cpp/include/gpap/gpap.hpp").read_text()
    m = re.search(r"std::int32_t\s+batch\s*=\s*(\d+)\s*;", hpp)
    assert m, "SampleOptions::batch default not found — did the field move?"

    spellings = {
        "gpap::SampleOptions::batch": int(m.group(1)),
        "GPUSampler.sample(decisions_per_round=)": default(GPUSampler.sample,
                                                           "decisions_per_round"),
        "GPUSampler.sample_bits(config=)": default(GPUSampler.sample_bits, "config")[1],
        "pipeline.sample_clauses(b=)": default(sample_clauses, "b"),
        "DEFAULT_PORTFOLIO[0].decisions_per_round": DEFAULT_PORTFOLIO[0].decisions_per_round,
    }
    assert len(set(spellings.values())) == 1, \
        "the faces disagree on the default decision batch: " + repr(spellings)


def test_the_checker_faces_agree_on_their_defaults():
    """Every face of entry point 1 returns the flags and counts alone unless the caller asks for
    more: assignments cost n x 2N bytes, sat counts n x M. The C++ `check` once defaulted to
    assignments, so the same call cost several times the Python one on a big formula. Both C++
    signatures are checked against their Python twins, the list-of-sets `check` and the flat
    `check_sets`. The header is read as text: no build needed, and it is what C++ callers compile."""
    import inspect
    import re
    from pathlib import Path

    from gpap.engine.bcp_engine import BCPEngine
    from gpap.engine.checker import AssumptionChecker

    hpp = (Path(REPO_ROOT) / "cpp/include/gpap/gpap.hpp").read_text()
    for cpp_name, py in (("check", AssumptionChecker.check_assumptions),
                         ("check_sets", BCPEngine.check_sets)):
        decls = re.findall(rf"CheckResults\s+{cpp_name}\(([^)]*)\)", hpp)
        assert decls, f"no C++ {cpp_name}() returning CheckResults — did it move?"
        sig = inspect.signature(py)
        for params in decls:
            cpp = dict(re.findall(r"[\w:]+\s+(\w+)\s*=\s*([^,]+?)\s*(?:,|$)", params))
            assert params.count("=") == len(cpp), ("a default the pattern missed", params)
            assert {"assignments", "sat_count"} <= set(cpp), (cpp_name, params)
            for name, default in cpp.items():
                assert str(sig.parameters[name].default).lower() == default, (cpp_name, name)


def test_the_vivify_faces_agree_on_their_options():
    """Every face of gpap_vivify takes the C struct's options, under the struct's names, and
    leaves each at its zero unless the caller sets it. gpap.h makes `{0}` and a NULL pointer the
    same call (the walk, the core's window, no budget), so a face with a default of its own
    would run another call than the C ABI's for the same arguments. Held on the C++
    `gpap::VivifyOptions`, whose `raw()` must copy every field, on the public
    `BCPEngine.vivify`, and on the binding under it, whose struct must list the C fields in
    order. The headers are read as text: no build needed, and it is what C++ callers compile."""
    import inspect
    import re
    from pathlib import Path

    from gpap.engine import _core
    from gpap.engine.bcp_engine import BCPEngine

    # The comments go first, so that no wording of theirs can end the struct or count as a field.
    h = re.sub(r"/\*.*?\*/", "", (Path(REPO_ROOT) / "cpp/include/gpap/gpap.h").read_text(),
               flags=re.S)
    m = re.search(r"typedef struct \{([^{}]*)\}\s*gpap_vivify_options;", h)
    assert m, "gpap_vivify_options not found in gpap.h — did it move?"
    fields = re.findall(r"\b(?:double|int32_t|const int64_t)\s+\*?(\w+)\s*;", m.group(1))
    assert fields and len(fields) == m.group(1).count(";"), ("a field the pattern missed", m[1])

    hpp = (Path(REPO_ROOT) / "cpp/include/gpap/gpap.hpp").read_text()
    m = re.search(r"struct VivifyOptions \{(.*?)gpap_vivify_options raw\(\) const \{(.*?)return o;",
                  hpp, re.S)
    assert m, "gpap::VivifyOptions and its raw() not found in gpap.hpp — did they move?"
    cpp = dict(re.findall(r"^\s*(?:double|std::int32_t|bool|std::vector<std::int64_t>)\s+(\w+)"
                          r"(?:\s*=\s*([^;]+?))?\s*;", m.group(1), re.M))
    assert list(cpp) == fields, "gpap::VivifyOptions does not list the C struct's fields"
    # "" is a vector with no initializer: empty, which raw() makes a NULL pointer.
    assert set(cpp.values()) <= {"0", "0.0", "false", ""}, ("a C++ default that is not zero", cpp)
    for name in fields:
        assert re.search(rf"\bo\.{name}\s*=\s*{name}\b", m.group(2)), f"raw() drops {name}"

    assert [name for name, _ in _core.VivifyOptions._fields_] == fields
    for face in (BCPEngine.vivify, _core.Engine.vivify):
        options = {name: p.default for name, p in inspect.signature(face).parameters.items()
                   if p.kind is inspect.Parameter.KEYWORD_ONLY}
        assert sorted(options) == sorted(fields), face.__qualname__
        for name, default in options.items():
            assert default is not None and not default, (face.__qualname__, name, default)


def test_no_face_turns_on_the_soft_polarity_by_itself():
    """The Barbarik-rejected soft polarity is opt-in on every face. `--allow-soft` is covered by
    test_sampler.py::test_soft_is_not_in_any_default_portfolio; this checks the C++
    `SampleOptions::retry_with_lookahead` default (read from the header) and the ctypes binding's
    keyword default. On a plain config the retry runs the other polarity, which is soft."""
    import inspect
    import re
    from pathlib import Path

    from gpap.engine import _core

    hpp = (Path(REPO_ROOT) / "cpp/include/gpap/gpap.hpp").read_text()
    m = re.search(r"bool\s+retry_with_lookahead\s*=\s*(true|false)\s*;", hpp)
    assert m, "SampleOptions::retry_with_lookahead not found — did the field move or revert?"
    assert m.group(1) == "false", \
        "gpap::SampleOptions turns the soft-polarity retry on by default (the auto_retry bug)"
    assert inspect.signature(_core.Sampler.run).parameters["retry_with_lookahead"].default \
        is False, "the Python binding's own default enables it"
    # The rename is the guard: code using the old name must fail to compile. Matched as a
    # declaration, because the header mentions the old name in prose.
    assert not re.search(r"^\s*bool\s+auto_retry\b", hpp, re.M), \
        "the old field name is declared again — a silent flip for callers who only relink"


@pytest.mark.gpu
def test_full_models_honours_the_same_row_ceiling_as_the_bit_path(tmp_path):
    """`full_models=True` honours `max_samples` like the bit path. A chunk can overshoot the
    request, so both return shapes must be capped."""
    import gpap
    cls = [[1, 2], [-1, 3]]
    bits, bi = gpap.sample_clauses(4, cls, n=50, max_samples=10)
    models, mi = gpap.sample_clauses(4, cls, n=50, max_samples=10, full_models=True)
    # Both runs collected rows, or `<= 10` would hold on empty results.
    assert bi["n_models"] and mi["n_collected"], "precondition: the run produced rows to cap"
    # The ceiling is exact on both shapes: min(asked, collected).
    assert len(bits) == min(10, bi["n_models"]) == 10
    assert len(models) == min(10, mi["n_collected"]) == 10
    # An explicit collection request still wins over the default ceiling.
    more, xi = gpap.sample_clauses(4, cls, n=50, max_samples=10, full_models=True, n_cov=3000)
    assert len(more) == min(3000, xi["n_collected"]) > 10


# ------------------------------------------------------------- the device a command runs on

@pytest.mark.core
def test_the_cli_takes_a_device_number_of_the_backend_in_use(monkeypatch):
    """`--device` is a device number of the backend GPAP_BACKEND names, as the C ABI's: the
    engine precondition returns it (0 when absent) once that backend sees the device, and refuses
    one past the count, or a backend that sees none, saying what to do instead."""
    import argparse

    import gpap.cli as _cli
    from gpap.engine import _core
    monkeypatch.setattr(_core, "device_count", lambda: 2)
    assert _cli._require_engine(argparse.Namespace(device=None)) == 0
    assert _cli._require_engine(argparse.Namespace(device=1)) == 1
    with pytest.raises(SystemExit, match="has 2 device"):
        _cli._require_engine(argparse.Namespace(device=2))
    monkeypatch.setattr(_core, "device_count", lambda: 0)
    with pytest.raises(SystemExit, match="sees none"):
        _cli._require_engine(argparse.Namespace(device=None))


@pytest.mark.gpu
def test_info_lists_the_devices_of_the_backend_in_use(monkeypatch, capsys):
    """`gpap info` lists the devices of the backend GPAP_BACKEND names, numbered as `--device`
    takes them: under opencl the OpenCL devices, never the CUDA GPU as the engine's."""
    import gpap.cli as _cli
    for backend in ("cuda", "opencl"):
        monkeypatch.setenv("GPAP_BACKEND", backend)
        _cli._cmd_info(None)
        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("device")]
        assert lines, backend
        assert all(ln.endswith(f"({backend})") or f"none on the {backend} backend" in ln
                   for ln in lines), lines


@pytest.mark.gpu
def test_info_says_whether_queued_launches_can_stop(monkeypatch, capsys):
    """`gpap info` says whether the engine's queued launches stop at their deadline, which only
    a device with a clock gpap reads allows (issue 100): its one "queued launches" line agrees
    with `Engine.clock_hz` on each backend this machine has, and names $GPAP_QUEUE_CLOCK=0,
    which makes every call run as without a clock, where that is set."""
    import gpap.cli as _cli
    from gpap.engine import _core

    def line():
        _cli._cmd_info(None)
        got = [ln for ln in capsys.readouterr().out.splitlines()
               if ln.startswith("queued launches:")]
        assert len(got) == 1, got
        return got[0]

    monkeypatch.delenv("GPAP_QUEUE_CLOCK", raising=False)
    for backend in ("cuda", "opencl"):
        monkeypatch.setenv("GPAP_BACKEND", backend)
        try:
            eng = _core.Engine(_core.Formula.from_clauses(2, [[1, 2]]))
        except _core.GpapError:
            continue                                   # no device on this backend here
        want = ("queued launches: stop at their deadline" if eng.clock_hz > 0
                else "queued launches: cannot stop at a deadline")
        got = line()
        assert got.startswith(want) and "GPAP_QUEUE_CLOCK" not in got, (backend, got)
    monkeypatch.setenv("GPAP_BACKEND", "cuda")
    monkeypatch.setenv("GPAP_QUEUE_CLOCK", "0")
    assert "GPAP_QUEUE_CLOCK=0" in line()


def test_sampling_commands_refuse_the_opencl_backend_up_front(monkeypatch, tmp_path):
    """`gpap sample` and `gpap bench` run the trajectory kernel, which only the cuda backend
    ships: under `GPAP_BACKEND=opencl` both stop before converting, preprocessing or mining
    anything, instead of failing at the sampler on every instance."""
    from gpap import benchmark
    started = []
    monkeypatch.setattr(benchmark, "main", lambda argv: started.append(argv))
    monkeypatch.setenv("GPAP_BACKEND", "opencl")
    cnf = _cnf(tmp_path, SMALL)
    for argv in (["sample", cnf, "-n", "10"], ["bench", str(tmp_path / "*.cnf")]):
        with pytest.raises(SystemExit, match="sampling needs the cuda backend"):
            cli_main(argv)
    assert not started, "gpap bench began its run on a backend that cannot sample"


def test_info_lists_every_device_it_can_describe(monkeypatch, capsys):
    """One device `gpap info` cannot describe gets its own error line, and the devices after it
    are still listed: they are the numbers `--device` takes."""
    import gpap.cli as _cli
    import gpap.engine.device as device_mod
    from gpap.engine import _core

    def info(d=None):
        if d == 0:
            raise RuntimeError("cannot open it")
        return {"backend": "opencl", "device": d, "name": "Y", "total": 4e9, "free": None,
                "compute_units": 8, "capability": None}
    monkeypatch.setattr(_core, "backend", lambda: "opencl")
    monkeypatch.setattr(_core, "device_count", lambda: 2)
    monkeypatch.setattr(device_mod, "device_info", info)
    _cli._print_devices()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("device 0: unavailable (cannot open it)"), lines
    assert lines[1].startswith("device 1: Y"), lines
