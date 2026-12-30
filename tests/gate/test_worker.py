"""The gate's runner (gpap/gate/worker.py): it makes each call a user of the library makes, once,
and writes what the engine's contract fixes about the answer. These tests run it as the driver
does, as a process of its own, and hold its answers to the pure-Python reference."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from gpap.gate import worker
from gpap.gate.cases import split, write_case
from gpap.gate.compare import diff_arrays
from gpap.gate.generate import random_formula
from gpap.gate.oracle import Oracle
from gpap.gate.reference import Propagator, lit_idx, ref_walk
from gpap.gate.run import FEATURES
from tests.conftest import BENCH_DIR, REPO_ROOT

pytestmark = pytest.mark.engine
OPENCL = os.environ.get("GPAP_BACKEND") == "opencl"


def run(tmp_path, cases, name="out"):
    """One worker over `cases`; -> (its result lines by (case, call), its meta, the out dir)."""
    out = tmp_path / name
    out.mkdir()
    manifest = tmp_path / f"{name}.json"
    manifest.write_text(json.dumps({"protocol": 1, "cases": [c.as_dict() for c in cases]}))
    env = dict(os.environ, PYTHONPATH=REPO_ROOT)
    r = subprocess.run([sys.executable, "-m", "gpap.gate.worker", str(manifest), str(out)],
                       env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    lines = [json.loads(ln) for ln in (out / "results.jsonl").read_text().splitlines()]
    return ({(ln["case"], ln["call"]): ln for ln in lines},
            json.loads((out / "meta.json").read_text()), out)


def answer(out, case, call):
    return dict(np.load(out / "answers" / f"{case.replace(':', '_')}.{call}.npz"))


def make(tmp_path, i, *, seed=1, answer="unknown", calls=None, **kw):
    """Random case `i`, written where a worker reads it; -> (case, variables, clauses)."""
    _, nv, clauses = random_formula(seed, i)
    cnf = tmp_path / f"{seed}-{i}.cnf"
    cnf.write_text(f"p cnf {nv} {len(clauses)}\n"
                   + "".join(" ".join(map(str, c + [0])) + "\n" for c in clauses))
    c = write_case(f"random:{seed}:{i}", cnf, tmp_path / "inputs", 1, answer=answer, **kw)
    if calls:
        c.calls = list(calls)
    return c, nv, clauses


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    """A satisfiable formula built from a model, run through every call."""
    tmp = tmp_path_factory.mktemp("planted")
    c, nv, clauses = make(tmp, 2, answer="sat")
    results, meta, out = run(tmp, [c])
    return c, nv, clauses, results, meta, out


def test_every_call_answers(planted):
    """Each call the backend has comes back `ok` with an answer; the OpenCL backend's one refusal
    is sampling."""
    c, _, _, results, meta, out = planted
    status = {call: results[c.id, call]["status"] for call in c.calls}
    refused = {"sample", "sample_simplified"} if OPENCL else set()
    assert {k for k, s in status.items() if s == "refused"} == refused, results
    assert {s for k, s in status.items() if k not in refused} == {"ok"}, results
    for call in set(c.calls) - refused:
        assert answer(out, c.id, call), call
    assert meta["protocol"] == 1 and meta["build_id"] and meta["device"]
    assert meta["backend"] == ("opencl" if OPENCL else "cuda")
    assert not results[c.id, "check"]["notes"]["root_conflict"]


def test_the_flags_are_the_references(planted):
    """`implied` is -1 for a set that conflicts, else the literals fixed beyond the root and the
    set itself; a plain launch says the same as the queue, and probes conflict where sets do."""
    c, _, clauses, _, _, out = planted
    p, a = Propagator(clauses), np.load(c.inputs)

    def implied(s):
        d = [lit_idx(l) for l in s]
        conflict, assigned = p.run(d)
        return -1 if conflict else len(assigned - p.root - set(d))

    sets = split(a["check_lits"], a["check_off"])
    got = answer(out, c.id, "check")["implied"]
    assert len(got) == len(sets) and (got == -1).any() and (got > 0).any()
    assert got[:400].tolist() == [implied(s) for s in sets[:400]]
    rows = answer(out, c.id, "rows")["implied"]
    assert rows.tolist() == got[:len(rows)].tolist()
    dec = [[(1 - 2 * (x & 1)) * (x // 2 + 1) for x in r if x >= 0] for r in a["apply_dec"][:200]]
    assert answer(out, c.id, "apply")["implied"][:200].tolist() == [implied(s) for s in dec]
    assert answer(out, c.id, "apply")["after"].tolist() == got.tolist()
    failed = {tuple(t) for t in answer(out, c.id, "probe3")["conflicting"].tolist()}
    want = {tuple(sorted(t)) for t in a["triples"][:300].tolist()
            if implied(t) == -1 and len({abs(l) for l in t}) == 3}
    assert want and want <= failed


def test_the_fixpoint_and_the_shortened_clauses_are_the_references(planted):
    """`root` is the one closure failed literals lead to, in whatever order they fold, and `keep`
    is the walk's result literal for literal."""
    c, _, clauses, _, _, out = planted
    p = Propagator(clauses)
    free = [l for l in range(2 * planted[1]) if l not in p.root and l ^ 1 not in p.root]
    moved = True
    while moved:
        moved = False
        for l in free:
            if l not in p.root and l ^ 1 not in p.root and p.run([l])[0]:
                moved = p.fold([l ^ 1])
    root = answer(out, c.id, "fixpoint")["root"]
    assert sorted(map(lit_idx, root.tolist())) == sorted(p.root)
    a = np.load(c.inputs)
    keep = answer(out, c.id, "vivify")["keep"]
    given = split(a["viv_lits"], a["viv_off"])
    lost = 0
    for s, (lo, hi) in list(zip(given, zip(a["viv_off"][:-1], a["viv_off"][1:])))[:60]:
        want, _ = ref_walk(clauses, s)
        assert [l for l, k in zip(s, keep[lo:hi]) if k] == want
        lost += len(s) - len(want)
    assert lost, "no clause of the 60 lost a literal, so the comparison showed nothing"


def test_a_bounded_search_stops_at_the_same_probe(tmp_path, monkeypatch):
    """A large formula's searches stop after `max_probes` literals, say that they are not complete,
    and stop there however the literals are launched: else two versions would differ by it."""
    c, _, _ = make(tmp_path, 2, calls=["probe1", "fixpoint"])
    whole, _, out = run(tmp_path, [c], "whole")
    every = int(answer(out, c.id, "probe1")["probed"])
    assert answer(out, c.id, "fixpoint")["exhausted"] and every > 100
    assert whole[c.id, "probe1"]["features"]["cut_searches"] == 0
    a = dict(np.load(c.inputs))
    np.savez(c.inputs, **{k: v for k, v in a.items() if k != "max_probes"})
    older, _, _ = run(tmp_path, [c], "older")           # the inputs of a driver without the bound
    assert {ln["status"] for ln in older.values()} == {"ok"}
    np.savez(c.inputs, **{**a, "max_probes": np.int64(every // 2)})
    cut = []
    for queue in ("1", "0"):
        monkeypatch.setenv("GPAP_QUEUE", queue)
        lines, _, out = run(tmp_path, [c], f"cut{queue}")
        cut.append([answer(out, c.id, call) for call in c.calls])
        for call, got in zip(c.calls, cut[-1]):
            assert got["probed"] == every // 2 and not got["exhausted"], call
            assert lines[c.id, call]["features"]["cut_searches"] == 1
    for one, other in zip(*cut):
        assert diff_arrays(one, other) == []


def test_the_live_engine_ends_as_a_fresh_one(planted):
    """After every step of adding, folding, shortening in place and removing, clauses it was created
    with too, the engine that lived through it answers as one built from the clauses it should now
    have."""
    c, _, _, results, _, out = planted
    live = answer(out, c.id, "update")
    assert live["fresh"].tolist() == [True] * 3
    f = results[c.id, "update"]["features"]
    assert f["shortened"] > 0 and f["removed"] > 0 and f["created_removed"] > 0


def test_what_a_call_reports_is_what_the_report_looks_for(planted):
    """A run in which something never happened warns of it, by the names in FEATURES: each is one
    that its call reports, and nothing a call counts is missing there but the searches cut."""
    c, _, _, results, _, _ = planted
    said = {(name, call) for (_, call), ln in results.items() for name in ln["features"]}
    first = {name: call for name, call in FEATURES.items() if (c.id, call) in results
             and results[c.id, call]["status"] == "ok"}
    assert first.items() <= said
    assert {name for name, _ in said} - {"cut_searches"} <= set(FEATURES)


def test_the_marked_clauses_are_enough(planted):
    """With every clause that vivification left unmarked taken out, it finds the same again, and
    what it found is what it finds without marks."""
    c, _, _, results, _, out = planted
    got = answer(out, c.id, "marks")
    assert got["enough"] and got["placed"] and got["handed"]
    assert results[c.id, "marks"]["features"]["unmarked"] > 0
    assert np.array_equal(got["keep"], answer(out, c.id, "vivify")["keep"])


@pytest.mark.parametrize("kernel", ["scalar", "wave"])
def test_a_mark_is_handed_on_with_either_kernel(tmp_path, monkeypatch, kernel):
    """Which clause sets a literal first is a matter of the kernel's order, and with it which clauses
    are marked. Not here: once 1, 2 and 3 are false, [1, 2, 3, 4] and the formula's first clause
    want 4 both ways, so one sets it and the other conflicts, and both are used. Testing 6 marks
    the added clause that way; it then loses its 4, and what is left has its mark."""
    monkeypatch.setenv("GPAP_KERNEL", kernel)
    c, _ = small(tmp_path, [[1, 2, 3, -4], [1, 2, 3, 4, 5], [1, 2, 3, 4, -5], [6, 7]])
    c.calls, a = ["marks"], dict(np.load(c.inputs))
    a["viv_lits"] = np.array([1, 2, 3, 4, 1, 2, 3, 6] * 2, np.int32)    # the first half is added
    a["viv_off"] = np.arange(0, 17, 4)
    np.savez(c.inputs, **a)
    results, _, out = run(tmp_path, [c])
    assert answer(out, "small", "marks")["handed"]
    assert results["small", "marks"]["features"]["marks_handed"] > 0


@pytest.mark.skipif(OPENCL, reason="the OpenCL backend does not sample")
def test_the_sampled_rows_are_models(planted):
    """Every configuration delivers rows, and each satisfies the formula."""
    c, nv, clauses, results, _, out = planted
    for call in ("sample", "sample_simplified"):
        got = answer(out, c.id, call)
        for config in ("b8", "b1", "s1"):
            rows = np.unpackbits(got[f"rows_{config}"], axis=1)[:, :len(got["cols"])]
            assert len(rows), config
            bit = dict(zip(got["cols"].tolist(), rows[0].tolist()))
            assert len(bit) == nv
            assert all(any(bit[abs(l)] == (l > 0) for l in cl) for cl in clauses), config
        assert results[c.id, call]["features"]["models"] > 0


def test_two_runs_write_the_same_answers(tmp_path):
    """Nothing the gate compares depends on timing: every shape, every call, twice."""
    cases = [make(tmp_path, i, answer="sat" if i % 12 == 2 else "unknown")[0] for i in range(12)]
    (a, _, da), (b, _, db) = run(tmp_path, cases, "a"), run(tmp_path, cases, "b")
    assert a.keys() == b.keys()
    for key in a:
        assert a[key]["status"] == b[key]["status"] != "error", (key, a[key]["message"])
        if a[key]["status"] == "ok":
            x, y = answer(da, *key), answer(db, *key)
            assert x.keys() == y.keys()
            assert all(np.array_equal(x[k], y[k]) for k in x), key


def test_a_formula_that_is_unsat_at_its_root_is_answered(tmp_path):
    """An empty clause conflicts every set, and vivification, which has no answer there, is refused
    with the reason in the notes."""
    c, _, _ = make(tmp_path, 5)
    results, _, out = run(tmp_path, [c])
    assert (answer(out, c.id, "check")["implied"] == -1).all()
    assert results[c.id, "vivify"]["status"] == "refused"
    assert results[c.id, "vivify"]["notes"]["root_conflict"]


def test_the_two_engines_of_an_update_hold_one_formula(tmp_path):
    """The last clause of this file has no closing 0. The library reads it, and the engine that
    `update` builds beside the live one must have it too."""
    cnf = tmp_path / "open.cnf"
    cnf.write_text("p cnf 7 7\n1 2 3 0\n-1 4 5 0\n-2 4 0\n-3 5 6 0\n-4 -5 7 0\n1 6 7 0\n-6 -7\n")
    c = write_case("open", cnf, tmp_path / "inputs", 1)
    c.calls = ["update"]
    _, _, out = run(tmp_path, [c])
    assert answer(out, "open", "update")["fresh"].tolist() == [True] * 3


def test_a_refuted_formula_has_one_answer(tmp_path):
    """Failed literals refute this formula after its clauses are read. Where a refuted root stopped
    depends on the kernel, so it stays out of the answer; and the live engine still ends as a
    fresh one does."""
    cnf = tmp_path / "refuted.cnf"
    cnf.write_text("p cnf 5 8\n1 2 0\n1 -2 0\n-1 3 4 0\n-1 3 -4 0\n-1 -3 4 0\n-1 -3 -4 0\n"
                   "4 5 0\n4 -5 0\n")
    c = write_case("refuted", cnf, tmp_path / "inputs", 1)
    results, _, out = run(tmp_path, [c])
    fix = answer(out, "refuted", "fixpoint")
    assert fix["unsat"] and fix["root"].size == 0
    live = answer(out, "refuted", "update")
    assert live["fresh"].tolist() == [True] * 3 and live["fixed"].tolist() == [-1] * 3


def test_a_unit_that_refuted_the_live_engine_can_go_again(tmp_path):
    """Vivification shortens clauses here to units that refute the formula, and the next step
    removes some of them. The engine stays refuted (gpap.h), so a fresh one, which never had them,
    is no measure of it."""
    c, _, _ = make(tmp_path, 647, seed=2, calls=["update"])
    _, _, out = run(tmp_path, [c])
    assert answer(out, c.id, "update")["fresh"].tolist() == [True] * 3


def test_a_literal_the_live_engine_keeps_is_given_to_the_fresh_one(tmp_path):
    """Vivification proves x here, the next step removes the clause that says so, and only the step
    after refutes the formula. An engine keeps what it has fixed (gpap.h), x with it, so a fresh one
    that is not told of x is no measure of it."""
    x, u, v, p, q, w, r, s, y, z = range(1, 11)
    clauses = [[x, u, v], [-x, u, v, p], [-x, u, v, -p], [-u, v, q], [-u, v, -q], [-v, -w, r],
               [-v, -w, -r], [-v, w, s], [-v, w, -s], [y, z]]
    cnf = tmp_path / "kept.cnf"
    cnf.write_text("p cnf 10 10\n" + "".join(" ".join(map(str, c + [0])) + "\n" for c in clauses))
    c = write_case("kept", cnf, tmp_path / "inputs", 1)
    c.calls = ["update"]
    a = dict(np.load(c.inputs))
    a["add_lits"], a["add_off"] = np.array([x, u, v, y, z, y, z], np.int32), np.array([0, 3, 5, 7])
    a["add_step"], a["live_probes"] = np.array([0, 1, 2, 3]), np.array([[w]], np.int32)
    a["drop"], a["drop_step"] = np.zeros(0, np.int64), np.zeros(4, np.int64)
    np.savez(c.inputs, **a)
    _, _, out = run(tmp_path, [c])
    live = answer(out, "kept", "update")
    assert live["fresh"].tolist() == [True] * 3 and live["fixed"][-1] == -1, live


def small(tmp_path, clauses, answer="unknown"):
    """A case on a formula written out in a test, and what the reference says of it."""
    nv = max(abs(l) for c in clauses for l in c)
    cnf = tmp_path / "small.cnf"
    cnf.write_text(f"p cnf {nv} {len(clauses)}\n"
                   + "".join(" ".join(map(str, c + [0])) + "\n" for c in clauses))
    return write_case("small", cnf, tmp_path / "inputs", 1, answer=answer), Oracle(nv, clauses)


def test_a_width_is_mined_on_what_the_one_before_it_found(tmp_path, monkeypatch):
    """1 or 2 follows from the first two clauses, and only an engine that has been given it finds
    that not 1, 4 and 5 conflict. Skipping that step loses clauses silently, and shows here."""
    from gpap.engine import LiteralProbe
    c, o = small(tmp_path, [[1, 2, 3], [1, 2, -3], [-2, -4, 6], [-2, -5, -6]])
    right = worker.mine(worker.Context(c))
    assert [1, 2, 0] in right["clauses"].tolist() and [-5, -4, 1] in right["clauses"].tolist()
    assert right["exhausted"].all() and o.check("mine", np.load(c.inputs), right) == []
    monkeypatch.setattr(LiteralProbe, "add_clauses", lambda self, clauses: None)
    assert diff_arrays(right, worker.mine(worker.Context(c)))


def test_mining_fits_the_host_on_many_variables(tmp_path):
    """300,000 variables, and nearly every triple tried conflicts. Mining reads back a whole
    assignment for each of their literals, 168 GB with the bound that small formulas get."""
    c, _, _ = make(tmp_path, 707, seed=7, calls=["mine"])
    results, _, _ = run(tmp_path, [c])
    assert results[c.id, "mine"]["status"] == "ok", results[c.id, "mine"]["message"]


def test_a_search_that_was_cut_says_so(planted, monkeypatch):
    """Triples are mined under a bound on their number, and `exhausted` tells a caller that there may
    be more. One that said "complete" would still list the right clauses."""
    from gpap.engine import ProbeResult
    c = planted[0]
    right = answer(planted[-1], c.id, "mine")
    assert right["exhausted"].tolist() == [True, True, False]
    monkeypatch.setattr(ProbeResult, "exhausted", True)
    assert [d.field for d in diff_arrays(right, worker.mine(worker.Context(c)))] == ["exhausted"]


@pytest.mark.skipif(OPENCL, reason="the OpenCL backend does not sample")
def test_the_rows_of_a_simplified_formula_are_models_of_the_whole(tmp_path, monkeypatch):
    """2 is always 1's opposite and 5 is settled: the sampler leaves both out and writes them back
    from what it kept. Written back with the wrong sign, a row is no model."""
    from gpap.sampling.sampler import GPUSampler
    c, o = small(tmp_path, [[1, 2], [-1, -2], [2, 3, 4], [1, -3, 6], [5]], answer="sat")
    right, a = worker.sample_simplified(worker.Context(c)), np.load(c.inputs)
    assert sorted(right["cols"].tolist()) == [1, 2, 3, 4, 5, 6]
    assert o.check("sample_simplified", a, right) == []
    real = GPUSampler._fill_projection
    monkeypatch.setattr(GPUSampler, "_fill_projection", lambda self, raw, plan, n=None: real(
        self, raw, {**plan, "flip": 0 * plan["flip"]}, n))
    assert o.check("sample_simplified", a, worker.sample_simplified(worker.Context(c)))


def test_the_encoders_answer(tmp_path):
    """A circuit's CNF, literal by literal, and the same circuit unrolled further is another."""
    path = os.path.join(BENCH_DIR, "seq", "b01.bench")
    lits = []
    for cycles in (2, 3):
        c, _, _ = make(tmp_path, 0, calls=["encode"])
        c.id, c.circuit = f"repo:b01x{cycles}", [path, cycles]
        results, _, out = run(tmp_path, [c], f"o{cycles}")
        assert results[c.id, "encode"]["status"] == "ok"
        a = answer(out, c.id, "encode")
        assert a["off"][-1] == len(a["lits"]) and np.abs(a["lits"]).max() <= a["variables"]
        lits.append(len(a["lits"]))
    assert 0 < lits[0] < lits[1]


def test_a_call_this_version_does_not_know_is_reported(tmp_path):
    """An older side given a newer call says so and goes on with the next."""
    c, _, _ = make(tmp_path, 0, calls=["check_backwards", "check"])
    results, _, _ = run(tmp_path, [c])
    assert results[c.id, "check_backwards"]["status"] == "unknown"
    assert results[c.id, "check"]["status"] == "ok"


def test_a_file_that_is_not_there_is_an_error_not_a_refusal(tmp_path):
    """Only a refusal by gpap's own rules may count as one; anything else is an error."""
    c, _, _ = make(tmp_path, 0, calls=["check"])
    c.cnf = str(tmp_path / "gone.cnf")
    results, _, _ = run(tmp_path, [c])
    assert results[c.id, "check"]["status"] == "error"
