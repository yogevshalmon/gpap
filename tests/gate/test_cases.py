"""The gate's cases (gpap/gate/cases.py): the inputs both sides read. What they hold has to be legal
for the calls that take them, the same for the same formula and seed, and small enough to run."""
import glob
import os
import random
import re
from pathlib import Path

import numpy as np
import pytest

from gpap.gate import oracle
from gpap.gate.cases import (CALLS, LIST_CLAUSES, PROBE_WORK, Case, most_literals, read_flat, split,
                             write_case)
from gpap.gate.formulas import entries
from gpap.gate.generate import random_cnf, random_formula
from gpap.gate.reference import lit_idx, ref_bcp
from tests.conftest import REPO_ROOT, TEST_DATA_DIR

CNFS = sorted(glob.glob(os.path.join(TEST_DATA_DIR, "*.cnf"))) + [
    os.path.join(REPO_ROOT, "benchmarks", "sampling", "10.sk_1_46.cnf"),
    os.path.join(REPO_ROOT, "benchmarks", "sampling", "35.sk_3_52.cnf")]


def write_cnf(path, nv, clauses):
    path.write_text(f"p cnf {nv} {len(clauses)}\n"
                    + "".join(" ".join(map(str, c + [0])) + "\n" for c in clauses))
    return path


@pytest.mark.core
@pytest.mark.parametrize("path", CNFS, ids=os.path.basename)
def test_the_drivers_reader_agrees_with_the_engines_parser(path):
    """The inputs are drawn from what `read_flat` read, and the engine runs on what its own parser
    read: the same clauses, or a set would be checked against another formula."""
    from gpap.engine import read_dimacs
    nv, lits, off = read_flat(path)
    want_nv, want, _ = read_dimacs(path)
    assert nv == want_nv
    assert [sorted(set(c)) for c in split(lits, off)] == [sorted(c) for c in want]


def test_the_reader_takes_dimacs_as_people_write_it(tmp_path):
    """Comments anywhere, several clauses on a line, one over several lines, an empty clause, and
    the `%` that ends a SATLIB file with a stray 0 after it."""
    p = tmp_path / "odd.cnf"
    p.write_text("c head\nc ind 1 2 0\np cnf 7 5\n1 -2 0 3 0\n4\n 5\n-6 0\nc inside\n0\n2 0\n%\n0\n")
    nv, lits, off = read_flat(p)
    assert nv == 7 and split(lits, off) == [[1, -2], [3], [4, 5, -6], [], [2]]


def test_inputs_depend_on_the_formula_and_the_seed_alone(tmp_path):
    """A case replayed later, or by another driver, gets the inputs it had."""
    _, nv, clauses = random_formula(1, 0)
    cnf = write_cnf(tmp_path / "f.cnf", nv, clauses)
    arrays = []
    for d, seed in (("a", 5), ("b", 5), ("c", 6)):
        c = write_case("random:1:0", cnf, tmp_path / d, seed)
        arrays.append(dict(np.load(c.inputs)))
    same = [np.array_equal(arrays[0][k], arrays[1][k]) for k in arrays[0]]
    assert arrays[0].keys() == arrays[1].keys() and all(same)
    assert not np.array_equal(arrays[0]["check_lits"], arrays[2]["check_lits"])


def test_the_sets_are_what_a_checker_takes(tmp_path):
    """Assumption sets name each variable once and stay in range, and there are more of them than
    the engine has rows, or its queue would not start."""
    _, nv, clauses = random_formula(1, 4)
    a = np.load(write_case("random:1:4", write_cnf(tmp_path / "f.cnf", nv, clauses), tmp_path,
                           1).inputs)
    sets = split(a["check_lits"], a["check_off"])
    assert len(sets) == 20_000
    odd, sets = sets[:3], sets[3:]
    assert odd[0] == [] and odd[1][0] == odd[1][1] and odd[2][0] == -odd[2][1], \
        "gpap.h also says what an empty set, a repeated literal and a contradiction do"
    assert {len(s) for s in sets} == set(range(1, 9))
    assert all(len({abs(l) for l in s}) == len(s) for s in sets)
    assert 1 <= np.abs(a["check_lits"]).min() and np.abs(a["check_lits"]).max() <= nv
    t = np.abs(a["triples"])
    assert (t[:, 0] != t[:, 1]).all() and (t[:, 1] != t[:, 2]).all() and (t[:, 0] != t[:, 2]).all()
    d = a["apply_dec"]
    assert d.shape[1] == 8 and d.max() < 2 * nv and d.min() >= -1


@pytest.mark.parametrize("i", [0, 1, 2, 4, 7, 9])
def test_every_clause_to_shorten_or_add_is_implied(tmp_path, i):
    """Vivification and a clause added to a live engine are defined on implied clauses only: the
    negation of each one given propagates to a conflict in the reference."""
    _, nv, clauses = random_formula(2, i)
    a = np.load(write_case(f"random:2:{i}", write_cnf(tmp_path / "f.cnf", nv, clauses), tmp_path,
                           1).inputs)
    for name in ("viv", "add"):
        given = split(a[f"{name}_lits"], a[f"{name}_off"])
        assert given
        for c in random.Random(0).sample(given, min(30, len(given))):
            assert ref_bcp(clauses, [lit_idx(-l) for l in c])[0], c
            assert len({abs(l) for l in c}) == len(c)


@pytest.mark.core
def test_no_clause_to_add_is_longer_than_the_engine_takes(tmp_path):
    """The number of variables fixes how many literals an int32 word counts, and an engine on that
    word refuses a longer clause later on (gpap_packed_shift, gpap_engine_add_clauses). A clause
    of the formula that nearly fills it is therefore not made longer, and a short one still is."""
    from gpap.engine._core import load
    for nv in (3, 127, 128, 5_000, 4_194_303, 4_194_304, 8_388_607, 8_388_608, 40_000_000):
        most, shift = most_literals(nv), load().gpap_packed_shift
        assert shift(nv, most) < 32 == shift(nv, most + 1), nv
    nv, long = 5_000_000, most_literals(5_000_000)
    cnf = write_cnf(tmp_path / "f.cnf", nv, [list(range(1, long)), list(range(1, long + 1)), [7, 8, 9]])
    a = np.load(write_case("x", cnf, tmp_path, 1).inputs)
    for name in ("viv", "add"):
        assert sorted(np.diff(a[f"{name}_off"]).tolist()) == [5, long, long]


@pytest.mark.parametrize("i", [0, 2, 4, 5])
def test_the_clauses_to_drop_are_the_formulas_own(tmp_path, i):
    """`update` names clauses the engine was created with by their ids, the positions among those
    that are not empty (gpap.h): each one once, some at every step, and never most of them."""
    _, nv, clauses = random_formula(1, i)
    a = np.load(write_case(f"random:1:{i}", write_cnf(tmp_path / "f.cnf", nv, clauses), tmp_path,
                           1).inputs)
    held = sum(1 for c in clauses if c)
    drop, step = a["drop"], a["drop_step"]
    assert len(set(drop.tolist())) == len(drop) and 0 <= drop.min() and drop.max() < held
    assert step[0] == 0 and step[-1] == len(drop) <= held / 4 and (np.diff(step) > 0).all()
    assert len(step) == len(a["add_step"])


def test_a_large_formula_keeps_what_it_can_afford(tmp_path, monkeypatch):
    """Size takes away the calls that hold the formula in Python lists or need many rows, never
    checking, probing, vivification or a change of the clauses, but it bounds the probes of every
    literal; an unsatisfiable formula is not sampled."""
    rng = random.Random(1)
    cnf = write_cnf(tmp_path / "f.cnf", 300, random_cnf(rng, 300, 900, kmin=3, kmax=3))
    case = write_case("x", cnf, tmp_path, 1, answer="sat")
    small = case.calls
    assert set(small) == set(CALLS) - {"encode"} and np.load(case.inputs)["max_probes"] == 0
    assert "sample" not in write_case("x", cnf, tmp_path, 1, answer="unsat").calls
    monkeypatch.setattr("gpap.gate.cases.LIST_CLAUSES", 100)
    monkeypatch.setattr("gpap.gate.cases.SAMPLE_CLAUSES", 100)
    case = write_case("x", cnf, tmp_path, 1, answer="sat")
    assert set(small) - set(case.calls) == {"mine", "sample", "sample_simplified"}
    assert np.load(case.inputs)["max_probes"] == PROBE_WORK // 900
    circuit = write_case("x", cnf, tmp_path, 1, circuit=("c.aig", 3))
    assert "encode" in circuit.calls and circuit.circuit == ["c.aig", 3]


def test_the_probe_bound_leaves_what_it_must():
    """The reference takes every search for complete, so no formula it reads may have a bound. One
    within a queued launch would leave a sweep of several launches untested on the largest formula.
    And the deepest fixpoint of the quick set, which is in it for its folds, runs to its end: it
    asks 13.8 million probes."""
    assert oracle.CLAUSES <= LIST_CLAUSES
    deep, = (e for e in entries("quick") if "folds in one fixpoint" in e.why)
    assert PROBE_WORK // deep.clauses > 2 * 13_838_693
    source = Path(REPO_ROOT, "cpp", "src", "gpap_internal.hpp").read_text()
    jobs = re.search(r"kQueueMaxJobs = 1 << (\d+)", source)
    assert PROBE_WORK // max(e.clauses for e in entries("wide")) > 1 << int(jobs.group(1))


def test_a_case_survives_the_manifest():
    """The driver writes cases as JSON and each side's worker reads them back, an older side a
    newer driver's too."""
    c = Case("a", "f.cnf", "i.npz", ["check"], "sat", ["c.aig", 3], 7)
    assert Case.from_dict(c.as_dict()) == c
    assert Case.from_dict({**c.as_dict(), "added_later": 1}) == c
