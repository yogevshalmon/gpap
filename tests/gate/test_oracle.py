"""The gate's reference check (gpap/gate/oracle.py): right answers pass and one wrong item is caught
and named, call by call. The right answers are made here from `ref_bcp`, written apart from the
propagator the oracle runs on. Then what the driver does with a difference, and saved cases."""
import json
from pathlib import Path

import numpy as np
import pytest

from gpap.gate import oracle as gate_oracle
from gpap.gate import run as gate_run
from gpap.gate.cases import split, write_case
from gpap.gate.generate import random_formula
from gpap.gate.oracle import Oracle, own_word, save_case
from gpap.gate.reference import lit_idx, ref_bcp, ref_prefix, ref_walk
from gpap.gate.run import Options, choose, write
from gpap.gate.worker import _hash_rows
from tests.conftest import REPO_ROOT
from tests.gate.test_run import gated, no_saved, side  # noqa: F401  (fixtures)

SEED, CASE = 1, 2           # the planted shape: satisfiable, with failed literals to find


def cnf_file(path, nv, clauses):
    path.write_text(f"p cnf {nv} {len(clauses)}\n"
                    + "".join(" ".join(map(str, c + [0])) + "\n" for c in clauses))
    return path


@pytest.fixture(scope="module")
def formula(tmp_path_factory):
    """(variables, clauses, inputs, the root's literals) of one small case."""
    tmp = tmp_path_factory.mktemp("oracle")
    _, nv, clauses = random_formula(SEED, CASE)
    c = write_case("random:1:2", cnf_file(tmp / "f.cnf", nv, clauses), tmp, SEED, answer="sat")
    a = dict(np.load(c.inputs))
    # Fewer items than a run has, so that `ref_bcp` can answer every one of them here.
    a["check_off"] = a["check_off"][:301]
    a["rows_n"] = np.int64(120)
    a["apply_dec"] = a["apply_dec"][:50]
    a["viv_off"] = a["viv_off"][:61]
    return nv, clauses, a, ref_bcp(clauses, [])[1]


def implied(clauses, root, s):
    d = [lit_idx(l) for l in s]
    conflict, assigned = ref_bcp(clauses, d)
    return -1 if conflict else len(assigned - root - set(d))


def counted(clauses, s):
    """The literals of each clause that `s` and what follows from it leave unfalsified."""
    conflict, assigned = ref_bcp(clauses, [lit_idx(l) for l in s])
    return [0 if conflict else sum(lit_idx(-l) not in assigned for l in set(c)) for c in clauses]


def right_answer(call, nv, clauses, a, root):
    """What a correct engine answers, for the items the oracle will look at (`among`)."""
    sets = split(a["check_lits"], a["check_off"])
    if call == "check":
        return {"implied": np.array([implied(clauses, root, s) for s in sets])}
    if call == "rows":
        n, row = 120, np.zeros((120, 2 * nv), dtype=np.int8)
        flags = np.array([implied(clauses, root, s) for s in sets[:n]])
        for i, s in enumerate(sets[:n]):
            row[i, sorted(ref_bcp(clauses, [lit_idx(l) for l in s])[1])] = 1
        counts = np.array([counted(clauses, s) for s in sets[:n]], dtype=np.int32)
        return {"implied": flags, "assignment": _hash_rows(row, flags == -1),
                "counts": _hash_rows(counts, flags == -1)}
    if call == "probe1":
        free = [l for v in range(1, nv + 1) for l in (v, -v)
                if lit_idx(l) not in root and lit_idx(-l) not in root]
        bad = sorted(l for l in free if ref_bcp(clauses, [lit_idx(l)])[0])
        return {"conflicting": np.array(bad, dtype=np.int32).reshape(-1, 1),
                "probed": np.int64(len(free)), "exhausted": np.bool_(True)}
    if call in ("vivify", "marks"):
        keep = []
        for c in split(a["viv_lits"], a["viv_off"]):
            left = ref_walk(clauses, c)[0]
            keep += [l in left for l in c]
        return {"keep": np.array(keep), **(dict.fromkeys(("enough", "placed", "handed"), np.bool_(True))
                                           if call == "marks" else {})}
    if call == "vivify_prefix":
        keep = []
        for c in split(a["viv_lits"], a["viv_off"]):
            left = ref_prefix(clauses, c)[0]
            keep += [l in left for l in c]
        return {"keep": np.array(keep)}
    if call in ("fixpoint", "mine"):
        now, units, moved = [list(c) for c in clauses], [], True
        while moved:
            moved = False
            at = ref_bcp(now, [])[1]
            for l in range(2 * nv):
                if l not in at and l ^ 1 not in at and ref_bcp(now, [l])[0]:
                    u = -(l // 2 + 1) if l % 2 == 0 else l // 2 + 1
                    now.append([u])
                    units.append(u)
                    moved = True
                    at = ref_bcp(now, [])[1]
        assert units, "the case has no failed literal, so it shows nothing here"
        if call == "mine":
            return {"clauses": np.array([[u, 0, 0] for u in units], dtype=np.int32),
                    "exhausted": np.array([True, False, False])}
        lits = sorted((l // 2 + 1) * (1 - 2 * (l % 2)) for l in at)
        return {"root": np.array(lits), "failed": np.array(units), "unsat": np.bool_(False),
                "exhausted": np.bool_(True)}
    if call == "sample":
        from pysat.solvers import Solver
        with Solver(name="cadical195", bootstrap_with=clauses) as s:
            assert s.solve()
            m = set(s.get_model())
        bits = np.array([[v in m for v in range(1, nv + 1)]] * 3, dtype=np.uint8)
        return {"cols": np.arange(1, nv + 1),
                **{f"count_{c}": np.int64(3) for c in ("b8", "b1", "s1")},
                **{f"rows_{c}": np.packbits(bits, axis=1) for c in ("b8", "b1", "s1")}}
    return {"fresh": np.array([True, True, True]), "implied": np.zeros((3, 300))}


def spoil(call, right, nv):
    """The same answer with one item wrong."""
    out = {k: np.array(v) for k, v in right.items()}
    if call == "check":
        i = int(np.flatnonzero(out["implied"] >= 0)[0])
        out["implied"][i] = -1
    elif call == "rows":
        out["assignment"][int(np.flatnonzero(out["implied"] >= 0)[0])] ^= np.uint64(1)
    elif call == "probe1":
        out["conflicting"] = out["conflicting"][1:]
    elif call.startswith("vivify") or call == "marks":
        out["keep"][int(np.argmax(out["keep"]))] = False
    elif call == "fixpoint":
        out["root"] = out["root"][1:]
    elif call == "mine":
        out["clauses"] = np.vstack([-out["clauses"][:1], out["clauses"][1:]])
    elif call == "sample":
        out["rows_b1"] = ~out["rows_b1"]
    else:
        out["fresh"][1] = False
    return out


@pytest.mark.parametrize("call", ["check", "rows", "probe1", "vivify", "vivify_prefix", "fixpoint",
                                  "mine", "sample", "update", "marks"])
def test_the_oracle_passes_the_right_answer_and_names_a_wrong_item(formula, call, monkeypatch):
    """Both directions for each call: an oracle that never complains, or always does, checks
    nothing."""
    nv, clauses, a, root = formula
    monkeypatch.setattr(gate_oracle, "ITEMS", 10_000)       # look at everything there is
    right = right_answer(call, nv, clauses, a, root)
    o = Oracle(nv, clauses)
    assert o.can_check(call)
    assert o.check(call, a, right) == []
    found = o.check(call, a, spoil(call, right, nv))
    assert len(found) == 1 and found[0], found


@pytest.mark.parametrize("call", ["check", "rows", "apply", "probe1", "vivify", "vivify_prefix",
                                  "fixpoint", "mine", "sample", "update", "marks"])
def test_an_answer_that_lost_its_items_is_wrong(formula, call):
    """An engine that answered nothing has nothing wrong in what it answered: the oracle knows how
    many answers there should be, and that this formula has units to mine."""
    nv, clauses, a, root = formula
    if call == "apply":
        right = {"implied": np.zeros(50), "assignment": np.zeros(50), "counts": np.zeros(50),
                 "after": np.zeros(300)}
    else:
        right = right_answer(call, nv, clauses, a, root)
    o = Oracle(nv, clauses, sampled=True)
    for name in (k for k, v in right.items() if np.ndim(v) and k != "failed"):
        found = o.check(call, a, {**right, name: np.asarray(right[name])[:0]})
        assert found, f"{name} is empty and nothing is wrong"
        assert (call, name) != ("mine", "clauses") or "must hold" in found[0]


def test_a_call_that_says_nothing_of_itself_is_wrong():
    """On a formula too large for the reference this is all that is read of it."""
    said = {"enough": np.True_, "placed": np.True_, "handed": np.True_}
    assert own_word("marks", said) == [] == own_word("update", {"fresh": np.array([True] * 3)})
    for name in said:
        assert own_word("marks", {k: v for k, v in said.items() if k != name})
    assert own_word("update", {}) and own_word("update", {"fresh": np.array([], dtype=bool)})
    assert own_word("check", {}) == []


def test_nothing_to_vivify_is_no_refusal():
    """The library answers a call of no clauses on a refuted formula too: there is nothing it could
    refuse. With a clause to vivify it must."""
    a = {"viv_lits": np.zeros(0, np.int32), "viv_off": np.zeros(1, np.int64), "check_off": [0],
         "rows_n": 0, "apply_dec": []}
    o, none = Oracle(1, [[-1], [1]]), {"keep": np.zeros(0, dtype=bool)}
    assert o.check("vivify", a, none) == []
    one = {**a, "viv_lits": np.array([1]), "viv_off": np.array([0, 1])}
    assert "refuse" in o.check("vivify", one, {"keep": np.array([True])})[0]


def test_what_a_call_says_of_itself_is_read(formula):
    """`marks` and `update` hold their engine to itself: an answer that says it failed is wrong,
    however right the rest of it is."""
    nv, clauses, a, root = formula
    for call, name in (("marks", "enough"), ("marks", "placed"), ("marks", "handed"),
                       ("update", "fresh")):
        right = right_answer(call, nv, clauses, a, root)
        assert Oracle(nv, clauses).check(call, a, right) == []
        assert Oracle(nv, clauses).check(call, a, {**right, name: ~right[name]}), name
        silent = {k: v for k, v in right.items() if k != name}
        assert Oracle(nv, clauses).check(call, a, silent) == [f"{name}: not in the answer"]


def test_the_oracle_reads_what_a_used_engine_answers(formula, monkeypatch):
    """A plain launch's own rows can be right and the sets checked after it wrong: rows still
    called clean show nowhere else."""
    nv, clauses, a, root = formula
    monkeypatch.setattr(gate_oracle, "ITEMS", 10_000)
    dec = [[(1 - 2 * (x & 1)) * (x // 2 + 1) for x in r if x >= 0] for r in a["apply_dec"]]
    flags, row = np.array([implied(clauses, root, s) for s in dec]), np.zeros((50, 2 * nv), np.int8)
    for i, s in enumerate(dec):
        row[i, sorted(ref_bcp(clauses, [lit_idx(l) for l in s])[1])] = 1
    counts = np.array([counted(clauses, s) for s in dec], dtype=np.int32)
    right = {"implied": flags, "assignment": _hash_rows(row, flags == -1),
             "counts": _hash_rows(counts, flags == -1),
             "after": right_answer("check", nv, clauses, a, root)["implied"]}
    o = Oracle(nv, clauses)
    assert o.check("apply", a, right) == []
    right["after"][7] += 1
    found, = o.check("apply", a, right)
    assert "plain launch had used" in found and "set 7" in found
    monkeypatch.setattr(gate_oracle, "ITEMS", 0)
    assert o.check("apply", a, right) == [] and o.check("apply", a, right, also=[7]) == [found]


def test_the_oracle_reads_the_satisfied_counts(formula, monkeypatch):
    """The assignment of a row can be right and the counts beside it wrong: two versions that share
    the slip agree, and only the reference can say so."""
    nv, clauses, a, root = formula
    monkeypatch.setattr(gate_oracle, "ITEMS", 10_000)
    right = right_answer("rows", nv, clauses, a, root)
    right["counts"][int(np.flatnonzero(right["implied"] >= 0)[0])] ^= np.uint64(1)
    found, = Oracle(nv, clauses).check("rows", a, right)
    assert "count" in found


def test_mined_clauses_are_a_set(formula):
    """gpap.h promises no order for what a sweep finds: a unit that follows only once another is
    known may be listed before it, and one that never does is still named."""
    clauses = [[1, 2], [1, -2], [-1, 3, 4], [-1, 3, -4], [5, 6, 7]]
    o, a = Oracle(7, clauses), formula[2]

    def check(*found):
        return o.check("mine", a, {"clauses": np.array([c + [0] * (3 - len(c)) for c in found]),
                                   "exhausted": np.array([True, True, True])})
    for units in ([[1], [3]], [[3], [1]]):
        assert check(*units) == [], units
        assert "[5]" in check([5], *units)[0]
        assert "[5, 6]" in check(*units, [5, 6])[0]


def test_a_mined_triple_may_lean_on_a_mined_pair(formula):
    """The third width is mined on an engine that was given the second's clauses, so a triple can
    follow from a pair that does not follow from it. Alone, neither excuses the other."""
    clauses = [[1, 2, 3], [1, 2, -3], [-1, 4, 5, 6], [-1, 4, 5, -6]]
    o, a = Oracle(6, clauses), formula[2]
    some = {"exhausted": np.array([True, True, False])}
    assert o.check("mine", a, {**some, "clauses": np.array([[1, 2, 0], [2, 4, 5]])}) == []
    assert "[2, 4, 5]" in o.check("mine", a, {**some, "clauses": np.array([[2, 4, 5]])})[0]


@pytest.mark.parametrize("call", ["probe1", "fixpoint", "mine"])
def test_a_search_that_misreports_its_end_is_wrong(formula, call):
    """A caller concludes from `exhausted` that nothing else fails. Two versions that both say so
    after a cut, or never say so, agree with each other."""
    nv, clauses, a, root = formula
    right = right_answer(call, nv, clauses, a, root)
    found, = Oracle(nv, clauses).check(call, a, {**right, "exhausted": ~right["exhausted"]})
    assert "complete" in found


def test_an_answer_the_oracle_cannot_read_is_wrong_not_a_crash(formula):
    """The report holds everything else the run found: a malformed answer is one more line in it."""
    nv, clauses, a, root = formula
    o = Oracle(nv, clauses)
    right = right_answer("sample", nv, clauses, a, root)
    for gone in ("rows_b1", "count_s1", "cols"):
        assert o.check("sample", a, {k: v for k, v in right.items() if k != gone}), gone
    found, = o.check("probe1", a, {"conflicting": np.zeros(4), "exhausted": np.bool_(True)})
    assert "could not" in found


def test_a_formula_refuted_by_its_units_is_not_vivified(formula, tmp_path):
    """gpap.h refuses vivification there, so an answer is wrong whatever it says; and where the
    units do not conflict, a refusal that claims they do is."""
    nv, clauses, a, root = formula
    keep = {"keep": np.ones(int(a["viv_off"][-1]), dtype=bool)}
    refuted, sound = Oracle(nv, [*clauses, []]), Oracle(nv, clauses)
    for call in ("vivify", "vivify_prefix"):
        assert "refuse" in refuted.check(call, a, keep)[0]
        assert refuted.refused(call) == [] and "conflict" in sound.refused(call)[0]


def test_a_sampler_without_a_model_is_wrong(formula):
    """Where the sampler is known to find one: a configuration may find none there, and all three
    finding none is what a broken sampler looks like. On any other formula it may find none: it
    promises that its rows are models, not that it has one."""
    nv, clauses, a, root = formula
    right = right_answer("sample", nv, clauses, a, root)
    o = Oracle(nv, clauses, sampled=True)
    none = lambda c: {f"rows_{c}": right[f"rows_{c}"][:0], f"count_{c}": np.int64(0)}  # noqa: E731
    assert o.check("sample", a, {**right, **none("b8"), **none("b1")}) == []
    nothing = {**right, **none("b8"), **none("b1"), **none("s1")}
    found, = o.check("sample", a, nothing)
    assert "no model" in found
    assert Oracle(nv, clauses).check("sample", a, nothing) == []


def test_where_the_sampler_has_to_find_a_model(tmp_path, monkeypatch):
    """The random formulas made around a model, and the kept circuits. A formula kept with --save
    is replayed in every later run, and may be one that the sampler never finds a model of."""
    planted = write(choose(Options(which="none", only="random:1:2"))[0][0], tmp_path)
    kept = {p.id: write(p, tmp_path) for p in choose(Options(which="none", random_n=0))[0]}
    none = {"cols": np.arange(3), **{f"count_{c}": np.int64(0) for c in gate_oracle.CONFIGS},
            **{f"rows_{c}": np.zeros((0, 1), np.uint8) for c in gate_oracle.CONFIGS}}

    def wrong(case):
        return gate_oracle.read_oracle(case).check("sample", np.load(case.inputs), none)
    assert wrong(planted) and wrong(kept["saved:every-gate"])
    save_case(planted, "hard", 1, "nothing", tmp_path / "kept")
    monkeypatch.setattr(gate_run, "saved_dir", lambda: tmp_path / "kept")
    saved = write(choose(Options(which="none", random_n=0))[0][0], tmp_path)
    assert "sample" in saved.calls and wrong(saved) == []


def test_a_refusal_is_checked_like_an_answer(gated):  # noqa: F811
    """With nothing to compare with, a side that refuses vivification because "the units conflict"
    is not taken at its word."""
    r = gated(None, {"behave": """
        if call == 'vivify': status, code, notes = 'refused', 5, {'root_conflict': True}
    """}, oracle=True, only="random:1:0")
    assert "vivify" in r.text and r.exit_code == 1 and "by the reference they do not" in r.text


def test_the_oracle_looks_at_the_items_it_is_pointed_to(formula):
    """A sampled check would miss one wrong set in thousands; the item where two sides differ is
    always looked at."""
    nv, clauses, a, root = formula
    right = right_answer("check", nv, clauses, a, root)
    o = Oracle(nv, clauses)
    seen = {i for i in range(300)
            if o.check("check", a, {"implied": np.where(np.arange(300) == i, 99, right["implied"])})}
    missed = min(set(range(300)) - seen)
    spoiled = {"implied": np.where(np.arange(300) == missed, 99, right["implied"])}
    assert not o.check("check", a, spoiled) and o.check("check", a, spoiled, also=[missed])


def test_a_difference_that_does_not_repeat_is_said(gated):  # noqa: F811
    """A side that answers differently the second time is not a change to blame: the report says
    which side it is."""
    flaky = {"behave": "value = int(call == 'check' and 'again' not in str(out))"}
    r = gated({}, flaky)
    assert r.exit_code == 1 and "does not repeat" in r.text and "new" in r.text
    steady = {"behave": "value = int(call == 'check')"}
    r = gated({}, steady)
    assert "does not repeat" not in r.text and "the same on a second run" in r.text


def test_a_saved_case_comes_back_with_its_inputs(tmp_path, monkeypatch):
    """A failure is kept as its formula and its seed, and every later run gets it as it was, by the
    name it was saved under."""
    kept = tmp_path / "kept"
    pick, = choose(Options(which="none", only="random:4:7"))[0]
    case = write(pick, tmp_path / "a")
    paths = save_case(case, "queue-lost-a-set", 4, "check: set 3", kept)
    assert sorted(p.name for p in paths) == ["queue-lost-a-set.cnf.xz", "queue-lost-a-set.json"]
    assert "check: set 3" in json.loads(paths[1].read_text())["showed"]
    monkeypatch.setattr(gate_run, "saved_dir", lambda: kept)
    saved, = choose(Options(which="none", random_n=0))[0]
    assert saved.id == "saved:queue-lost-a-set"
    again = write(saved, tmp_path / "b")
    a, b = np.load(case.inputs), np.load(again.inputs)
    assert all(np.array_equal(a[k], b[k]) for k in a.files) and again.calls == case.calls
    with pytest.raises(ValueError, match="already"):
        save_case(case, "queue-lost-a-set", 4, "again", kept)


def test_a_circuit_is_not_saved_as_a_formula(tmp_path):
    """Its CNF alone would lose what the encoder call needs, and it is in the repository already."""
    pick, = choose(Options(which="none", only="repo:div"))[0]
    case = write(pick, tmp_path)
    with pytest.raises(ValueError, match="circuit"):
        save_case(case, "div", 1, "encode", tmp_path)


def test_the_kept_cases_are_well_formed(tmp_path):
    """Every case kept in the repository has its two files and says what it showed."""
    kept = Path(REPO_ROOT) / "tests" / "test_data" / "gate"
    names = {p.name.split(".")[0] for p in kept.iterdir() if p.name != "README.md"}
    assert names, "the first kept case is the one this list was made for"
    picks = {p.id: p for p in choose(Options(which="none", random_n=0))[0]}
    assert set(picks) == {f"saved:{n}" for n in names}
    for name in names:
        about = json.loads((kept / f"{name}.json").read_text())
        assert about["showed"] and isinstance(about["seed"], int)
        case = write(picks[f"saved:{name}"], tmp_path)
        circuit = not (kept / f"{name}.cnf.xz").is_file()
        assert circuit == ("cycles" in about) == (case.circuit is not None) == ("encode" in case.calls)
