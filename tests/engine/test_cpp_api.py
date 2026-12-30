"""The C++ tier-1 API (`gpap::Sampler`, `gpap::AssumptionChecker`, `gpap::Prober`), the
tier-2 `gpap::Engine` calls that have an example (`check_sets`, `vivify`) and the raw C ABI,
tested by running the built example binaries and checking their output against the reference
BCP. Skipped unless the examples are built (scripts/build_core.sh).
"""
import os
import random
import re
import subprocess
from pathlib import Path

import pytest

from tests.reference.bcp import lit_idx, ref_bcp
from tests.reference.vivify import ref_prefix, ref_walk
from tests.support import (DEV, SAMPLE_BIN, example_binary, implied_clauses,
                           long_implied_clauses, need_binary, parse_dimacs, random_cnf,
                           run_sample_example)

ASSUME_BIN = example_binary("gpap_assumptions")
PROBE_BIN = example_binary("gpap_probe")
C_API_BIN = example_binary("gpap_c_api")
VIVIFY_BIN = example_binary("gpap_vivify")

pytestmark = pytest.mark.gpu


def _extends_to_model(clauses, row) -> bool:
    """Is the formula satisfiable with `row`'s literals asserted? The exact definition of a
    valid projected sample."""
    from pysat.solvers import Solver
    with Solver(name="minisat22", bootstrap_with=clauses) as s:
        return s.solve(assumptions=list(row))


def _assert_rows_are_models(rows, clauses, num_vars, support):
    """Every emitted row extends to a full model.

    The row must propagate without conflict and the fixpoint must satisfy every clause. For a
    projection BCP may leave clauses only non-falsified, so there a SAT call decides whether
    the row extends to a model."""
    assert rows, "sampler emitted nothing"
    for row in rows:
        assert row, "empty solution row"
        assert len({abs(v) for v in row}) == len(row), "a variable appears twice in one row"
        for lit in row:
            assert 1 <= abs(lit) <= num_vars, f"literal {lit} outside 1..{num_vars}"
        if support is not None:
            assert sorted(abs(v) for v in row) == sorted(support), \
                "projection columns are not the declared independent support"
        conflict, assigned = ref_bcp(clauses, [lit_idx(x) for x in row])
        assert not conflict, f"emitted row conflicts under BCP: {row[:10]}..."
        unsatisfied = [cl for cl in clauses if not any(lit_idx(x) in assigned for x in cl)]
        if unsatisfied:
            assert support is not None, \
                f"a FULL assignment left clause {unsatisfied[0]} unsatisfied"
            assert _extends_to_model(clauses, row), \
                f"projection does not extend to any model: {row[:10]}..."


def test_extends_to_model_helper():
    """The SAT fallback, tested directly because BCP closes the formula on the instances
    above, so the fallback never runs there."""
    # x1=TRUE forces x2 both ways => no extension; x1=FALSE extends fine.
    both_ways = [[-1, 2], [-1, -2]]
    assert not _extends_to_model(both_ways, [1])
    assert _extends_to_model(both_ways, [-1])
    # A clause BCP cannot resolve from the support alone, but which a model satisfies.
    assert _extends_to_model([[2, 3]], [1])


def test_cpp_sampler_full_assignments(tmp_path):
    """No `c ind` in the file -> the sampler reports every variable, so each row is a model."""
    need_binary(SAMPLE_BIN)
    cnf = tmp_path / "small.cnf"
    clauses = [[1, 2], [-1, 3], [-2, -3], [2, 3, 4], [-4, 1]]
    cnf.write_text("p cnf 4 %d\n" % len(clauses)
                   + "".join(" ".join(map(str, c)) + " 0\n" for c in clauses))

    rows, stdout = run_sample_example(cnf, tmp_path / "run", n=500)
    nv, cls, sup = parse_dimacs(cnf)
    assert sup is None
    _assert_rows_are_models(rows, cls, nv, None)
    assert all(len(r) == nv for r in rows), "a full assignment must cover every variable"
    # Everything reported must be an actual model (enumerated by brute force here).
    models = set()
    for bits in range(1 << nv):
        asg = [(v + 1) if (bits >> v) & 1 else -(v + 1) for v in range(nv)]
        if all(any(l in asg for l in c) for c in cls):
            models.add(tuple(asg))
    assert models, "test formula is unsatisfiable"
    assert {tuple(r) for r in rows} <= models
    assert "solutions in" in stdout


def test_cpp_sampler_projected_support(circuit_cnfs, tmp_path):
    """With `c ind`, columns are the independent support and each row must extend to a model."""
    need_binary(SAMPLE_BIN)
    cnf = Path(circuit_cnfs["b03-c5"]["path"])
    rows, stdout = run_sample_example(cnf, tmp_path / "run", n=2000)
    nv, cls, sup = parse_dimacs(cnf)
    assert sup, "expected a `c ind` header on a circuit CNF"
    _assert_rows_are_models(rows, cls, nv, sup)
    assert f"{len(sup)} variables decided first" in stdout, \
        "the sampler must decide the declared support first"


def test_cpp_sampler_is_deterministic(circuit_cnfs, tmp_path):
    """Same seed, same solutions; different seed, different solutions.

    This needs a fixed batch. K is sized from free VRAM, which is not part of the seed; the runs
    here share a card and a moment; tests/sampling/test_face_parity.py pins K across processes."""
    need_binary(SAMPLE_BIN)
    cnf = Path(circuit_cnfs["b03-c5"]["path"])
    a, _ = run_sample_example(cnf, tmp_path / "a", n=800, seed=11)
    b, _ = run_sample_example(cnf, tmp_path / "b", n=800, seed=11)
    c, _ = run_sample_example(cnf, tmp_path / "c", n=800, seed=12)
    assert a == b, "same seed produced different samples"
    assert a != c, "different seeds produced identical samples"


def test_cpp_assumption_checker():
    """The example's printed answers match the reference BCP.

    Each non-conflicted row prints `xN=T` / `xN=F` / `xN=free`, and all three must match the
    reference fixpoint, `free` included."""
    need_binary(ASSUME_BIN)
    r = subprocess.run([str(ASSUME_BIN)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    clauses = [[1, 2], [-1, 3], [-2, -3]]
    lines = [ln for ln in r.stdout.splitlines() if "->" in ln]
    assumptions = ([1], [-1, -2], [2, 3], [])
    assert len(lines) == len(assumptions), r.stdout
    for line, assumption in zip(lines, assumptions):
        conflict, assigned = ref_bcp(clauses, [lit_idx(x) for x in assumption])
        assert ("CONFLICT" in line) == conflict, f"{assumption}: {line}"
        if conflict:
            continue
        got = set()
        for token in line.split(":")[-1].split():          # e.g. "x1=T", "x3=free"
            name, _, value = token.partition("=")
            var = int(name[1:])
            if value in ("T", "F"):
                got.add(var if value == "T" else -var)
            else:
                assert value == "free", f"{assumption}: unexpected value in {token!r}"
        want = {(lit // 2 + 1) if lit % 2 == 0 else -(lit // 2 + 1) for lit in assigned}
        assert got == want, f"{assumption}: {got} != {want}"


# ------------------------------------------------------------------ gpap::Prober

def _probe(cnf: Path, width: int, *extra: str):
    need_binary(PROBE_BIN)
    r = subprocess.run([str(PROBE_BIN), str(cnf), str(width), *extra],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"gpap_probe failed:\n{r.stdout}\n{r.stderr}"
    return r.stdout


def test_probe_finds_the_same_failed_literals_as_python(tmp_path):
    """The C++ and Python faces run the same core sweep, so they find the same clauses, not
    just the same number."""
    from gpap.mining import mine_entailed

    # x1 -> x2 and x1 -> ~x2, so assuming x1 conflicts: (~x1) is entailed. Same for x4 via x5.
    clauses = [[-1, 2], [-1, -2], [3, 4], [-4, 5], [-4, -5], [6, 7]]
    cnf = tmp_path / "f.cnf"
    cnf.write_text("p cnf 7 %d\n" % len(clauses)
                   + "".join(" ".join(map(str, c)) + " 0\n" for c in clauses))

    out = _probe(cnf, 1)
    cpp_units = {int(line.split("(")[1].split(")")[0])
                 for line in out.splitlines() if "entailed: (" in line}
    res = mine_entailed(7, clauses, DEV, widths=(1,), seconds=30.0)
    py_units = {c[0] for c in res.clauses if len(c) == 1}
    # (-1) and (-4) are planted; (3) follows because -3 forces 4 through (3|4), and 4 forces 5
    # and -5. All three come from one width-1 sweep, so Python's extra fixpoint rounds add
    # nothing here.
    assert cpp_units == py_units == {-1, 3, -4}, (cpp_units, py_units)
    assert "exhaustive" in out, "a complete width-1 sweep must report itself as a proof"


def test_the_cpp_prober_runs_the_fixpoint_python_runs(tmp_path):
    """Prober::fixpoint and LiteralProbe.fixpoint are one core call (gpap_probe_fixpoint): on a
    chain where each failed literal fails only after the last is folded, they find the same
    units in the same order, and reach the same free literals."""
    from gpap.engine.probe import LiteralProbe

    # x1 fails at the root; x3 fails once ~x1 holds; x5 once ~x3 holds. Each link is a pair of
    # long clauses, so no round of one sweep finds two links.
    clauses = [[-1, 2], [-1, -2], [1, -3, 4], [1, -3, -4], [3, -5, 6], [3, -5, -6], [7, 8, 9]]
    cnf = tmp_path / "f.cnf"
    cnf.write_text("p cnf 9 %d\n" % len(clauses)
                   + "".join(" ".join(map(str, c)) + " 0\n" for c in clauses))
    out = _probe(cnf, "fixpoint")
    cpp_units = [int(m) for m in re.findall(r"unit: \((-?\d+)\)", out)]
    free_after = int(re.search(r"(\d+) free literals at the fixpoint", out).group(1))
    probe = LiteralProbe(9, clauses, DEV)
    r = probe.fixpoint()
    assert cpp_units == [int(u) for u in r.units], (out, r.units)
    assert {-1, -3, -5} <= set(cpp_units), out
    assert free_after == probe.free_literals().size, out
    assert "[reached]" in out, out


def test_the_cpp_prober_adds_what_it_found(tmp_path):
    """Prober::add_clauses (Engine::add_clauses over gpap_engine_add_clauses) grows the engine's
    formula in place: with `add`, the example adds the units its sweep proved, and the engine
    then counts them as clauses and has fewer free literals."""
    clauses = [[-1, 2], [-1, -2], [3, 4], [-4, 5], [-4, -5], [6, 7]]
    cnf = tmp_path / "f.cnf"
    cnf.write_text("p cnf 7 %d\n" % len(clauses)
                   + "".join(" ".join(map(str, c)) + " 0\n" for c in clauses))
    out = _probe(cnf, 1, "add")
    m = re.search(r"added (\d+) clause\(s\): the engine now has (\d+) clauses, "
                  r"(\d+) free literals", out)
    assert m, out
    added, total, free_after = map(int, m.groups())
    free_before = int(re.search(r"(\d+) free literals", out).group(1))
    assert (added, total) == (3, len(clauses) + 3), out      # the units -1, 3 and -4
    assert free_before > free_after == 2 * (7 - 3), out      # 1, 3, 4 assigned, nothing unsat


def test_probe_bounds_an_impossible_width_without_enumerating_it(tmp_path):
    """The budget is checked against an exact count computed before anything is generated;
    enumerating a huge width first would exhaust memory.

    `max_tuples` is a work budget: the sweep probes that many, keeps every clause it found, and
    reports itself as not exhaustive."""
    nv = 400
    clauses = [[i, -(i + 1)] for i in range(1, nv)]
    cnf = tmp_path / "wide.cnf"
    cnf.write_text("p cnf %d %d\n" % (nv, len(clauses))
                   + "".join(" ".join(map(str, c)) + " 0\n" for c in clauses))
    out = _probe(cnf, 3)
    # the exact count, computed without enumerating
    assert "width 3: 84694400 candidate tuples" in out, out
    probed, total = re.search(r"probed (\d+) of (\d+)", out).groups()
    # The example sets a 5M ceiling and a 10 s deadline, and either can stop the sweep first
    # (slow card, ASan), so assert that it stopped short of `total` and says so.
    assert 0 < int(probed) <= 5_000_000 < int(total), out
    assert "exhaustive" not in out, "a budgeted sweep is not a proof"
    assert ("stopped at max_tuples" in out) or ("deadline" in out), out
    assert "entailed: (" in out, "a budgeted sweep still KEEPS the clauses it proved"


# ------------------------------------------------------------------ the raw C ABI

def _c_api(*args, timeout=300):
    need_binary(C_API_BIN)
    r = subprocess.run([str(C_API_BIN), *map(str, args)],
                       capture_output=True, text=True, timeout=timeout)
    return r


def test_c_api_example_checks_both_entry_points_through_the_raw_abi():
    """`cpp/examples/c_api.c` is the only in-tree consumer of `gpap/gpap.h` without the C++
    wrapper (0-based variables, caller-owned buffers, `gpap_status` returns). It checks itself
    (x1=TRUE reaches a fixpoint, x1=FALSE conflicts), so the test reads its exit status and
    verdict."""
    r = _c_api()
    assert r.returncode == 0, f"gpap_c_api failed:\n{r.stdout}\n{r.stderr}"
    assert "PASS" in r.stdout, r.stdout
    assert "row 0 (x1=TRUE ): ok" in r.stdout, r.stdout
    assert "row 1 (x1=FALSE): CONFLICT" in r.stdout, r.stdout


def test_c_api_sampling_models_satisfy_the_formula(tmp_path):
    """The ABI readout path (`gpap_select_complete` -> `gpap_var_bits`), checked on the host.

    The example's own verdict comes from the device (`gpap_check_sound`); re-checking the
    printed bits here catches a readout that gathered the wrong columns. Under 32 variables, so
    no model is truncated."""
    # 8 variables, and every clause length the packed word distinguishes (unit, binary, long).
    clauses = [[1, 2, 3], [-1, -2], [4, 5], [-4, -5], [6], [-7, 8], [7, -8], [2, -3, 5]]
    nv = 8
    cnf = tmp_path / "abi.cnf"
    cnf.write_text("p cnf %d %d\n" % (nv, len(clauses))
                   + "".join(" ".join(map(str, c)) + " 0\n" for c in clauses))
    r = _c_api(cnf)
    assert r.returncode == 0, f"gpap_c_api failed:\n{r.stdout}\n{r.stderr}"
    assert "soundness: ok" in r.stdout, r.stdout
    models = re.findall(r"^  model \d+: ([01]+)$", r.stdout, re.M)
    assert models, f"a sound run printed no model to check:\n{r.stdout}"
    for bits in models:
        assert len(bits) == nv, f"{bits!r}: {len(bits)} columns, formula has {nv} variables"
        row = [(v + 1) if bits[v] == "1" else -(v + 1) for v in range(nv)]
        assignment = set(row)
        for clause in clauses:
            assert assignment & set(clause), f"{bits} falsifies {clause}"


# ------------------------------------------------------- entry point 1, flat, on the C++ Engine

_FLAT_CNF = "p cnf 4 5\n1 2 0\n-1 3 0\n-2 -3 0\n1 3 4 0\n-4 2 3 0\n"
_FLAT_SETS = [[1], [-1, -2], [2, 3], [], [-3], [4, -2]]

# Built by the test against the header as it stands, so it can never run a stale binary.
_FLAT_SRC = r"""
#include <gpap/gpap.hpp>
#include <cstdio>
static void dump(const char *face, const gpap::CheckResults &r, std::int32_t m) {
    for (std::size_t i = 0; i < r.size(); ++i) {
        std::printf("%s %zu c=%d p=%d lits=", face, i, (int)r.conflict(i), r.num_propagated(i));
        for (std::int32_t l : r.literals(i)) std::printf("%d,", l);
        std::printf(" sat=");
        for (std::int32_t c = 0; c < m; ++c) std::printf("%d,", r.sat_count(i, c));
        std::printf("\n");
    }
}
int main(int, char **argv) {
    gpap::AssumptionChecker checker(argv[1]);
    const std::vector<std::vector<std::int32_t>> sets = {SETS};
    std::vector<std::int32_t> lits;
    std::vector<std::int64_t> offsets{0};
    for (const auto &s : sets) {
        lits.insert(lits.end(), s.begin(), s.end());
        offsets.push_back(static_cast<std::int64_t>(lits.size()));
    }
    gpap::Engine &e = checker.engine();
    const std::int32_t m = e.num_clauses();
    dump("check", checker.check(sets, /*assignments=*/true, /*sat_count=*/true), m);
    dump("flat", e.check_sets(lits.data(), lits.size(), offsets.data(), sets.size(),
                              /*assignments=*/true, /*sat_count=*/true), m);
    std::printf("k default %d\n", e.k());       // the last launch's rows: chunk reached the core
    dump("chunk1", e.check_sets(lits, offsets, true, true, /*chunk=*/1), m);
    std::printf("k chunk1 %d\n", e.k());
    std::printf("build %s\n", gpap::build_id().c_str());
    const std::vector<std::int32_t> zero{0};     // the core refuses literal 0 and keeps its message
    try { e.check_sets(zero, {0, 1}); } catch (const gpap::Error &) { std::printf("zero refused\n"); }
    const std::int64_t one[] = {0, 1};           // a guard in the core must name itself
    try { e.check_sets(nullptr, 5, one, 1); } catch (const gpap::Error &x) {
        std::printf("null lits: %s|\n", x.what());
    }
    try {                               // the last set reaches one literal past what was given
        e.check_sets(lits.data(), lits.size() - 1, offsets.data(), sets.size());
        std::printf("short lits accepted\n");
    } catch (const gpap::Error &x) { std::printf("short lits rejected: %s|\n", x.what()); }
    const gpap::CheckResults flags = e.check_sets(lits, offsets);   // flags and counts alone
    try { flags.value(0, 1); std::printf("value served\n"); }
    catch (const gpap::Error &) { std::printf("value refused\n"); }
    try { flags.sat_count(0, 0); std::printf("sat served\n"); }
    catch (const gpap::Error &) { std::printf("sat refused\n"); }
}
"""


def _build_flat_program(tmp_path):
    """Compile `_FLAT_SRC` against cpp/include and the built libgpap, or skip."""
    sets = ", ".join("{" + ", ".join(map(str, s)) + "}" for s in _FLAT_SETS)
    return _build_program(tmp_path, "flat", _FLAT_SRC.replace("SETS", sets))


def _build_program(tmp_path, name, source):
    """Compile `source` against cpp/include and the built libgpap, or skip."""
    import os
    import shutil

    from gpap.engine import _core
    import shlex
    cxx = shlex.split(os.environ["CXX"]) if os.environ.get("CXX") else (
        [c] if (c := shutil.which("c++") or shutil.which("g++")) else None)
    if not cxx:
        pytest.skip("no C++ compiler")
    lib = next((c for c in _core._candidates() if c.exists()), None)   # the one Python loads
    if lib is None:
        pytest.skip("libgpap not built (scripts/build_core.sh)")
    src = tmp_path / f"{name}.cpp"
    src.write_text(source)
    exe = tmp_path / name
    r = subprocess.run([*cxx, "-std=c++17", "-O1", f"-I{Path(__file__).parents[2] / 'cpp/include'}",
                        str(src), "-o", str(exe), str(lib), f"-Wl,-rpath,{lib.parent}"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    return exe


def test_the_flat_check_on_the_cpp_engine_matches_the_python_face(tmp_path):
    """`Engine::check_sets` takes the sets flat, as the C ABI and the Python face do, and gives
    what `AssumptionChecker::check` and Python's `check_sets` give: flags, implication counts,
    assignments and sat counts, row for row (a conflicted row only its flag, the one field the
    contract makes exact there), at any `chunk`. It refuses offsets that reach past the
    literals it was given, with its own message and not the core's last one, and the defaults
    return neither assignments nor sat counts."""
    import numpy as np

    from gpap.engine import _core

    exe = _build_flat_program(tmp_path)
    cnf = tmp_path / "f.cnf"
    cnf.write_text(_FLAT_CNF)
    out = subprocess.run([str(exe), str(cnf)], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr

    nv, clauses, _ = parse_dimacs(cnf)
    lits = np.array([x for s in _FLAT_SETS for x in s], dtype=np.int32)
    offsets = np.cumsum([0] + [len(s) for s in _FLAT_SETS]).astype(np.int64)
    eng = _core.Engine(_core.Formula.from_clauses(nv, clauses))
    conflict, prop, asg, sat = eng.check_sets(lits, offsets, assignments=True, sat_count=True)
    want = []
    for i in range(len(_FLAT_SETS)):
        if conflict[i]:
            want.append(f"{i} c=1")
            continue
        true = [(j // 2 + 1) * (1 if j % 2 == 0 else -1) for j in np.flatnonzero(asg[i])]
        want.append(f"{i} c=0 p={int(prop[i])} "
                    f"lits={''.join(f'{x},' for x in sorted(true, key=abs))} "
                    f"sat={''.join(f'{int(x)},' for x in sat[i])}")
    assert conflict.any() and not conflict.all(), "the sets must exercise both outcomes"
    lines = out.stdout.splitlines()
    for face in ("check", "flat", "chunk1"):
        got = [ln.split(" ", 1)[1] for ln in lines if ln.startswith(face + " ")]
        got = [" ".join(g.split()[:2]) if " c=1 " in g else g for g in got]
        assert got == want, (face, got, want)
    # the wrapper's own refusal, after a core error, carries none of the core's stale message
    assert f"build {_core.build_id()}" in lines, "the program ran another libgpap than Python"
    assert ("k default 6" in lines and "k chunk1 1" in lines), "chunk must reach the core"
    assert "zero refused" in lines
    assert "short lits rejected: Engine::check_sets: the last set ends at 8, past the 7 literals " \
           "given|" in lines, lines
    null = next(ln for ln in lines if ln.startswith("null lits: "))
    assert "lits is NULL" in null and "literal 0" not in null, null
    assert "value refused" in lines and "sat refused" in lines


_CLOCK_SRC = r"""
#include <gpap/gpap.hpp>
#include <cstdio>
int main(int, char **argv) {
    gpap::AssumptionChecker checker(argv[1]);
    std::printf("clock %.0f\n", checker.engine().clock_hz());
    std::printf("build %s\n", gpap::build_id().c_str());
}
"""


def test_the_cpp_engine_reports_the_clock_python_reports(tmp_path):
    """`Engine::clock_hz` is the C++ face of gpap_engine_clock_hz: on the same device it gives
    what Python's `Engine.clock_hz` gives, the rate of the clock the engine's queued launches
    stop at, or 0 where they cannot stop (issue 100)."""
    from gpap.engine import _core

    exe = _build_program(tmp_path, "clock", _CLOCK_SRC)
    cnf = tmp_path / "f.cnf"
    cnf.write_text(_FLAT_CNF)
    out = subprocess.run([str(exe), str(cnf)], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    nv, clauses, _ = parse_dimacs(cnf)
    eng = _core.Engine(_core.Formula.from_clauses(nv, clauses))
    lines = out.stdout.splitlines()
    assert f"build {_core.build_id()}" in lines, "the program ran another libgpap than Python"
    assert f"clock {eng.clock_hz:.0f}" in lines, (lines, eng.clock_hz)


_UPDATE_CNF = "p cnf 6 5\n1 2 0\n-1 3 0\n-2 -3 6 0\n1 3 4 0\n-4 2 5 0\n"

_UPDATE_SRC = r"""
#include <gpap/gpap.hpp>
#include <cstdio>
static void show(const char *when, gpap::Prober &p) {
    const gpap::Engine &e = p.engine();
    std::printf("%s ids=", when);
    for (std::int64_t i : e.clause_ids()) std::printf("%lld,", (long long)i);
    std::printf(" next=%lld clauses=%d free=%zu\n", (long long)e.next_clause_id(),
                e.num_clauses(), p.free_literals().size());
}
int main(int, char **argv) {
    gpap::Prober p(argv[1]);
    std::printf("build %s\n", gpap::build_id().c_str());
    show("created", p);
    p.update_clauses({3, 0}, {{3}, {1, 4, 5}});
    show("both", p);
    p.engine().update_clauses({1}, {});
    show("removed", p);
    p.engine().update_clauses({}, {{-5, 1}});
    show("added", p);
    p.update_clauses({}, {});
    show("nothing", p);
    try { p.update_clauses({0}, {}); std::printf("accepted\n"); }
    catch (const gpap::Error &x) { std::printf("refused %d: %s\n", (int)x.status(), x.what()); }
}
"""


def test_the_cpp_engine_updates_clauses_as_python_does(tmp_path):
    """`Engine::update_clauses` and `Prober::update_clauses` (gpap_engine_update_clauses) take ids
    to remove and clauses to add, either of them empty, and `clause_ids` and `next_clause_id`
    name what is there: after each step the ids, the counts and the free literals are those the
    Python face gives for the same steps, and a removed id is refused with the core's reason."""
    from gpap.engine import _core
    from gpap.engine.probe import LiteralProbe

    exe = _build_program(tmp_path, "update", _UPDATE_SRC)
    cnf = tmp_path / "f.cnf"
    cnf.write_text(_UPDATE_CNF)
    out = subprocess.run([str(exe), str(cnf)], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    lines = out.stdout.splitlines()
    assert f"build {_core.build_id()}" in lines, "the program ran another libgpap than Python"

    nv, clauses, _ = parse_dimacs(cnf)
    p = LiteralProbe(nv, clauses)
    want = []

    def show(when):
        ids = "".join(f"{i}," for i in p.clause_ids())
        want.append(f"{when} ids={ids} next={p.next_clause_id} clauses={p.num_clauses} "
                    f"free={p.free_literals().size}")

    show("created")
    for when, remove, add in (("both", [3, 0], [[3], [1, 4, 5]]), ("removed", [1], []),
                              ("added", [], [[-5, 1]]), ("nothing", [], [])):
        p.update_clauses(remove=remove, add=add)
        show(when)
    assert lines[1:6] == want, (lines, want)
    states = [w.split(" ", 1)[1] for w in want]
    assert len(set(states[:4])) == 4 and states[4] == states[3], "each step but the last changes it"
    assert lines[6].startswith("refused 1: ") and "id 0 was removed before" in lines[6], lines


_DEVICE_SRC = r"""
#include <gpap/gpap.hpp>
#include <cstdio>
int main() {
    std::printf("build %s\n", gpap::build_id().c_str());
    const int n = gpap::device_count();
    std::printf("count %d\n", n);
    for (int d = 0; d < n; ++d) {
        const gpap_device_info i = gpap::device_info(d);
        std::printf("device %d|%s|%lld|%d|%d.%d\n", d, i.name, (long long)i.total_bytes,
                    i.compute_units, i.cc_major, i.cc_minor);
    }
    try {
        gpap::device_info(n);
        std::printf("past the count: no error\n");
    } catch (const gpap::Error &e) {
        std::printf("past the count: %s\n", e.what());
    }
}
"""


def test_the_cpp_face_lists_the_devices_python_lists(tmp_path):
    """`gpap::device_count` and `gpap::device_info` are the C++ face of the engine-less device
    query (gpap_device_count, gpap_device_info_get): they list the devices Python lists, with
    the same name, memory, compute units and capability, and an ordinal past the count throws
    with the core's reason."""
    from gpap.engine import _core
    exe = _build_program(tmp_path, "devices", _DEVICE_SRC)
    out = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    lines = out.stdout.splitlines()
    assert f"build {_core.build_id()}" in lines, "the program ran another libgpap than Python"
    n = _core.device_count()
    assert n >= 1 and f"count {n}" in lines
    for d in range(n):
        i = _core.device_info(d)
        assert (f"device {d}|{i.name}|{i.total_bytes}|{i.compute_units}|"
                f"{i.cc_major}.{i.cc_minor}") in lines, lines
    past = next(ln for ln in lines if ln.startswith("past the count: "))
    assert "does not exist" in past, past


# ------------------------------------------------------- vivification on the C++ Engine

def _write_cnf(path, nv, clauses):
    path.write_text("p cnf %d %d\n" % (nv, len(clauses))
                    + "".join(" ".join(map(str, c)) + " 0\n" for c in clauses))
    return path


def _vivify(formula_cnf, clauses_cnf, *options, env=None):
    """Run `gpap_vivify` (cpp/examples/vivify.cpp, over `gpap::Engine::vivify`)."""
    need_binary(VIVIFY_BIN)
    return subprocess.run([str(VIVIFY_BIN), str(formula_cnf), str(clauses_cnf), *options],
                          capture_output=True, text=True, timeout=300, env=env)


_VIVIFY_STATS = re.compile(r"^c walked (\d+) of (\d+) clauses on (\d+) rows: (\d+) tests, "
                           r"(\d+) literals removed, (\d+) clauses shortened, [\d.]+s(.*)$", re.M)


def _vivified(stdout):
    """`gpap_vivify`'s output -> (the shortened clauses, in the order given; its stats)."""
    clauses = [[int(t) for t in ln.split()[:-1]] for ln in stdout.splitlines()
               if ln and ln[0] not in "cp"]
    m = _VIVIFY_STATS.search(stdout)
    assert m, f"no stats line:\n{stdout[:400]}"
    walked, asked, rows, tests, removed, shortened = map(int, m.groups()[:6])
    return clauses, dict(walked=walked, clauses=asked, rows=rows, tests=tests, removed=removed,
                         shortened=shortened, cut="cut by the budget" in m.group(7))


@pytest.fixture(scope="module")
def vivify_case(tmp_path_factory):
    """A sparse formula and clauses it implies, as the two files `gpap_vivify` reads, with both
    references on them: 8 clauses of 20 to 60 literals that mostly stay, and 40 formula clauses
    padded with literals to lose. Built once for the options below."""
    need_binary(VIVIFY_BIN)                     # before the references, which take a second
    rng = random.Random(21)
    nv = 500
    formula = random_cnf(rng, nv, 300, kmin=3, kmax=4)
    clauses = long_implied_clauses(rng, formula, nv, 8) + implied_clauses(rng, formula, nv, 40)
    rng.shuffle(clauses)
    d = tmp_path_factory.mktemp("vivify")
    return dict(nv=nv, clauses=clauses,
                formula=_write_cnf(d / "formula.cnf", nv, formula),
                file=_write_cnf(d / "clauses.cnf", nv, clauses),
                walk=[ref_walk(formula, c) for c in clauses],
                prefix=[ref_prefix(formula, c) for c in clauses])


@pytest.mark.parametrize("options", [
    (),                                            # a default gpap::VivifyOptions
    ("--window", "0"), ("--window", "1"), ("--window", "4"),
    ("--seconds", "600"),                          # a budget the call does not reach
    ("--prefix",),
    ("--prefix", "--window", "4", "--seconds", "600"),
], ids=lambda o: " ".join(o) or "defaults")
def test_the_cpp_engine_vivifies_as_the_reference(vivify_case, options):
    """`gpap::Engine::vivify`, through the example that reads its clauses from files: for every
    option `gpap::VivifyOptions` has, the kept literals and the stats are the reference's. The
    walk's with no option (the options struct as it default-constructs), at windows 0, 1 and 4
    and under a budget the call does not reach; the prefix rule's with `--prefix`, alone and
    with the other two set. The two rules differ on these clauses, so `--prefix` shows."""
    case = vivify_case
    rule = "prefix" if "--prefix" in options else "walk"
    want = [w for w, _ in case[rule]]
    assert [w for w, _ in case["walk"]] != [w for w, _ in case["prefix"]]
    r = _vivify(case["formula"], case["file"], *options)
    assert r.returncode == 0, f"gpap_vivify failed:\n{r.stdout[:400]}\n{r.stderr}"
    got, stats = _vivified(r.stdout)
    assert got == want
    n = len(case["clauses"])
    assert stats["walked"] == stats["clauses"] == n and not stats["cut"], stats
    assert stats["tests"] == sum(t for _, t in case[rule]), stats
    assert stats["removed"] == sum(len(c) - len(w) for c, w in zip(case["clauses"], want)) > 0
    assert stats["shortened"] == sum(len(w) < len(c) for c, w in zip(case["clauses"], want))
    window = options[options.index("--window") + 1] if "--window" in options else "0"
    said = ("c rule: the prefix rule" if rule == "prefix" else
            "c rule: the walk, the default window" if window == "0" else
            f"c rule: the walk, window {window}")
    assert said in r.stdout.splitlines() and f"p cnf {case['nv']} {n}" in r.stdout.splitlines()


def test_each_cpp_vivify_option_reaches_the_core(tmp_path):
    """Each field of `gpap::VivifyOptions` reaches `gpap_vivify`, shown where the kept literals
    cannot show it (they are the same at every window). The rows a call ran on, `Engine::k()`
    after it, are two a clause where a clause of 9 literals passes the window (the default, 8, and
    `--window 4`), and one a clause where nothing is shared: at `--window 1`, at `--window 9`,
    which holds every clause, and under the prefix rule. And a value out of range is refused by
    the core, with the core's message: a negative window, a negative budget. So is a literal the
    formula has no variable for. The example itself refuses a formula whose units conflict."""
    formula = [[1, 2, 3], [-1, 2], [-2, 3], [3, 4], [-4, 5, 6], [7, 8, 9, 10]]
    clauses = [[1, 2, 3], [2, 3], [4, 3, 5, 6, 7, 8, 9, 10, 1]]
    cnf = _write_cnf(tmp_path / "f.cnf", 10, formula)
    file = _write_cnf(tmp_path / "c.cnf", 10, clauses)
    want = [ref_walk(formula, c)[0] for c in clauses]
    for options, rows in (((), 6), (("--window", "4"), 6), (("--window", "1"), 3),
                          (("--window", "9"), 3)):
        r = _vivify(cnf, file, *options)
        assert r.returncode == 0, r.stderr
        got, stats = _vivified(r.stdout)
        assert (got, stats["rows"]) == (want, rows), options
    r = _vivify(cnf, file, "--prefix")
    assert r.returncode == 0, r.stderr
    got, stats = _vivified(r.stdout)
    assert (got, stats["rows"]) == ([ref_prefix(formula, c)[0] for c in clauses], 3)
    for options, message in ((("--window", "-1"), "window must be >= 0"),
                             (("--seconds", "-1"), "seconds must be >= 0"),
                             (("--prefix", "--window", "-1"), "window must be >= 0")):
        r = _vivify(cnf, file, *options)
        assert r.returncode == 1 and f"gpap_vivify: {message}" in r.stderr, (options, r.stderr)
    r = _vivify(cnf, _write_cnf(tmp_path / "far.cnf", 11, [[1, 11]]))
    assert r.returncode == 1 and "literal 11 out of range" in r.stderr, r.stderr
    r = _vivify(_write_cnf(tmp_path / "unsat.cnf", 10, formula + [[5], [-5]]), file)
    assert r.returncode == 1 and "UNSAT on its own units" in r.stderr, r.stderr


def test_the_cpp_vivify_budget_cuts_the_call_and_says_so(tmp_path):
    """`VivifyOptions::seconds` through the C++ face: a budget too small for 20,000 clauses
    cuts the call, `VivifyResults::stop()` reads GPAP_PROBE_DEADLINE (the example's "cut by the
    budget") and fewer clauses are walked than asked. The clauses walked are the first ones,
    longest first, and carry the reference's literals; every other clause keeps every literal.
    $GPAP_QUEUE_CLOCK=1 holds the launch to stopping on the device clock, which every CUDA
    device has: without one the call is refused, never run to its end, and the test skips where
    the device need not have one (test_queue's _must_stop: not CUDA, not NVIDIA's own OpenCL
    driver, whose device names say CUDA and not PoCL)."""
    rng = random.Random(22)
    nv = 40
    formula = random_cnf(rng, nv, 120, kmin=2, kmax=3)
    base = implied_clauses(rng, formula, nv, 400)
    ref = [ref_walk(formula, c)[0] for c in base]
    clauses = [base[i % len(base)] for i in range(20000)]
    r = _vivify(_write_cnf(tmp_path / "f.cnf", nv, formula),
                _write_cnf(tmp_path / "c.cnf", nv, clauses), "--seconds", "0.000001",
                env=dict(os.environ, GPAP_QUEUE_CLOCK="1"))
    if r.returncode != 0 and "GPAP_QUEUE_CLOCK" in r.stderr:
        must = os.environ.get("GPAP_BACKEND") != "opencl" or ("CUDA" in r.stderr and "PoCL" not in r.stderr)
        if not must:
            pytest.skip("this OpenCL device has no clock a queued launch can stop at")
    assert r.returncode == 0, r.stderr
    got, stats = _vivified(r.stdout)
    assert stats["cut"] and 0 < stats["walked"] < stats["clauses"] == len(clauses), stats
    order = sorted(range(len(clauses)), key=lambda i: -len(clauses[i]))     # stable, as the call's
    for rank, i in enumerate(order):
        assert got[i] == (ref[i % len(base)] if rank < stats["walked"] else clauses[i]), (rank, i)
    assert stats["removed"] == sum(len(c) - len(g) for c, g in zip(clauses, got))


_VIVIFY_LITS = [1, 2, 3, 2, 3, 4, 3, 5, 6]
_VIVIFY_OFFSETS = [0, 3, 5, 9]

# Built by the test against the header as it stands, as _FLAT_SRC is.
_VIVIFY_SRC = r"""
#include <gpap/gpap.hpp>
#include <cstdio>
static void dump(const char *what, const gpap::VivifyResults &r) {
    std::printf("%s flags=", what);
    for (std::size_t i = 0; i < r.size(); ++i) std::printf("%d", r.keep(i) ? 1 : 0);
    bool same = r.flags().size() == r.size();
    for (std::size_t i = 0; same && i < r.size(); ++i) same = (r.flags()[i] != 0) == r.keep(i);
    const gpap_vivify_stats &s = r.stats();
    std::printf(" clauses=%lld walked=%lld tests=%lld removed=%lld shortened=%lld complete=%d "
                "flags()=%s\n", (long long)s.clauses, (long long)s.walked, (long long)s.tests,
                (long long)s.removed, (long long)s.shortened,
                r.stop() == GPAP_PROBE_COMPLETE ? 1 : 0, same ? "keep" : "DIFFER");
}
int main(int, char **argv) {
    const gpap::Formula f = gpap::Formula::from_dimacs(argv[1]);
    gpap::Engine e(f);
    const std::vector<std::int32_t> lits = {LITS};
    const std::vector<std::int64_t> offsets = {OFFSETS};
    const std::size_t n = offsets.size() - 1;
    dump("vector", e.vivify(lits, offsets));                    // every default
    dump("pointer", e.vivify(lits.data(), lits.size(), offsets.data(), n));
    dump("braces", e.vivify(lits, offsets, {}));                // a default VivifyOptions
    gpap::VivifyOptions one;
    one.window = 1;
    dump("window1", e.vivify(lits.data(), lits.size(), offsets.data(), n, one));
    gpap::VivifyOptions prefix;
    prefix.prefix = true;
    dump("prefix", e.vivify(lits, offsets, prefix));
    const std::vector<std::int32_t> zero{1, 0};  // the core refuses literal 0 and keeps its message
    try { e.vivify(zero, {0, 2}); } catch (const gpap::Error &) { std::printf("zero refused\n"); }
    try {                               // the last clause reaches one literal past what was given
        e.vivify(lits.data(), lits.size() - 1, offsets.data(), n);
        std::printf("short lits accepted\n");
    } catch (const gpap::Error &x) { std::printf("short lits rejected: %s|\n", x.what()); }
    try {
        e.vivify(lits.data(), lits.size(), nullptr, n);
        std::printf("null offsets accepted\n");
    } catch (const gpap::Error &x) { std::printf("null offsets rejected: %s|\n", x.what()); }
    dump("none", e.vivify(nullptr, 0, nullptr, 0));             // no clause: nothing is read
    dump("no vectors", e.vivify({}, {}));
    gpap::VivifyOptions bad;
    bad.window = -1;                    // the core checks the options with no clause too
    try { e.vivify(nullptr, 0, nullptr, 0, bad); std::printf("bad window accepted\n"); }
    catch (const gpap::Error &x) { std::printf("bad window rejected: %s|\n", x.what()); }
    const std::int64_t empty[] = {0, 0, 0};                     // two clauses, no literal at all
    dump("empty clauses", e.vivify(nullptr, 0, empty, 2));
    std::printf("build %s\n", gpap::build_id().c_str());
}
"""


def test_the_cpp_vivify_wrapper_checks_what_only_it_can(tmp_path):
    """`Engine::vivify` in both its shapes, pointers with sizes and vectors, built here against
    the header as it stands: each gives the flags and stats Python's binding gives, with the
    options left out, default-constructed or set, and `flags()` agrees with `keep(i)`. The
    wrapper refuses what only it can see, offsets that reach past the literals given or are
    null, with its own message and not the core's last one. No clause at all is no error, but
    the core still checks the options; and clauses with no literal run, as they do from Python,
    though the wrapper then has no flag storage to hand the core."""
    import numpy as np

    from gpap.engine import _core

    src = _VIVIFY_SRC.replace("LITS", ", ".join(map(str, _VIVIFY_LITS))) \
                     .replace("OFFSETS", ", ".join(map(str, _VIVIFY_OFFSETS)))
    exe = _build_program(tmp_path, "vivify", src)
    cnf = tmp_path / "f.cnf"
    cnf.write_text("p cnf 6 5\n1 2 3 0\n-1 2 0\n-2 3 0\n3 4 0\n-4 5 6 0\n")
    out = subprocess.run([str(exe), str(cnf)], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    lines = out.stdout.splitlines()
    assert f"build {_core.build_id()}" in lines, "the program ran another libgpap than Python"

    nv, clauses, _ = parse_dimacs(cnf)
    eng = _core.Engine(_core.Formula.from_clauses(nv, clauses))
    lits = np.array(_VIVIFY_LITS, dtype=np.int32)
    offsets = np.array(_VIVIFY_OFFSETS, dtype=np.int64)

    def line(what, keep, st):
        return (f"{what} flags={''.join(str(int(k)) for k in keep)} clauses={st.clauses} "
                f"walked={st.walked} tests={st.tests} removed={st.removed} "
                f"shortened={st.shortened} complete={int(st.stop == 0)} flags()=keep")

    walk = eng.vivify(lits, offsets)
    assert not walk[0].all() and walk[0].any(), "the clauses must lose some literals, not all"
    for what in ("vector", "pointer", "braces"):
        assert line(what, *walk) in lines, (what, lines)
    assert line("window1", *eng.vivify(lits, offsets, window=1)) in lines, lines
    prefix = eng.vivify(lits, offsets, prefix=True)
    assert not np.array_equal(prefix[0], walk[0]), "the clauses must tell the two rules apart"
    assert line("prefix", *prefix) in lines, lines
    none = eng.vivify(lits[:0], offsets[:1])
    for what in ("none", "no vectors"):
        assert line(what, *none) in lines, (what, lines)
    empty = eng.vivify(lits[:0], np.zeros(3, dtype=np.int64))
    assert (empty[1].clauses, empty[1].walked) == (2, 2)
    assert line("empty clauses", *empty) in lines, lines
    # the wrapper's own refusals, after a core error, carry none of the core's stale message
    assert "zero refused" in lines
    assert "short lits rejected: Engine::vivify: the last clause ends at 9, past the 8 literals " \
           "given|" in lines, lines
    assert "null offsets rejected: Engine::vivify: offsets is null|" in lines, lines
    bad = next(ln for ln in lines if ln.startswith("bad window "))
    assert bad.startswith("bad window rejected: ") and "window must be >= 0" in bad, bad


_ROUND_SRC = r"""
#include <gpap/gpap.hpp>
#include <cstdio>
static void show(const char *when, const gpap::Engine &e) {
    std::printf("%s ids=", when);
    for (const std::int64_t i : e.clause_ids()) std::printf("%lld,", (long long)i);
    std::printf(" marks=");
    for (const std::int32_t m : e.clause_marks()) std::printf("%d,", m);
    std::printf(" next=%lld", (long long)e.next_clause_id());
    for (const std::int64_t from : {5, 7}) {
        std::printf(" from%d=", (int)from);
        for (const std::int64_t i : e.clause_ids(from)) std::printf("%lld,", (long long)i);
        for (const std::int32_t m : e.clause_marks(from)) std::printf("%d,", m);
    }
    std::printf("\n");
}
int main(int, char **argv) {
    gpap::Engine e(gpap::Formula::from_dimacs(argv[1]));
    const std::vector<std::int32_t> lits = {LITS};
    const std::vector<std::int64_t> offsets = {OFFSETS};
    show("created", e);
    gpap::VivifyOptions o;
    o.mark = 5;
    std::printf("assumed %lld\n", (long long)e.vivify(lits, offsets, o).stats().assumed);
    show("marked", e);
    o.mark = 6;
    o.replace = {IDS};
    const gpap::VivifyResults r = e.vivify(lits, offsets, o);
    std::printf("shortened %lld\n", (long long)r.stats().shortened);
    show("replaced", e);
    o.replace.pop_back();
    try { e.vivify(lits, offsets, o); std::printf("too few accepted\n"); }
    catch (const gpap::Error &x) { std::printf("too few: %s|\n", x.what()); }
    e.update_clauses(e.clause_ids(), {});
    std::printf("empty %zu\n", e.clause_marks().size());
    std::printf("build %s\n", gpap::build_id().c_str());
}
"""


def test_the_cpp_engine_marks_and_replaces_as_python_does(tmp_path):
    """`VivifyOptions::mark` and `replace` and `Engine::clause_marks` give what the Python face
    gives for the same calls: the ids, the marks, both from an id on, and the literals assumed after
    a marking call, then after one that also puts its results back. A `replace` that does not name every clause is
    refused by the wrapper, which alone knows its length, and an engine left with no clause has no
    marks."""
    import numpy as np

    from gpap.engine import _core

    nv, clauses = 7, [[1, 2, 3], [-1, 2], [-2, 3, 7], [-7, 2, 3], [3, 4, 5], [-4, 5, 6], [2, 3, 6]]
    lits = np.array([3, 2, 1, 6, 3, 2, 1, 4, 5], dtype=np.int32)
    offsets = np.array([0, 3, 6, 9], dtype=np.int64)
    ids = [0, 6, -1]
    fill = {"LITS": lits.tolist(), "OFFSETS": offsets.tolist(), "IDS": ids}
    src = _ROUND_SRC
    for name, values in fill.items():
        src = src.replace("{" + name + "}", "{" + ", ".join(map(str, values)) + "}")
    exe = _build_program(tmp_path, "round", src)
    cnf = _write_cnf(tmp_path / "f.cnf", nv, clauses)
    out = subprocess.run([str(exe), str(cnf)], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    e = _core.Engine(_core.Formula.from_clauses(nv, clauses))
    want = []

    def show(when):
        want.append(f"{when} ids={''.join(f'{i},' for i in e.clause_ids())} "
                    f"marks={''.join(f'{m},' for m in e.clause_marks())} next={e.next_clause_id}"
                    + "".join(f" from{i}=" + "".join(f"{x}," for x in [*e.clause_ids(i),
                                                                       *e.clause_marks(i)])
                              for i in (5, 7)))

    show("created")
    want.append(f"assumed {e.vivify(lits, offsets, mark=5)[1].assumed}")
    show("marked")
    st = e.vivify(lits, offsets, mark=6, replace=ids)[1]
    want.append(f"shortened {st.shortened}")
    show("replaced")
    want += ["too few: Engine::vivify: replace names 2 clauses, the call has 3|", "empty 0",
             f"build {_core.build_id()}"]
    assert out.stdout.splitlines() == want
    assert "5," in want[2] and "6," in want[4] and st.shortened > 0
    assert e.clause_ids().tolist() != list(range(len(clauses)))


_APPLY_SRC = r"""
#include <gpap/gpap.hpp>
#include <cstdint>
#include <cstdio>
#include <vector>
int main(int, char **argv) {
    gpap::AssumptionChecker checker(argv[1]);
    gpap::Engine &e = checker.engine();
    const std::vector<std::int32_t> dec = DEC;       // (4, 2) literal indices, -1 = padding
    for (const bool clean : {false, true}) {
        e.reset(4);
        if (clean) e.apply_clean(dec, 2); else e.apply(dec, 2);
        const auto conflict = e.flags().second;
        const auto implied = e.num_propagated();
        std::printf("%s", clean ? "apply_clean" : "apply");
        for (int k = 0; k < 4; ++k)
            if (conflict[k]) std::printf(" c"); else std::printf(" %d", implied[k]);
        std::printf("\n");
    }
    std::printf("build %s\n", gpap::build_id().c_str());
}
"""


def test_the_cpp_engine_applies_an_int32_matrix_as_python_does(tmp_path):
    """`Engine::apply` and `Engine::apply_clean` hand the core the (K, L) int32 matrix it reads:
    on the same formula and rows they give the conflict flags, and on the rows that do not
    conflict the implied counts, that Python's `Engine.apply` gives."""
    from gpap.engine import _core

    rows = [[0, -1], [6, -1], [0, 6], [2, -1]]      # x1; x4; both, which conflict; x2
    exe = _build_program(tmp_path, "apply", _APPLY_SRC.replace(
        "DEC", "{" + ", ".join(str(x) for r in rows for x in r) + "}"))
    cnf = tmp_path / "f.cnf"
    cnf.write_text("p cnf 5 4\n-1 2 0\n-2 3 0\n-4 5 0\n-5 -3 0\n")   # x1 -> x2 -> x3; x4 -> x5 -> ~x3
    out = subprocess.run([str(exe), str(cnf)], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    e = _core.Engine(_core.Formula.from_file(str(cnf)))
    e.reset(4)
    e.apply(rows)
    conflict, implied = e.flags()[1], e.num_propagated()
    assert conflict.tolist() == [0, 0, 1, 0]
    want = " ".join("c" if c else str(int(p)) for c, p in zip(conflict, implied))
    lines = out.stdout.splitlines()
    assert f"build {_core.build_id()}" in lines, "the program ran another libgpap than Python"
    assert lines[:2] == [f"apply {want}", f"apply_clean {want}"], (lines, want)


def test_an_int64_device_matrix_no_longer_compiles(tmp_path):
    """The device-pointer entry points take a typed `const int32_t *`: a caller written for 0.4,
    which handed gpap_engine_apply_dev an int64 matrix as a bare address, fails to compile
    instead of running with every literal misread, and an int32 device pointer compiles for
    both entry points."""
    import os
    import shlex
    import shutil
    cxx = shlex.split(os.environ["CXX"]) if os.environ.get("CXX") else (
        [c] if (c := shutil.which("c++") or shutil.which("g++")) else None)
    if not cxx:
        pytest.skip("no C++ compiler")
    include = Path(__file__).parents[2] / "cpp/include"

    def compiles(call):
        src = tmp_path / "dev.cpp"
        src.write_text("#include <gpap/gpap.h>\n#include <cstdint>\n"
                       "void f(gpap_engine *e, const int64_t *dec64, const int32_t *dec32) {\n"
                       f"    int32_t r = 0; (void)r; {call};\n}}\n")
        return subprocess.run([*cxx, "-std=c++17", "-fsyntax-only", f"-I{include}", str(src)],
                              capture_output=True, text=True, timeout=120).returncode == 0

    assert not compiles("gpap_engine_apply_dev(e, (uintptr_t)dec64, 1)")
    assert compiles("gpap_engine_apply_dev(e, dec32, 1)")
    assert compiles("gpap_engine_trajectory_dev(e, dec32, 1, 1, 1, 5, 0, &r)")

