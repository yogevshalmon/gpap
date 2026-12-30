"""The gate's random formulas (gpap/gate/generate.py) and the propagator its checks run on
(gpap/gate/reference.py): the fast one against the simple one, that a case can be replayed from its
seed and number, and that the shapes reach the edges they are there for."""
import random

import pytest

from gpap.gate.generate import SHAPES, random_assumptions, random_formula
from gpap.gate.reference import Propagator, lit_idx, ref_bcp


@pytest.mark.parametrize("i", range(3 * len(SHAPES)))
def test_the_fast_propagator_agrees_with_the_simple_one(i):
    """Two independently written propagators give one conflict flag for every set, and one set of
    literals wherever there is no conflict."""
    shape, nv, clauses = random_formula(3, i)
    p, rng = Propagator(clauses), random.Random(i)
    n = 4 if len(clauses) > 1000 else 40
    for s in random_assumptions(rng, min(nv, 400), n, wmin=0, wmax=6) + [[1, -1], [2, 2]]:
        d = [lit_idx(x) for x in s]
        want, got = ref_bcp(clauses, d), p.run(d)
        assert got[0] == want[0], (shape, s)
        assert want[0] or got[1] == want[1], (shape, s)


def test_the_propagator_starts_from_the_units_it_is_given():
    """`fold` makes literals permanent, as the engine's own root is: later runs start from them."""
    p = Propagator([[-1, 2], [-2, 3], [-3, -4]])
    assert p.run([]) == (False, frozenset())
    assert p.fold([lit_idx(1)])
    assert p.root == frozenset(map(lit_idx, (1, 2, 3, -4)))
    assert p.run([lit_idx(4)])[0]
    assert not p.fold([lit_idx(4)]), "a unit that contradicts the root is a conflict"


def test_a_case_depends_on_its_seed_and_number_alone():
    """`random:3:7` can be replayed by itself, whatever ran before it."""
    want = random_formula(3, 7)
    random.seed(99)
    random_formula(3, 6)
    assert random_formula(3, 7) == want
    assert random_formula(4, 7) != want


def test_the_shapes_reach_what_they_are_there_for():
    """Every shape comes up in the default 100 cases, and between them they hold the edges that
    real formulas rarely do."""
    cases = [random_formula(1, i) for i in range(100)]
    assert {shape for shape, _, _ in cases} == set(SHAPES)
    every = [c for _, _, cs in cases for c in cs]
    assert any(not c for c in every), "no empty clause"
    assert any(len(set(c)) < len(c) for c in every), "no repeated literal"
    assert any(-l in c for c in every if len(c) < 10 for l in c), "no clause that is always true"
    assert any(len(c) == 1 for c in every), "no unit clause"
    sizes = {len(cs) for _, _, cs in cases}
    assert any(2030 <= m < 2048 for m in sizes) and any(2048 <= m <= 2066 for m in sizes), \
        "the clause count where the engine changes kernels is not straddled"
    for shape, nv, cs in cases:
        assert all(l and abs(l) <= nv for c in cs for l in c), shape


@pytest.mark.core
def test_the_long_shape_needs_the_int64_word():
    """One shape has a clause too long for an int32 packed word beside its variables, so the int64
    kernels run in every gate."""
    from gpap.engine import packed_shift
    nv, clauses = SHAPES["long"](random.Random(1))
    assert packed_shift(nv, max(map(len, clauses))) == 32
    nv, clauses = SHAPES["mixed"](random.Random(1))
    assert packed_shift(nv, max(map(len, clauses))) < 32
