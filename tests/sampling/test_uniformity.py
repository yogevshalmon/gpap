"""The sampler on small formulas whose solutions can all be listed.

  * every emitted row is a solution, at any B;
  * `B >= |support|` is exactly uniform: one decision round draws the whole support and conflicted
    rows are discarded, which is rejection sampling (docs/findings/UNIFORMITY_FINDINGS.md §3).

A smaller B is not uniform on every formula, a property of the algorithm, and is not gated here.
CaDiCaL lists the solutions, so no gpap code is in the oracle."""
import random

import numpy as np
import pytest

from gpap.sampling.sampler import GPUSampler

from tests.support import DEV, enumerate_projections

#: How many solutions a formula may have: enough for the sample to be skewed, few enough to list.
MIN_S, MAX_S = 8, 200


def _random_cnf(rng):
    """A random 3-CNF whose support is every variable."""
    nv = rng.randint(12, 18)
    clauses = [[v if rng.random() < 0.5 else -v for v in rng.sample(range(1, nv + 1), 3)]
               for _ in range(round(rng.uniform(1.5, 3.2) * nv))]
    return nv, clauses, list(range(1, nv + 1))


def _random_circuit(rng):
    """Random AND and XOR gates over k inputs, a few outputs pinned. The support is the inputs,
    which fix every gate, so each projection has one extension."""
    k, gates = rng.randint(10, 15), rng.randint(10, 40)
    clauses = []
    for z in range(k + 1, k + gates + 1):
        a, b = (v if rng.random() < 0.5 else -v for v in rng.sample(range(1, z), 2))
        clauses += ([[-z, a], [-z, b], [z, -a, -b]] if rng.random() < 0.6 else
                    [[-z, a, b], [-z, -a, -b], [z, -a, b], [z, a, -b]])
    clauses += [[z if rng.random() < 0.5 else -z]
                for z in range(k + gates - rng.randint(2, 6) + 1, k + gates + 1)]
    return k + gates, clauses, list(range(1, k + 1))


def _free_cube(sols):
    """Whether the solutions are every value of some variables with the rest constant. Such a set
    is filled at random, not searched, so any B is uniform on it."""
    return len(sols) == 2 ** sum(len(set(col)) == 2 for col in zip(*sols))


@pytest.fixture(scope="module")
def formulas():
    """Three formulas of each kind: (num_vars, clauses, support, sorted solutions)."""
    rng = random.Random(20260730)
    out = []
    for make in (_random_cnf, _random_circuit):
        found = []
        while len(found) < 3:
            nv, clauses, support = make(rng)
            sols = enumerate_projections(clauses, support, limit=MAX_S + 1)
            if MIN_S <= len(sols) <= MAX_S and not _free_cube(sols):
                found.append((nv, clauses, support, sorted(sols)))
        out += found
    return out


def _counts(formula, n, B):
    """How often each solution came up in about `n` samples at one B. A row that is no solution
    fails here."""
    nv, clauses, support, sols = formula
    smp = GPUSampler.from_clauses(nv, clauses, DEV, support=[v - 1 for v in support], seed=1,
                                  k_cap=8192)
    bits, cols = smp.sample_bits(n, config=(True, B, False), max_chunks=4000)
    assert bits is not None and len(bits), "the sampler emitted nothing"
    index = {s: i for i, s in enumerate(sols)}
    order = [cols.index(v) for v in support]         # the engine may reorder the columns
    got = [index.get(tuple(int(b) for b in row), -1) for row in np.asarray(bits)[:, order]]
    assert -1 not in got, f"B={B}: {got.count(-1)} of {len(got)} rows are not solutions"
    return np.bincount(got, minlength=len(sols))


def _skewed(counts):
    """Whether a chi-square test against uniform rejects these counts. The limit is the statistic's
    1 - 1e-6 quantile (Wilson and Hilferty's approximation), so a uniform sampler is called skewed
    about once in a million."""
    n, S = counts.sum(), len(counts)
    assert n >= 5 * S, f"{n} samples of {S} solutions are too few for the test"
    c = 2 / (9 * (S - 1))
    return ((counts - n / S) ** 2).sum() / (n / S) > (S - 1) * (1 - c + 4.753 * c ** 0.5) ** 3


def test_the_check_tells_a_skew_from_a_uniform_draw(formulas):
    """Exactly uniform draws pass and a 15% skew (total variation) fails, on every formula, so the
    test below neither invents a skew nor passes for lack of power."""
    rng = np.random.default_rng(3)
    for *_, sols in formulas:
        S = len(sols)
        p = np.full(S, 1 / S)
        assert not _skewed(rng.multinomial(100 * S, p))
        half = S // 2
        p[:half] += 0.15 / half
        p[-half:] -= 0.15 / half
        assert _skewed(rng.multinomial(100 * S, p))


@pytest.mark.gpu
@pytest.mark.parametrize("B", [1, 8])
def test_every_emitted_row_is_a_solution(formulas, B):
    """At any B every emitted row is in the listed solution set."""
    for formula in formulas:
        assert _counts(formula, 20 * len(formula[3]), B).sum() > 0


@pytest.mark.gpu
def test_a_batch_of_decisions_as_wide_as_the_support_is_exactly_uniform(formulas):
    """`B = |support|` is uniform over the solutions, on each formula and not on average."""
    for formula in formulas:
        _, _, support, sols = formula
        counts = _counts(formula, 100 * len(sols), len(support))
        assert not _skewed(counts), f"B = |support| = {len(support)} is skewed over {len(sols)}"
