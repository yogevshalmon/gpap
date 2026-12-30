"""Random formulas, shared by the test suite and `gpap gate`: the generators, and the shapes the
gate draws its cases from.

Literals are DIMACS (`+v` / `-v`, 1-based), and `rng` is a `random.Random`.
"""
import random

from gpap.gate.reference import lit_idx, ref_bcp


def random_cnf(rng, nv, nc, kmin=1, kmax=4):
    """`nc` clauses of kmin..kmax distinct variables with random polarity; `rng` is a
    `random.Random`.

    `kmin` decides what the formula is good for. At kmin=1 a formula of any size almost always
    holds a contradictory pair of unit clauses, so it is UNSAT before a single decision. kmin=2
    gives real implication chains without that, and kmin=3 at a low clause ratio leaves
    solutions to find."""
    out = []
    for _ in range(nc):
        vs = rng.sample(range(1, nv + 1), rng.randint(min(kmin, nv), min(kmax, nv)))
        out.append([v if rng.random() < 0.5 else -v for v in vs])
    return out


def random_assumptions(rng, nv, n, wmin=0, wmax=4):
    """`n` assumption sets of wmin..wmax distinct variables, random polarity."""
    return [[v if rng.random() < 0.5 else -v
             for v in rng.sample(range(1, nv + 1), rng.randint(min(wmin, nv), min(wmax, nv)))]
            for _ in range(n)]


def planted_model(rng, nv):
    """A random model of variables 1..nv, as {v: bool}."""
    return {v: rng.random() < 0.5 for v in range(1, nv + 1)}


def planted_clauses(rng, nv, n, lens, model, among=None):
    """`n` random clauses of the given lengths over `among` (default every variable), each
    satisfied by `model`."""
    among = list(among) if among is not None else list(range(1, nv + 1))
    out = []
    while len(out) < n:
        vs = rng.sample(among, rng.choice(lens))
        c = [v if rng.random() < 0.5 else -v for v in vs]
        if any((lit > 0) == model[abs(lit)] for lit in c):
            out.append(c)
    return out


def failed_chain(rng, links, noise):
    """A chain of failed literals no single round finds more than one link of: p_0 fails at the
    root, and p_i fails only once ~p_{i-1} holds, through (p_{i-1} | ~p_i | q_i) and
    (p_{i-1} | ~p_i | ~q_i). The variables are shuffled, so a pass in index order does not
    follow the chain by luck, and `noise` planted clauses on other variables surround it (on
    the chain's own they would let a link fail early, through another path)."""
    nv = 2 * links + 40
    perm = list(range(1, nv + 1))
    rng.shuffle(perm)
    p = perm[:links]
    q = perm[links:2 * links]
    clauses = [[-p[0], q[0]], [-p[0], -q[0]]]
    for i in range(1, links):
        clauses += [[p[i - 1], -p[i], q[i]], [p[i - 1], -p[i], -q[i]]]
    model = planted_model(rng, nv)
    for v in p:
        model[v] = False
    clauses += planted_clauses(rng, nv, noise, [2, 3, 4], model, among=perm[2 * links:])
    rng.shuffle(clauses)
    return nv, clauses, p


def deep_fold(rng):
    """A formula one fold settles almost entirely: ~x1 forces x2 .. x120 through binary clauses,
    and every long clause holds the negation of one of them, so the fold's trail reaches every
    packed word (the rebase's streaming branch)."""
    n = 120
    clauses = [[-1, 121], [-1, -121]]                  # x1 fails at the root
    clauses += [[1, 2]] + [[-i, i + 1] for i in range(2, n)]
    model = {v: True for v in range(1, 200)}
    model[1] = False
    for _ in range(400):
        a, b = rng.sample(range(2, n + 1), 2)
        c = rng.randrange(n + 2, 200)
        clauses.append([-a, b, c if rng.random() < 0.5 else -c])
    clauses += planted_clauses(rng, 199, 200, [3], model)
    return 199, clauses


def implied_clauses(rng, formula, nv, n):
    """Clauses the formula implies, with literals to spare: a formula clause padded with other
    literals (a superset of an implied clause is implied), and the negation of an assumption set
    that propagates to a conflict."""
    out = []
    while len(out) < n:
        if rng.random() < 0.5:
            base = list(rng.choice(formula))
            pad = [v if rng.random() < 0.5 else -v for v in rng.sample(range(1, nv + 1), 4)
                   if v not in {abs(x) for x in base}]
            c = base + pad
            rng.shuffle(c)
            out.append(c)
        else:
            s = [v if rng.random() < 0.5 else -v for v in rng.sample(range(1, nv + 1), 6)]
            conflict, _ = ref_bcp(formula, [lit_idx(l) for l in s])
            if conflict:
                out.append([-l for l in s])
    return out


def chain_resolvent(rng, formula, size):
    """The resolvent of a chain of `formula`'s clauses, grown to `size` literals or more: start
    from one clause, then again and again take a literal l of the resolvent and a clause that
    holds -l and whose other variables are new to the chain, and put that clause's other
    literals in l's place. Resolution is sound, so the formula implies the resolvent.

    Why vivification mostly keeps it: the clauses used form a tree, joined at the resolved
    literals, and every literal of the resolvent sits in exactly one of them. With one literal
    of the resolvent true and the others false, each clause of the tree but the one holding the
    true literal is left with the one literal that leads toward it, and forces it: nothing is
    falsified. So a test of the walk conflicts only through the formula's other clauses, which a
    sparse formula makes rare. With every literal false no clause is left to absorb the forcing,
    and unit propagation reaches a conflict.

    Returns (resolvent, leaf pivots, the chain's variables), or None where the chain cannot
    grow that far. A leaf pivot is a resolved literal l whose clause's other literals all
    reached the resolvent: with l put back in the clause, those literals false force l false."""
    by_lit = {}
    for ci, c in enumerate(formula):
        if len({abs(x) for x in c}) == len(c):          # a variable twice: not a chain link
            for l in c:
                by_lit.setdefault(l, []).append(ci)
    start = rng.choice(sorted({ci for cis in by_lit.values() for ci in cis}))
    res = list(formula[start])
    seen = {abs(l) for l in res}
    used = {start}
    steps = []                                          # (resolved literal, literals put in)
    while len(res) < size:
        links = [(l, ci) for l in res for ci in by_lit.get(-l, ())
                 if ci not in used and not ({abs(x) for x in formula[ci]} - {abs(l)}) & seen]
        if not links:
            return None
        l, ci = rng.choice(links)
        added = [x for x in formula[ci] if x != -l]
        res.remove(l)
        res += added
        seen |= {abs(x) for x in added}
        used.add(ci)
        steps.append((l, added))
    return res, [l for l, added in steps if all(x in res for x in added)], seen


def long_implied_clauses(rng, formula, nv, n, lo=20, hi=60, pads=2, back=2):
    """`n` clauses of lo..hi literals that `formula` implies and that keep most of their
    literals under vivification, with a few to lose: the resolvent of a chain of the formula's
    clauses (chain_resolvent, which says why it stays), `pads` literals over variables outside
    the chain, and `back` of the chain's leaf pivots, shuffled. A superset of an implied
    clause is implied.

    What the extra literals are for, by the chain alone: the walk removes a pad (the resolvent
    false is a conflict), and a leaf pivot either goes or stays in place of its clause's
    literals, as their order has it; the prefix rule drops a leaf pivot that comes after its
    clause's literals, and ends the clause at the resolvent's last literal, which the others
    force true. The formula's other clauses, and two extra literals together, can change any
    one of these: a test takes its answer from the reference, and asserts only how often
    literals stay. `formula` must be sparse and wide enough for chains this long."""
    out = []
    for _ in range(1000 * n):
        if len(out) == n:
            break
        got = chain_resolvent(rng, formula, rng.randint(lo, hi) - pads - back)
        if got is None:
            continue
        res, leaf_pivots, chain_vars = got
        if len(leaf_pivots) < back or not lo <= len(res) + pads + back <= hi:
            continue
        outside = [v for v in range(1, nv + 1) if v not in chain_vars]
        c = res + [v if rng.random() < 0.5 else -v for v in rng.sample(outside, pads)]
        c += rng.sample(leaf_pivots, back)
        rng.shuffle(c)
        out.append(c)
    assert len(out) == n, "the formula has no chains this long: make it wider or less sparse"
    return out


# ---------------------------------------------------------------- the gate's shapes

def _mixed(rng):
    nv = rng.randint(60, 200)
    return nv, random_cnf(rng, nv, int(nv * rng.uniform(1.5, 4)), kmin=2, kmax=6)


def _sparse3(rng, nc=None):
    """3-literal clauses at a ratio of 3 to 3.5, where solutions exist but propagation is busy."""
    nc = nc or rng.randint(200, 900)
    nv = int(nc / rng.uniform(3, 3.5))
    return nv, random_cnf(rng, nv, nc, kmin=3, kmax=3)


def _planted(rng):
    nv = rng.randint(40, 160)
    model = planted_model(rng, nv)
    return nv, planted_clauses(rng, nv, int(nv * 2.4), [2, 2, 3, 3, 4], model)


def _binary(rng):
    nv = rng.randint(80, 250)
    return nv, planted_clauses(rng, nv, int(nv * 1.2), [2], planted_model(rng, nv))


def _messy(rng):
    """What a clean generator never writes: repeated literals, clauses that are always true, units
    (satisfied by one planted model, so the root holds), and variables no clause uses."""
    nv = rng.randint(80, 160)
    used = list(range(1, nv - 15))
    model = planted_model(rng, nv)
    out = planted_clauses(rng, nv, 2 * nv, [1, 2, 3, 3, 4, 4, 5], model, among=used)
    for _ in range(20):
        c = rng.choice(out)
        out.append(c + [rng.choice(c)])
        v = rng.choice(used)
        out.append([v, rng.choice(used), -v])
    rng.shuffle(out)
    return nv, out


def _empty(rng):
    nv, clauses = _mixed(rng)
    clauses.insert(rng.randrange(len(clauses)), [])
    return nv, clauses


def _chain(rng):
    """One implication chain through 300 shuffled variables, a third of its links through a
    3-literal clause with a literal the chain has already made false."""
    n = 300
    x = list(range(1, n + 1))
    rng.shuffle(x)
    clauses = [[-x[0], x[1]]]
    for i in range(1, n - 1):
        side = [-x[rng.randrange(i)]] if rng.random() < 0.33 else []
        clauses.append([-x[i], x[i + 1]] + side)
    clauses += planted_clauses(rng, n + 40, 60, [3, 4], {v: True for v in range(1, n + 41)})
    rng.shuffle(clauses)
    return n + 40, clauses


def _failed(rng):
    nv, clauses, _ = failed_chain(rng, rng.randint(5, 40), 60)
    return nv, clauses


def _long(rng):
    """One clause of 5,000 literals beside 300,000 variables: no int32 packed word counts that far
    and names that many, so the engine runs its int64 word."""
    nv = 300_000
    clauses = random_cnf(rng, 300, 600, kmin=2, kmax=3)
    clauses.append([v if rng.random() < 0.5 else -v for v in rng.sample(range(1, nv + 1), 5000)])
    return nv, clauses


#: What a random case is drawn from, in turn. A shape is here for the edge its name says; the
#: sizes around 2,048 clauses straddle the count where the engine changes kernels
#: (`gpap_dispatch_wave`).
SHAPES = {
    "mixed": _mixed,
    "sparse3": _sparse3,
    "planted": _planted,
    "binary": _binary,
    "messy": _messy,
    "empty": _empty,
    "chain": _chain,
    "failed": _failed,
    "fold": deep_fold,
    "below": lambda rng: _sparse3(rng, rng.randint(2040, 2047)),
    "above": lambda rng: _sparse3(rng, rng.randint(2048, 2056)),
    "long": _long,
}


def random_formula(seed: int, i: int) -> tuple:
    """Case `i` of `seed`: (shape, variables, clauses). It depends on the two numbers alone, so any
    case can be drawn again by itself."""
    shape = list(SHAPES)[i % len(SHAPES)]
    nv, clauses = SHAPES[shape](random.Random(f"gate-{seed}-{i}"))
    return shape, nv, clauses
