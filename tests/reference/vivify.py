"""Pure-Python reference vivification, the oracle for the vivify kernels (`gpap_vivify`).

Both rules, one clause at a time, over the reference BCP (tests/reference/bcp.py). Whether a
test conflicts, and which literals a set of false literals forces, are facts of the BCP fixpoint,
which is confluent: so every face of `gpap_vivify` must give exactly these clauses, whatever the
kernel, the window, the rows or the order the clauses run in.
"""
from tests.reference.bcp import lit_idx, ref_bcp


def ref_walk(formula, clause):
    """The walk on one clause with the reference BCP: the shortened clause, and its tests (one
    per literal tested)."""
    cur = list(clause)
    p = tests = 0
    while p < len(cur):
        if len(cur) < 2:
            break
        test = [lit_idx(cur[p])] + [lit_idx(-l) for j, l in enumerate(cur) if j != p]
        conflict, _ = ref_bcp(formula, test)
        tests += 1
        if conflict:
            del cur[p]
        else:
            p += 1
    return cur, tests


def ref_prefix(formula, clause):
    """The prefix rule on one clause with the reference BCP: the literals go false one at a
    time on top of the kept ones before; one already false goes, one already true or a conflict
    ends the clause there. A clause keeps its first literal when every literal goes. Returns the
    shortened clause and its tests: one per literal set false and propagated, the kept ones."""
    kept = []
    for l in clause:
        conflict, asg = ref_bcp(formula, [lit_idx(-x) for x in kept])
        assert not conflict
        if lit_idx(l) in asg:
            return kept + [l], len(kept)
        if lit_idx(-l) in asg:
            continue
        kept.append(l)
        if ref_bcp(formula, [lit_idx(-x) for x in kept])[0]:
            return kept, len(kept)
    return (kept or list(clause[:1])), len(kept)


def ref_assumed(formula, clause, window=1):
    """The literals the walk sets by assumption on one clause (`gpap_vivify_stats::assumed`): a
    test's own literals that the state it starts from has not set, up to the first whose negation
    that state holds. A test starts from the formula's own root, or, with a `window` of 2 or more,
    from the window's base, whose literals (every kept one outside the window, false) count once a
    window. A base that conflicts takes its window's literals off with no test of its own."""
    root = ref_bcp(formula, [])[1]
    kept, assumed = [True] * len(clause), 0

    def seed(state, lits):
        new = set()
        for l in map(lit_idx, lits):
            if l ^ 1 in state or l ^ 1 in new:
                return len(new), True
            if l not in state:
                new.add(l)
        return len(new), False

    step = window if window >= 2 else max(len(clause), 1)
    for lo in range(0, len(clause), step):
        hi = min(lo + step, len(clause))
        if sum(kept) < 2:
            break
        if not any(kept[lo:hi]):
            continue
        outside = [-l for j, l in enumerate(clause) if kept[j] and not lo <= j < hi]
        n, conflict = seed(root, outside)
        assumed += n
        base = root
        if not conflict:
            conflict, base = ref_bcp(formula, [lit_idx(l) for l in outside])
        for p in range(lo, hi):
            if not kept[p] or sum(kept) < 2:
                continue
            if conflict:
                kept[p] = False
                continue
            inside = [l if j == p else -l for j, l in enumerate(clause)
                      if kept[j] and lo <= j < hi]
            n, clash = seed(base, inside)
            assumed += n
            if clash or ref_bcp(formula, [lit_idx(l) for l in outside + inside])[0]:
                kept[p] = False
    return assumed
