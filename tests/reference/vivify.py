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
