"""Pure-Python unit propagation and vivification: the oracle the engine's kernels are held to, by the
test suite and by `gpap gate`.

BCP fixpoints are confluent: for a formula and a decision set, the fixpoint and whether it
conflicts do not depend on propagation order. So a simple worklist implementation and the engine
must agree exactly on the conflict flag and on the assigned literals of every row that did not
conflict. A conflicted row's partial state depends on order and is not compared. Whether a
vivification test conflicts, and which literals a set of false literals forces, are facts of the
same fixpoint: every face of `gpap_vivify` must give exactly `ref_walk`'s or `ref_prefix`'s
clauses, whatever the kernel, the window, the rows or the order the clauses run in.

`ref_bcp` is the plain statement of the rule. `Propagator` gives the same answers on one formula
many times over; it is written apart from `ref_bcp`, and tests/gate/test_generate.py holds the two
together.
"""
from collections import defaultdict


def lit_idx(ext: int) -> int:
    return 2 * (abs(ext) - 1) + (0 if ext > 0 else 1)


def ref_bcp(clauses: list, decisions: list[int]) -> tuple[bool, frozenset]:
    """Unit-propagate `decisions` (literal indices, applied in order; duplicates are skipped,
    l and ~l together conflict) over `clauses` (DIMACS literals), including the formula's own
    unit clauses. Returns (conflict, set of assigned literal indices). A clause is the SET of its
    literals: (x1 | x1 | x2) forces x1 once x2 is false, exactly as (x1 | x2) does."""
    idx_clauses = [list(dict.fromkeys(lit_idx(x) for x in c)) for c in clauses]
    contains: dict[int, list[int]] = defaultdict(list)
    for ci, lits in enumerate(idx_clauses):
        for l in lits:
            contains[l].append(ci)

    asg: set[int] = set()
    newly: list[int] = []
    conflict = False

    def assign(lit: int) -> None:
        nonlocal conflict
        if lit in asg:
            return
        if (lit ^ 1) in asg:
            conflict = True
            return
        asg.add(lit)
        newly.append(lit)

    for lit in decisions:
        if conflict:
            break
        assign(lit)

    work = list(range(len(idx_clauses)))      # initial pass catches the formula's own units
    while not conflict and (work or newly):
        while newly and not conflict:
            lit = newly.pop()
            work.extend(contains[lit ^ 1])    # clauses that just lost a literal
        if conflict or not work:
            break
        lits = idx_clauses[work.pop()]
        if any(l in asg for l in lits):       # satisfied: never forces
            continue
        free = [l for l in lits if (l ^ 1) not in asg]
        if not free:                          # every literal falsified
            conflict = True
        elif len(free) == 1:                  # unit: force the survivor
            assign(free[0])
    return conflict, frozenset(asg)


def assigned_set(assignment_row) -> frozenset:
    """Engine (2N,) int8 assignment row -> set of TRUE lit indices."""
    return frozenset(i for i, v in enumerate(assignment_row.tolist()) if v == 1)


def ref_walk(formula, clause, propagate=None):
    """The walk on one clause with the reference BCP: the shortened clause, and its tests (one
    per literal tested). `propagate` is `Propagator(formula).run`, for many clauses of one
    formula."""
    propagate = propagate or (lambda decisions: ref_bcp(formula, decisions))
    cur = list(clause)
    p = tests = 0
    while p < len(cur):
        if len(cur) < 2:
            break
        test = [lit_idx(cur[p])] + [lit_idx(-l) for j, l in enumerate(cur) if j != p]
        conflict, _ = propagate(test)
        tests += 1
        if conflict:
            del cur[p]
        else:
            p += 1
    return cur, tests


def ref_prefix(formula, clause, propagate=None):
    """The prefix rule on one clause with the reference BCP: the literals go false one at a
    time on top of the kept ones before; one already false goes, one already true or a conflict
    ends the clause there. A clause keeps its first literal when every literal goes. Returns the
    shortened clause and its tests: one per literal set false and propagated, the kept ones."""
    propagate = propagate or (lambda decisions: ref_bcp(formula, decisions))
    kept = []
    for l in clause:
        conflict, asg = propagate([lit_idx(-x) for x in kept])
        assert not conflict
        if lit_idx(l) in asg:
            return kept + [l], len(kept)
        if lit_idx(-l) in asg:
            continue
        kept.append(l)
        if propagate([lit_idx(-x) for x in kept])[0]:
            return kept, len(kept)
    return (kept or list(clause[:1])), len(kept)


class Propagator:
    """`ref_bcp` on one formula, its occurrence lists built once. `root` holds the literals that
    follow from the formula's units and from what `fold` made permanent; every `run` starts from
    it and leaves it as it was. `unsat` is True once the root itself conflicts."""

    def __init__(self, clauses: list):
        self._clauses = [tuple(dict.fromkeys(lit_idx(x) for x in c)) for c in clauses]
        self._holds: dict[int, list[int]] = defaultdict(list)
        for ci, lits in enumerate(self._clauses):
            for l in lits:
                self._holds[l].append(ci)
        self.root: frozenset = frozenset()
        self.unsat = any(not c for c in self._clauses)
        if not self.unsat:
            self.fold([c[0] for c in self._clauses if len(c) == 1])

    def run(self, decisions: list) -> tuple:
        """(conflict, the set of assigned literal indices, the root's included)."""
        if self.unsat:
            return True, self.root
        true = set(self.root)
        queue = []
        for l in decisions:
            if l ^ 1 in true:
                return True, frozenset(true)
            if l not in true:
                true.add(l)
                queue.append(l)
        at = 0
        while at < len(queue):
            false = queue[at] ^ 1
            at += 1
            for ci in self._holds.get(false, ()):
                left = None
                for l in self._clauses[ci]:
                    if l in true:
                        break                       # satisfied
                    if l ^ 1 not in true:
                        if left is not None:
                            break                   # two literals still open
                        left = l
                else:
                    if left is None:
                        return True, frozenset(true)
                    true.add(left)
                    queue.append(left)
        return False, frozenset(true)

    def fold(self, units: list) -> bool:
        """Make `units` (literal indices) and what follows from them permanent; False where they
        conflict, and the formula is `unsat` from then on."""
        conflict, assigned = self.run(units)
        self.unsat = conflict
        if not conflict:
            self.root = assigned
        return not conflict
