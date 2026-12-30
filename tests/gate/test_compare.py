"""What the gate says about one call on one case, from what each side answered."""
import numpy as np
import pytest

from gpap.gate.cases import CALLS
from gpap.gate.compare import Diff, diff_arrays, judge, outcome

A = {"implied": np.arange(5, dtype=np.int32)}
B = {"implied": np.array([0, 1, 9, 3, 9], dtype=np.int32)}


def line(status, arrays=None, message="", code=0, root_conflict=False):
    return {"call": "vivify", "status": status, "arrays": arrays, "message": message, "code": code,
            "notes": {"root_conflict": root_conflict}}


OK, OTHER = line("ok", A), line("ok", B)
RULE = line("refused", code=5, root_conflict=True)      # gpap.h refuses this one
ROOM = line("refused", code=6)                          # it did not fit the device
NO_KERNEL = line("refused", code=5)                     # and nothing says why
SCALAR_ONLY = {**NO_KERNEL, "notes": {"scalar_only": True}}     # the device has no such kernel


@pytest.mark.parametrize("base, head, kind", [
    (OK, OK, "same"), (OK, OTHER, "different"),
    (RULE, RULE, "same"), (OK, RULE, "different"), (RULE, OK, "different"),
    (ROOM, ROOM, "unanswered"), (OK, ROOM, "different"), (ROOM, OK, "new"),
    (RULE, ROOM, "different"),
    (NO_KERNEL, NO_KERNEL, "broken"), (OK, NO_KERNEL, "broken"), (NO_KERNEL, OK, "new"),
    (None, OK, "new"), (line("unknown"), OK, "new"), (None, RULE, "new"),
    (None, ROOM, "unanswered"), (None, NO_KERNEL, "broken"),
    (OK, line("error"), "broken"), (OK, line("crash"), "broken"), (OK, line("unknown"), "broken"),
    (line("error"), line("error"), "broken"), (None, line("timeout"), "broken"),
    (line("crash"), OK, "broken"), (RULE, line("crash"), "broken"),
    (SCALAR_ONLY, SCALAR_ONLY, "unanswered"), (OK, SCALAR_ONLY, "different"),
    (SCALAR_ONLY, OK, "new"),
])
def test_every_pair_of_outcomes_has_one_verdict(base, head, kind):
    """What gpap.h fixes includes what it refuses: a rule's refusal lost or gained is a difference,
    and only the same one twice is the same. A call that did not fit was not answered, whoever
    asked; a refusal no rule explains is a failure, and a failure never matches another."""
    assert judge("random:1:0", "check", base, head).kind == kind


def test_the_verdict_says_whose_failure_it_was():
    """A crash of the old side must not read as the change's fault."""
    assert "old side" in judge("c", "check", line("crash", message="signal 11"), OK).text
    assert "old side" not in judge("c", "check", OK, line("error", message="boom")).text
    assert "boom" in judge("c", "check", OK, line("error", message="boom")).text


def test_an_answer_without_an_old_one_says_why():
    """"Nothing to compare" is no use to a reader who cannot see whether the old version crashed,
    did not fit or never had the call."""
    assert "9 GB" in judge("c", "check", line("refused", code=6, message="9 GB"), OK).text
    assert "no kernel k" in judge("c", "check", line("refused", code=5, message="no kernel k"),
                                  OK).text
    assert judge("c", "check", line("unknown", message="no call"), OK).text
    assert judge("c", "check", None, OK).text == "", "there is no old side to speak of"


def test_a_difference_names_the_first_item_and_counts_the_rest():
    """The report can point at one assumption set, not only say that two arrays differ."""
    assert diff_arrays(A, B) == [Diff("implied", 2, "2", "9", 2)]
    assert diff_arrays(A, {"implied": A["implied"].copy()}) == []


def test_a_row_of_a_matrix_is_one_item():
    """Tuples, clauses and models are rows: three wrong literals in one are one wrong item."""
    a, b = np.zeros((4, 3), np.int32), np.zeros((4, 3), np.int32)
    b[1] = 7
    assert diff_arrays({"clauses": a}, {"clauses": b}) == [
        Diff("clauses", 1, "[0, 0, 0]", "[7, 7, 7]", 1)]


def test_answers_of_different_length_differ():
    """One clause more on one side is reported at the first place they part, not as an error."""
    a = np.array([[1, 2], [3, 4], [5, 6]])
    d, = diff_arrays({"clauses": a}, {"clauses": np.delete(a, 1, axis=0)})
    assert (d.index, d.base, d.head) == (1, "[3, 4]", "[5, 6]") and d.count >= 1
    d, = diff_arrays({"clauses": a}, {"clauses": a[:2]})
    assert (d.index, d.base, d.head) == (2, "[5, 6]", "nothing")
    assert diff_arrays({"n": np.int64(3)}, {"n": np.int64(4)}) == [Diff("n", None, "3", "4", 1)]


def test_an_array_only_one_side_has_is_a_difference():
    """An answer that lost a part is not the same answer."""
    d, = diff_arrays({**A, "root": np.arange(2)}, A)
    assert (d.field, d.head) == ("root", "nothing")


def test_what_needs_a_formula_that_is_not_refuted_may_be_refused():
    """gpap.h refuses to vivify where the formula's own units conflict, so every call that vivifies
    alone may be refused there and no other: `update` stops vivifying once its engine is refuted."""
    said = {call: outcome({"call": call, "status": "refused", "code": 5, "message": "",
                           "notes": {"root_conflict": True}}) for call in CALLS}
    assert {k for k, v in said.items() if v == "rule"} == {"vivify", "vivify_prefix", "marks"}
