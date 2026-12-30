"""Two answers to one call: the same, or what differs.

The verdicts: `same`; `different`; `broken`, where a side failed; `new`, where the other answer is
missing and nothing is wrong with this one; `unanswered`, where the device could not take the call.
Only `same` is evidence that nothing changed. What gpap.h refuses is part of what it promises, so
one refusal by its rules is the same as another and never the same as an answer.

All the rules are here: `judge` holds one line to another, `settle` decides a call under a setting.
Both are functions of what the sides said, and tests/gate/test_rules.py walks every combination.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FAILED = ("error", "crash", "timeout", "not tried")
ANSWERS = ("ok", "rule")        # the outcomes gpap.h fixes
#: What it refuses where the formula's units conflict.
MAY_REFUSE = ("vivify", "vivify_prefix", "marks")
BAD = ("different", "broken")   # the verdicts that fail a run
ERR_MEMORY = 6                  # GPAP_ERR_MEMORY
#: How a verdict names what it compares: whose line `base` is, and when each of the two was said.
VERSIONS = ("the old side", "before", "now")
SETTING = ("the default run", "by default", "under the setting")


@dataclass(frozen=True)
class Diff:
    field: str                  # the answer's array
    index: "int | None"         # the first item that differs; None for a single number
    base: str
    head: str
    count: int                  # how many items differ


@dataclass
class Verdict:
    case: str
    call: str
    kind: str                   # "same", "different", "broken", "new" or "unanswered"
    diffs: "list[Diff]" = field(default_factory=list)
    text: str = ""
    tried: bool = True          # False: given up after other calls had failed


def _show(a, i) -> str:
    return str(np.asarray(a[i]).tolist()) if i < len(a) else "nothing"


def _diff(name: str, a, b) -> "Diff | None":
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim == 0 or b.ndim == 0:
        return None if np.array_equal(a, b) else Diff(name, None, str(a), str(b), 1)
    n = min(len(a), len(b))
    if a.shape[1:] != b.shape[1:]:
        return Diff(name, 0, _show(a, 0), _show(b, 0), max(len(a), len(b)))
    unequal = (a[:n] != b[:n]).reshape(n, -1).any(axis=1) if n else np.zeros(0, dtype=bool)
    count = int(unequal.sum()) + abs(len(a) - len(b))
    if not count:
        return None
    first = int(np.argmax(unequal)) if unequal.any() else n
    return Diff(name, first, _show(a, first), _show(b, first), count)


def diff_arrays(base: dict, head: dict) -> "list[Diff]":
    """Where two answers part, array by array; [] when they are the same answer."""
    out = []
    for name in dict.fromkeys([*base, *head]):
        if name not in head or name not in base:
            there = base if name in base else head
            what = f"{np.asarray(there[name]).size} values"
            out.append(Diff(name, None, *((what, "nothing") if there is base
                                          else ("nothing", what)), 1))
        elif (d := _diff(name, base[name], head[name])) is not None:
            out.append(d)
    return out


def outcome(line: "dict | None") -> str:
    """What one side did with a call: "ok"; "rule", refused as gpap.h says it is for this formula;
    "room", the device could not take it, for its memory, because it has the scalar kernel alone or
    because there is none; "refused", for a reason no rule gives; "failed"; or "absent", where there
    is no such side or it does not know the call. "room" is what a side says, and no excuse by
    itself: `judge` takes it for one only where the other side says the same."""
    if line is None or line["status"] == "unknown":
        return "absent"
    if line["status"] == "ok":
        return "ok"
    if line["status"] in FAILED:
        return "failed"
    if (line["status"] == "no device" or line["code"] == ERR_MEMORY
            or line["notes"].get("scalar_only")):
        return "room"
    refuted = line["notes"].get("root_conflict") and line["call"] in MAY_REFUSE
    return "rule" if refuted else "refused"


def judge(case: str, call: str, base: "dict | None", head: "dict | None",
          names=VERSIONS) -> Verdict:
    """The verdict on one call. `base` and `head` are result lines with their answer's arrays under
    "arrays"; `base` is None where there is no other side."""
    was, now = outcome(base), outcome(head)
    who, before, after = names
    if now in ("failed", "absent", "refused"):
        what = ("no answer" if head is None else
                f"refused, and no rule says why: {head['message']}" if now == "refused" else
                f"{head['status']}: {head['message']}")
        return Verdict(case, call, "broken", text=what,
                       tried=head is None or head["status"] != "not tried")
    if was == "failed":
        return Verdict(case, call, "broken", text=f"{who}: {base['status']}: {base['message']}",
                       tried=base["status"] != "not tried")
    if now == "room":
        what = f"the device could not take it {after}: {head['message']}"
        return Verdict(case, call, *(("different", [], f"answered {before}, and {what}")
                                     if was in ANSWERS else ("unanswered", [], what)))
    if was in ("absent", "room", "refused"):
        return Verdict(case, call, "new", text="" if base is None else
                       f"no answer from {who}: {base['message']}")
    if was != now:
        return Verdict(case, call, "different", text=(
            f"answered {before}, refused {after}: {head['message']}" if now == "rule" else
            f"refused by rule {before}, answered {after}: {base['message']}"))
    if now == "rule":
        return Verdict(case, call, "same", text=head["message"])
    diffs = diff_arrays(base["arrays"], head["arrays"])
    return Verdict(case, call, "different" if diffs else "same", diffs,
                   "; ".join(describe(d, before, after) for d in diffs))


def settle(v: Verdict, default: "dict | None", old: "dict | None", new: "dict | None") -> Verdict:
    """The verdict on a call under a setting that `v`, the new side's answer there held to its own
    `default`, leaves open or finds wrong. `old` and `new` are the two versions under the setting.

    A setting never changes an answer, so two answers of the new side that differ are a difference
    whatever the old side does, and a failure is a failure: the old side's word is only added.
    Everything else has no answer of its own to be held to, and the old side's decides: a call that
    the device cannot take, or that it takes under the setting alone."""
    held = judge(v.case, v.call, old, new)
    own = v.kind in BAD and (outcome(new) not in (*ANSWERS, "room")
                             or outcome(default) in ANSWERS and outcome(new) in ANSWERS)
    if not own:
        return v if held.kind == "new" and old is None or v.kind == "same" and held.kind in (
            "new", "unanswered") else held
    if old is not None:
        v.text += "\n    the old version there: " + (
            "this same answer" if held.kind == "same" else
            f"another answer: {held.text}" if outcome(old) in ANSWERS and outcome(new) in ANSWERS
            else "it answers" if outcome(old) == "ok"
            else f"refuses it by rule: {old['message']}" if outcome(old) == "rule"
            else f"{old['status']}: {old['message']}")
    return v


def describe(d: Diff, before: str = "before", after: str = "now") -> str:
    where = "" if d.index is None else f"[{d.index}]"
    more = f", and {d.count - 1:,} more" if d.count > 1 else ""
    return f"{d.field}{where}: {d.base} {before}, {d.head} {after}{more}"
