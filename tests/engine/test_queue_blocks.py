"""The queue's block rule (`gpap::queue_next_block`, cpp/src/queue_blocks.cpp) through its test
driver, with no device: how many sets the next queued launch takes (issues 89 and 94). A launch
ends with its slowest set, so where time does not matter (no budget, no kernel watchdog) every
launch takes the most sets one launch may, and the clock decides nothing. A call whose launches
stop themselves at their deadline (issue 94) takes them too, under a budget or a watchdog.
Where time matters and a launch cannot stop, the rule is the one before issue 89: the caller's
chunk, then eightfold growth from what ran while launches stay under 50 ms and fit the deadline.

`_rule` is the rule as cpp/src/queue_blocks.hpp and docs/ENGINE.md §6b state it, and the tests
compare the driver with it. The driver is built beside the examples (scripts/build_core.sh).
"""
import random
import subprocess

import pytest

from tests.support import example_binary, need_binary

pytestmark = pytest.mark.core

DRIVER = example_binary("gpap_test_queue_blocks")
INF = float("inf")
CAP = 1 << 20
FIELDS = ("first", "last", "max_jobs", "last_s", "seconds_left", "watchdog", "stop")


def _constants() -> tuple:
    """The driver's constants: the short launch's seconds, the host slice's literals and a
    watchdog's slice in seconds."""
    need_binary(DRIVER)
    out = subprocess.run([str(DRIVER), "--constants"], capture_output=True, text=True,
                         timeout=60, check=True).stdout.split()
    return float(out[0]), int(out[1]), float(out[2])


def _short_launch_s() -> float:
    return _constants()[0]


def _work(**kw) -> dict:
    w = {"first": 512, "last": 0, "max_jobs": CAP, "last_s": 0.0, "seconds_left": INF,
         "watchdog": 0, "stop": 0}
    w.update(kw)
    return w


def _fmt(v) -> str:
    return "inf" if v == INF else repr(v)


def _blocks(*works) -> list:
    """The driver's next block for each work."""
    need_binary(DRIVER)
    lines = "".join(" ".join(_fmt(w[k]) for k in FIELDS) + "\n" for w in works)
    out = subprocess.run([str(DRIVER)], input=lines, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    got = [int(x) for x in out.stdout.split()]
    assert len(got) == len(works), out.stdout
    return got


def _rule(w: dict, short_s: float) -> int:
    """The rule as queue_blocks.hpp states it."""
    cap = max(w["max_jobs"], 1)
    if w["stop"] or (not w["watchdog"] and w["seconds_left"] == INF):
        return cap
    if w["last"] <= 0:
        return min(max(w["first"], 1), cap)
    last = min(w["last"], cap)
    if w["last"] > w["first"] and w["last_s"] >= short_s:
        return last
    if 8.0 * w["last_s"] >= w["seconds_left"]:
        return last
    return min(8 * last, cap)


def test_without_a_budget_or_a_watchdog_every_launch_takes_the_cap():
    """Where neither a budget nor a watchdog bounds a call, every launch takes the most sets one
    launch may, the first included: each launch pays for its slowest set once (issue 89), so the
    fewest launches are fastest, however long a launch took."""
    works = [_work(), _work(last=4096, last_s=0.001), _work(last=4096, last_s=30.0),
             _work(last=3, first=4, last_s=0.0), _work(max_jobs=1000)]
    assert _blocks(*works) == [CAP, CAP, CAP, CAP, 1000]


def test_without_a_budget_or_a_watchdog_the_clock_decides_nothing():
    """So such a call repeats its launches: no launch's seconds, and no history, move the rule's
    answer."""
    rng = random.Random(3)
    works = [_work(first=rng.randint(1, CAP), last=rng.choice([0, rng.randint(1, CAP)]),
                   last_s=rng.choice([0.0, 1e-6, 0.05, 0.4, 100.0])) for _ in range(300)]
    assert set(_blocks(*works)) == {CAP}


@pytest.mark.parametrize("budget, watchdog", [(10.0, 0), (INF, 1), (10.0, 1), (-1.0, 1)])
def test_a_call_that_can_stop_takes_the_cap_whatever_its_deadline(budget, watchdog):
    """A launch that stops itself at its deadline needs no short launches (issue 94): under a
    budget, a watchdog or both, a deadline already past included, every launch takes the most
    sets one launch may, whatever the launches before it took."""
    works = [_work(stop=1, seconds_left=budget, watchdog=watchdog, **h) for h in
             ({}, {"last": 4096, "last_s": 30.0}, {"last": 3, "first": 4, "last_s": 1e-6})]
    assert _blocks(*works) == [CAP, CAP, CAP]


def test_a_watchdogs_slice_is_at_most_half_the_shortest_common_watchdog():
    """Where launches stop themselves, a watchdog's launch runs for a slice and the next one
    resumes it. A row stops only between sets, so the sets running when the slice ends finish
    after it: the slice is at most half the shortest common watchdog, Windows' 2 s TDR, which
    leaves them as long again."""
    assert 0 < _constants()[2] <= 1.0


@pytest.mark.parametrize("budget, watchdog", [(10.0, 0), (INF, 1), (10.0, 1)])
def test_where_time_matters_the_rule_is_the_one_before_issue_89(budget, watchdog):
    """With a budget, or on a device with a kernel watchdog, a call whose launches cannot stop
    themselves (no device clock, or GPAP_QUEUE_CLOCK=0) keeps the rule before issue 89
    (PROBE_QUEUE_FINDINGS.md §5, §12): the caller's chunk first; then eight times what ran, the
    second block whatever the first took; the last size again once a launch past the first chunk
    took 50 ms, or when eight times the last launch reaches the seconds left; never past the
    cap."""
    s = _short_launch_s()
    base = {"seconds_left": budget, "watchdog": watchdog}
    cases = [
        (_work(**base), 512),                                           # the caller's chunk
        (_work(last=512, last_s=1.0, **base), 4096),                    # the second block
        (_work(last=4096, last_s=s, **base), 4096),                     # 50 ms: stops growing
        (_work(last=4096, last_s=s / 2, **base), 32768),                # under it: grows
        (_work(first=4, last=2, last_s=0.001, **base), 16),             # from what ran
        (_work(last=CAP // 2, last_s=0.001, **base), CAP),              # the cap
    ]
    works = [w for w, _ in cases]
    assert _blocks(*works) == [want for _, want in cases]
    assert _blocks(*works) == [_rule(w, s) for w in works]


def test_a_budget_stops_growth_when_eight_launches_would_pass_it():
    """A block grows only while eight times the last launch fits what is left of the deadline,
    which is checked between launches, so a sweep ends within about one launch of it."""
    w = dict(last=4096, last_s=0.001)
    assert _blocks(_work(seconds_left=0.008, **w), _work(seconds_left=0.0081, **w),
                   _work(seconds_left=-1.0, **w)) == [4096, 32768, 4096]


def test_degenerate_inputs_stay_in_range():
    """A cap or a chunk of zero, a chunk or a launch past the cap, a past deadline, a cap so
    large that eight times the last launch passes the 64-bit range: always in [1, max_jobs]."""
    top = (1 << 63) - 1
    got = _blocks(_work(max_jobs=0), _work(max_jobs=-5, seconds_left=1.0),
                  _work(first=0, seconds_left=1.0), _work(first=CAP * 4, seconds_left=1.0),
                  _work(last=CAP * 4, last_s=0.001, seconds_left=1.0, watchdog=1),
                  _work(last=1 << 62, max_jobs=top, last_s=0.001, seconds_left=1.0, watchdog=1))
    assert got == [1, 1, 1, CAP, CAP, top]


def test_random_calls_follow_the_design():
    """Random works, with and without a budget, a watchdog or a stop, against the design's
    rule."""
    s = _short_launch_s()
    rng = random.Random(7)
    works = []
    for _ in range(2000):
        first = rng.randint(1, 1 << 16)
        works.append(_work(first=first, last=rng.choice([0, first, rng.randint(1, CAP)]),
                           max_jobs=rng.choice([CAP, rng.randint(1, CAP)]),
                           last_s=rng.choice([0.0, s / 2, s, rng.uniform(0, 2)]),
                           seconds_left=rng.choice([INF, rng.uniform(-1, 20)]),
                           watchdog=rng.randint(0, 1), stop=rng.randint(0, 1)))
    assert _blocks(*works) == [_rule(w, s) for w in works]
