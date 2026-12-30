"""How the gate's runner (gpap/gate/worker.py) reports a call that went wrong. In the test's own
process, with the library call replaced: a device that fails on demand is not to be had."""
import types

import numpy as np
import pytest

from gpap.gate import worker
from gpap.gate.cases import write_case


@pytest.fixture
def case(tmp_path):
    cnf = tmp_path / "f.cnf"
    cnf.write_text("p cnf 4 3\n1 2 3 0\n-1 2 4 0\n-2 3 4 0\n")
    return write_case("x", cnf, tmp_path, 1)


@pytest.mark.core
@pytest.mark.parametrize("said, status, code", [
    ("device error: launch: GPU driver error \u2014 illegal address", "error", worker.GPU_FAULT),
    ("device error: rows: allocation failed \u2014 out of memory", "refused", 6),
])
def test_mining_cut_short_by_the_device_is_no_answer(case, tmp_path, monkeypatch, said, status,
                                                     code):
    """`mine_entailed` keeps what it had proven when the device fails and returns: for a caller
    that is a result, for the gate it would be a short answer that two failing sides agree on."""
    from gpap import mining
    monkeypatch.setattr(mining, "mine_entailed", lambda *a, **k: types.SimpleNamespace(
        clauses=[[1]], skipped={-1: said}))
    (tmp_path / "answers").mkdir()
    line = worker._one(case, "mine", tmp_path)
    assert (line["status"], line["code"]) == (status, code) and "device error" in line["message"]
    monkeypatch.setattr(mining, "mine_entailed", lambda *a, **k: types.SimpleNamespace(
        clauses=[[4], [1], [2, -3], [-3, 4], [1, 2, 3]], exhausted={1: True, 2: False},
        skipped={2: "cut"}))
    assert worker._one(case, "mine", tmp_path)["status"] == "ok"
    with np.load(worker.answer_path(tmp_path, "x", "mine")) as z:
        assert z["clauses"].tolist() == [[-3, 4, 0], [1, 0, 0], [1, 2, 3], [2, -3, 0], [4, 0, 0]], \
            "a set: the order clauses are found in is nobody's promise"
        assert z["exhausted"].tolist() == [True, False, False]


@pytest.mark.core
def test_a_full_disk_is_not_the_calls_error(case, tmp_path, monkeypatch):
    """The call has answered, and its answer cannot be written: a line that said "error" would call
    a correct version broken."""
    class Ended(BaseException):
        pass

    def ended(status):
        raise Ended(status)

    def full(*a, **k):
        raise OSError(28, "No space left on device")
    monkeypatch.setitem(worker.RUNNERS, "vivify", lambda c: {"keep": np.zeros(3)})
    monkeypatch.setattr(worker.os, "_exit", ended)
    monkeypatch.setattr(worker.np, "savez", full)
    with pytest.raises(Ended) as e:
        worker._one(case, "vivify", tmp_path)
    assert e.value.args == (6,)


@pytest.mark.core
@pytest.mark.parametrize("backend, said, noted", [
    ("opencl", "the opencl backend has no queued WAVE kernel for this formula; pin the scalar "
               "kernel (GPAP_KERNEL=scalar)", True),
    ("opencl", "kernel 'fixpoint' needs work groups of 32 items and x allows 1. Use the scalar "
               "kernel (GPAP_KERNEL=scalar) on this device", True),
    ("opencl", "kernel 'vivify' is not part of the opencl backend", None),
    ("cuda", "the cuda backend has no queued WAVE kernel for this formula; pin the scalar "
             "kernel (GPAP_KERNEL=scalar)", None),
])
def test_a_device_without_the_parallel_kernel_is_told_apart(case, tmp_path, monkeypatch, backend,
                                                            said, noted):
    """docs/OPENCL.md: some devices have the scalar kernel alone. That refusal is the device's and
    no fault of the version; on CUDA, or for any other kernel, a missing one is."""
    from gpap.engine import _core
    monkeypatch.setattr(_core, "backend", lambda: backend)

    def refuse(c):
        raise _core.GpapError(5, "gpap_vivify", said)
    monkeypatch.setitem(worker.RUNNERS, "vivify", refuse)
    (tmp_path / "answers").mkdir()
    line = worker._one(case, "vivify", tmp_path)
    assert line["status"] == "refused" and line["notes"].get("scalar_only") is noted
