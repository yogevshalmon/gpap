"""The build's two probes, which run before libgpap exists: `kernel_available()` (could Triton
compile the kernels here?) and cpp/tools/cuda_device.py (which CUDA device is visible?). The build,
the Docker entry point and the artifact scripts read the second; a probe that broke would only
make them report "no GPU", so each answer is checked here."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import REPO_ROOT
from tests.support import use_backend

TOOL = Path(REPO_ROOT) / "cpp" / "tools" / "cuda_device.py"


def _probe(*args, env=None):
    return subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True,
                          env=env, timeout=120)


def test_kernel_available_compiles_where_triton_is_installed():
    """With triton installed, a trivial kernel compiles ahead of time for a fixed target, with no
    GPU and no torch, as cpp/tools/build_kernels.py compiles the real ones."""
    pytest.importorskip("triton")
    from gpap.engine._triton import kernel_available
    assert kernel_available()


@pytest.mark.parametrize("option", ["--arch", "--name", "--memory"])
def test_cuda_device_says_nothing_without_a_driver(option, tmp_path):
    """Without the driver library each option prints nothing and exits 0, which the build reads
    as "no GPU visible" and answers by compiling for sm_80."""
    env = {**os.environ, "GPAP_CUDA_LIB": str(tmp_path / "no-libcuda.so.1")}
    r = _probe(option, env=env)
    assert r.returncode == 0 and r.stdout == "", r


def test_cuda_device_refuses_an_unknown_option():
    """A typo is a usage error, never an empty answer the build would read as "no GPU"."""
    r = _probe("--bogus")
    assert r.returncode != 0 and "usage" in r.stderr, r


@pytest.mark.gpu
def test_cuda_device_answers_as_libgpap_does():
    """On a CUDA machine the probe names the device libgpap's device query names: the same
    architecture, name and total memory, and a free reading within it."""
    from gpap.engine import _core
    with use_backend("cuda"):
        i = _core.device_info(0)
    assert _probe().stdout.strip() == f"{i.cc_major}{i.cc_minor}"
    assert _probe("--name").stdout.strip() == i.name
    total, free = map(int, _probe("--memory").stdout.split())
    assert total == i.total_bytes and 0 < free <= total
