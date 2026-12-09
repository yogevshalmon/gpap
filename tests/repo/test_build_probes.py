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
    """With triton installed, a trivial kernel compiles ahead of time, with no GPU and no torch,
    as cpp/tools/build_kernels.py compiles the real ones."""
    pytest.importorskip("triton")
    from gpap.engine._triton import kernel_available
    assert kernel_available()


def test_kernel_available_compiles_for_the_architecture_the_build_targets(monkeypatch):
    """The trivial kernel is compiled for the architecture scripts/build_core.sh would target, so
    `gpap info` cannot say the kernels rebuild on a GPU whose architecture this Triton cannot
    target."""
    triton = pytest.importorskip("triton")
    from gpap.engine import _triton
    real, targets = triton.compile, []

    def spy(src, target=None, options=None):
        targets.append(target.arch)
        return real(src, target=target, options=options)
    monkeypatch.setattr(triton, "compile", spy)
    monkeypatch.setattr(_triton, "_avail_cache", None)
    monkeypatch.setattr(_triton, "_target_arch", lambda: 86)
    assert _triton.kernel_available() and targets == [86]


def test_the_build_target_is_sm_80_without_a_driver(tmp_path, monkeypatch):
    """Where the driver names no device the build compiles for sm_80, and so does the probe."""
    from gpap.engine._triton import _target_arch
    monkeypatch.setenv("GPAP_CUDA_LIB", str(tmp_path / "no-libcuda.so.1"))
    assert _target_arch() == 80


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
    from gpap.engine._triton import _target_arch
    assert _target_arch() == i.cc_major * 10 + i.cc_minor, "Triton's check targets another GPU"
    assert _probe("--name").stdout.strip() == i.name
    total, free = map(int, _probe("--memory").stdout.split())
    assert total == i.total_bytes and 0 < free <= total


def test_the_build_falls_back_to_sm_80_when_the_probe_fails():
    """A probe that crashes (a GPAP_CUDA_LIB that loads but is not the driver) leaves the build on
    sm_80, as a machine with no GPU does, instead of stopping it. Runs build_core.sh's own lines."""
    import re
    text = (Path(REPO_ROOT) / "scripts" / "build_core.sh").read_text()
    block = re.search(r'^if \[\[ -z "\$ARCH" \]\]; then\n.*?^fi$', text, re.M | re.S)
    assert block and "cuda_device.py" in block.group(0), "the arch lines moved; point this test at them"
    r = subprocess.run(["bash", "-c", "set -euo pipefail\nARCH=''\n" + block.group(0)
                        + '\necho "ARCH=$ARCH"'],
                       env={**os.environ, "PYTHON": "false", "REPO": REPO_ROOT},
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.strip().endswith("ARCH=80"), r
