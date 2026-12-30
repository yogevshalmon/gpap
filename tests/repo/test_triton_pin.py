"""One triton compiles the kernels everywhere: the `build` extra's pin (pyproject.toml), which CI
installs, is the Docker image's too. A newer one, imported into a process where PoCL already runs,
crashes it (docs/OPENCL.md), and is where a silent miscompile would come from."""
import re
from pathlib import Path

from tests.conftest import REPO_ROOT

REPO = Path(REPO_ROOT)


def test_the_docker_image_installs_the_triton_the_build_extra_pins():
    """The image installs exactly the triton `.[build]` names, and no torch, which gpap does not
    use (GitHub issue 107)."""
    extra = re.search(r'^build = \["triton==([^"]+)"\]$', (REPO / "pyproject.toml").read_text(), re.M)
    assert extra, "pyproject.toml's build extra does not pin one triton"
    docker = (REPO / "Dockerfile").read_text()
    image = re.search(r"^ARG TRITON=(\S+)$", docker, re.M)
    assert image, "the Dockerfile declares no ARG TRITON"
    assert image.group(1) == extra.group(1)
    assert not re.search(r"pip install[^\n]*torch", docker)


def test_ci_builds_with_the_build_extra():
    """CI installs triton through the extra, so it has no second pin that could drift."""
    ci = (REPO / ".github" / "workflows" / "ci.yml").read_text()
    installs = [line for line in ci.splitlines() if re.search(r"pip install.*(triton|\[build\])", line)]
    assert installs and all("[build]" in line for line in installs), installs
