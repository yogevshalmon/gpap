"""One triton compiles the kernels everywhere: the one `pip install -e ".[build]"` installs
(pyproject.toml) is the artifact lock's, which the Docker image installs too
(tests/experiments/test_artifact_image.py). A newer one, imported into a process where PoCL already
runs, crashes it (docs/OPENCL.md), and is where a silent miscompile would come from."""
import re
from pathlib import Path

from tests.conftest import REPO_ROOT

REPO = Path(REPO_ROOT)


def test_the_build_extra_pins_the_triton_the_artifact_locks():
    """`.[build]` installs exactly the triton the artifact lock names."""
    pyproject = (REPO / "pyproject.toml").read_text()
    lock = (REPO / "eval" / "artifact" / "requirements-artifact.txt").read_text()
    extra = re.search(r'^build = \["triton==([^"]+)"\]$', pyproject, re.M)
    locked = re.search(r"^triton==([^\s;]+)", lock, re.M)
    assert extra, "pyproject.toml's build extra does not pin one triton"
    assert locked, "the artifact lock no longer pins triton; point this test at it"
    assert extra.group(1) == locked.group(1)
