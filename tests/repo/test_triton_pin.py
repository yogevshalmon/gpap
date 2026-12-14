"""One triton compiles the kernels everywhere: the one `pip install -e ".[build]"` installs
(pyproject.toml), the Docker image's and the artifact lock's. A newer one, imported into a process
where PoCL already runs, crashes it (docs/OPENCL.md), and is where a silent miscompile would come
from, so the build extra pins the lock's version."""
import re
from pathlib import Path

from tests.conftest import REPO_ROOT

REPO = Path(REPO_ROOT)


def test_the_build_extra_pins_the_triton_the_image_and_the_lock_build_with():
    """`.[build]` installs exactly the triton the artifact lock names, which the Docker image's
    `TRITON` argument also installs."""
    extra = re.search(r'^build = \["triton==([^"]+)"\]$', (REPO / "pyproject.toml").read_text(), re.M)
    lock = re.search(r"^triton==([^\s;]+)",
                     (REPO / "eval" / "artifact" / "requirements-artifact.txt").read_text(), re.M)
    image = re.search(r"^ARG TRITON=(\S+)$", (REPO / "Dockerfile").read_text(), re.M)
    assert extra, "pyproject.toml's build extra does not pin one triton"
    assert lock and image, "the lock or the Dockerfile no longer pins triton; point this test at them"
    assert extra.group(1) == lock.group(1) == image.group(1)
