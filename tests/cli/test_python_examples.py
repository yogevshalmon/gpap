"""The Python examples run: each script under examples/ exits 0, with no traceback, on its default
input. They are the first code a user copies, and no other test imports them, so an API change
that misses one (as torch's removal nearly did, issue 107) shows here."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import REPO_ROOT

EXAMPLES = sorted((Path(REPO_ROOT) / "examples").glob("*.py"))


def test_there_are_examples_to_run():
    """The glob finds the examples, so the test below cannot pass by running none."""
    assert len(EXAMPLES) >= 3, EXAMPLES


@pytest.mark.gpu
@pytest.mark.cuda_only       # sample_solutions samples, which only the cuda backend does
@pytest.mark.parametrize("script", EXAMPLES, ids=lambda p: p.name)
def test_the_python_example_runs(script):
    """The script exits 0 with no traceback on its default input, against this checkout."""
    env = {**os.environ,
           "PYTHONPATH": os.pathsep.join(p for p in (REPO_ROOT, os.environ.get("PYTHONPATH"))
                                         if p)}
    r = subprocess.run([sys.executable, str(script)], cwd=REPO_ROOT, env=env,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "Traceback" not in r.stderr, r.stdout[-2000:] + r.stderr[-2000:]
