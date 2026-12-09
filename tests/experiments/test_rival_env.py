"""What the compared samplers run under, and what their rows record, now that gpap installs no
torch (GitHub issue 107): the allocator setting the published rows ran with, and the torch build
each row names."""
import os
import subprocess
import sys

from tests.conftest import REPO_ROOT


def _allocator_after_import(env):
    code = "import os, eval.rivals.rival_common; print(os.environ['PYTORCH_CUDA_ALLOC_CONF'])"
    r = subprocess.run([sys.executable, "-c", code], env=env, cwd=REPO_ROOT,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_the_rivals_run_with_the_allocator_setting_they_were_measured_with():
    """Every published rival row ran with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, which
    `import gpap` set and the harnesses passed to the rival's process. Importing the harnesses'
    common module sets it now, and a caller's own value still wins."""
    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_CUDA_ALLOC_CONF"}
    env["PYTHONPATH"] = REPO_ROOT
    assert _allocator_after_import(env) == "expandable_segments:True"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "backend:cudaMallocAsync"
    assert _allocator_after_import(env) == "backend:cudaMallocAsync"


def test_rival_rows_record_the_torch_the_samplers_ran_on(monkeypatch):
    """A rival row names the torch build its sampler ran on (`gpu.torch`), read from the installed
    package without importing it, and None where torch is not installed."""
    import importlib.metadata as md

    from eval.rivals import rival_common
    real = md.version
    monkeypatch.setattr(md, "version", lambda name: "9.9.9+cu999" if name == "torch" else real(name))
    assert rival_common.host_provenance(0)["gpu"]["torch"] == "9.9.9+cu999"

    def missing(name):
        raise md.PackageNotFoundError(name)
    monkeypatch.setattr(md, "version", missing)
    assert rival_common.host_provenance(0)["gpu"]["torch"] is None
