"""The tool's Docker image: what goes into it and how it starts, checked without Docker.

  * the build context leaves out local state, and no tracked file;
  * the entry point compiles libgpap for the visible GPU alone, and hands it to the loader;
  * the paths the Dockerfile runs exist;
  * the entry point parses.

Building and running the image needs Docker and a GPU, and no test does it.
Host-only: these read files and run `bash -n`.
"""
import fnmatch
import pathlib
import re
import subprocess

import pytest

from gpap import paths
from tests.conftest import REPO_ROOT

REPO = pathlib.Path(REPO_ROOT)
ENTRYPOINT = REPO / "scripts" / "docker_entrypoint.sh"


def _code(path):
    """A shell file's lines with its comments dropped: a comment may name anything."""
    return "\n".join(line for line in path.read_text().splitlines()
                     if not line.lstrip().startswith("#"))


def _dockerignore():
    """The patterns of the root .dockerignore."""
    return {line.strip().rstrip("/") for line in (REPO / ".dockerignore").read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")}


def _ignored(path, patterns):
    """Whether Docker's context filter drops this relative path: a pattern matching the path or
    any directory above it, with `**/` matching at any depth."""
    parts = path.split("/")
    for i in range(1, len(parts) + 1):
        for pat in patterns:
            if fnmatch.fnmatchcase("/".join(parts[:i]), pat) or (
                    pat.startswith("**/") and fnmatch.fnmatchcase(parts[i - 1], pat[3:])):
                return True
    return False


def test_the_dockerignore_keeps_local_state_out():
    """An image built from a clone must not carry the developer's virtualenv, built tools or git
    history. The managed name comes from its owner."""
    required = {".git", ".venv", paths.DIRNAME, "build"}
    assert not required - _dockerignore(), \
        f".dockerignore lets these into the image: {sorted(required - _dockerignore())}"


def test_the_dockerignore_drops_no_tracked_file():
    """/opt/gpap in the image is the checkout: a pattern that also matches a tracked file would
    leave a hole only a user of the image finds."""
    assert _ignored("a/__pycache__/x.pyc", _dockerignore()), "the matcher finds nothing"
    try:
        tracked = subprocess.run(["git", "-C", str(REPO), "ls-files"], capture_output=True,
                                 text=True, check=True).stdout.split()
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("no git here: the tracked files are unknown")
    dropped = [p for p in tracked if _ignored(p, _dockerignore())]
    assert not dropped, f".dockerignore drops tracked files from the image: {dropped[:10]}"


def test_the_entrypoint_compiles_for_the_visible_gpu_and_hands_it_to_the_loader():
    """The kernels are compiled for one architecture and the engine refuses another
    (cpp/src/gpu_cuda.cpp), so the image ships no library. The entry point cross-compiles for the
    device it sees (`--arch`, which needs no driver to compile) and exports `GPAP_BUILD_DIR`,
    the variable the build script writes to and the loader reads."""
    code = _code(ENTRYPOINT)
    assert re.search(r"/build_core\.sh\"? --arch", code), "no --arch build"
    assert "export GPAP_BUILD_DIR" in code
    assert "GPAP_BUILD_DIR" in (REPO / "scripts" / "build_core.sh").read_text()
    assert "GPAP_BUILD_DIR" in (REPO / "gpap" / "engine" / "_core.py").read_text()


def test_the_paths_the_dockerfile_runs_exist():
    """The Dockerfile copies the context to /opt/gpap and runs scripts from there; a renamed
    script breaks only the image, which no test without Docker would notice."""
    text = (REPO / "Dockerfile").read_text()
    named = set(re.findall(r"/opt/gpap/([\w./-]+\.sh)", text))
    assert ENTRYPOINT.relative_to(REPO).as_posix() in named
    missing = sorted(p for p in named if not (REPO / p).is_file())
    assert not missing, f"the Dockerfile runs files the repository does not have: {missing}"


def test_the_entrypoint_parses():
    """`bash -n`: a syntax error in an entry point shows only when someone starts the image."""
    r = subprocess.run(["bash", "-n", str(ENTRYPOINT)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_the_abc_layer_copies_what_gpap_paths_imports(tmp_path):
    """The ABC layer builds from a few copied files, so an edit elsewhere does not rebuild it, and
    build_abc.sh asks `python3 -m gpap.paths` for the root. The files that layer copies must import
    on their own: when `gpap/__init__.py` began importing `gpap.memory`, the layer failed, and the
    image with it, while every test passed."""
    m = re.search(r"^COPY ((?:gpap/\S+\.py\s+)+)/opt/gpap/gpap/\s*$",
                  (REPO / "Dockerfile").read_text(), re.M)
    assert m, "the Dockerfile no longer copies gpap's files for the ABC layer"
    (tmp_path / "gpap").mkdir()
    for rel in m.group(1).split():
        (tmp_path / rel).write_text((REPO / rel).read_text())
    r = subprocess.run(["python3", "-m", "gpap.paths", "home"], cwd=tmp_path,
                       env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(tmp_path)},
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
