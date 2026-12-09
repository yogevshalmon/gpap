"""`scripts/build_core.sh --install` puts the library into the package's lib directory, which
pyproject.toml packages whole (`lib/libgpap.so*`): a file left there from an older library ships in
a wheel beside the new one. Runs the script's own install lines on stand-in files."""
import os
import re
import subprocess
from pathlib import Path

from tests.conftest import REPO_ROOT


def _install(repo, build):
    text = (Path(REPO_ROOT) / "scripts" / "build_core.sh").read_text()
    block = re.search(r'^if \[\[ "\$INSTALL" == "1" \]\]; then\n.*?^fi$', text, re.M | re.S)
    assert block, "the install lines moved; point this test at them"
    return subprocess.run(["bash", "-c", "set -euo pipefail\nINSTALL=1\n" + block.group(0)],
                          env={**os.environ, "REPO": str(repo), "BUILD": str(build)},
                          capture_output=True, text=True, timeout=60)


def _library(where, version, soname, text):
    where.mkdir(parents=True, exist_ok=True)
    (where / f"libgpap.so.{version}").write_text(text)
    os.symlink(f"libgpap.so.{version}", where / f"libgpap.so.{soname}")
    os.symlink(f"libgpap.so.{soname}", where / "libgpap.so")


def test_an_install_over_an_older_library_leaves_only_the_new_one(tmp_path):
    """After a soname move (1 to 2, issue 111), an install over the old library leaves only the new
    library's files, and a file that is not the library stays."""
    build, lib = tmp_path / "build", tmp_path / "gpap" / "lib"
    _library(build, "0.5.0", 2, "new")
    _library(lib, "0.4.0", 1, "old")
    (lib / "libgpap.so.0").symlink_to("libgpap.so.0.1.0")      # dangling, as an older install left
    (lib / "notes.txt").write_text("not the library")
    r = _install(tmp_path, build)
    assert r.returncode == 0, r
    assert sorted(p.name for p in lib.iterdir()) == [
        "libgpap.so", "libgpap.so.0.5.0", "libgpap.so.2", "notes.txt"]
    assert (lib / "libgpap.so").read_text() == "new"
