"""The two sides of a gate: a copy of each version's sources, and a library built from that copy.

Neither side ever runs from the working tree or on a library found lying about: a side is copied
out of git (or, with its uncommitted changes, out of the checkout), and its library is kept under a
hash of every file it is built from. A library older than its sources therefore cannot be loaded,
two sides with one cpp/ share one library, and edits made while a gate runs do not reach it. The
exception is a folder named as a side: it is used where it stands, and refused if any of its C++
sources is dated after its library.

What is kept here is cleared by age, never while a gate uses it (`hold`).
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from gpap import paths

#: What a side is made of. The rest of a checkout (docs, tests, formulas) decides no answer.
SOURCES = ("gpap", "cpp", "scripts", "pyproject.toml")
#: What its library is built from.
LIBRARY = ("cpp/", "scripts/build_core.sh")
RUNNER = "gpap/gate/worker.py"
GATE = "gpap/gate/"
#: Copies and libraries kept, newest first.
KEEP = 8


class NothingToCompare(ValueError):
    """There are no two versions here that a gate could compare."""


class BuildFailed(RuntimeError):
    """A side's library did not build; the message ends with the build's last lines."""


@dataclass(frozen=True)
class Side:
    label: str                  # how the report names it: a commit, and `key` where that is not all
    root: Path                  # what goes on PYTHONPATH
    lib: Path                   # what goes in GPAP_LIB
    dirty: bool                 # it holds changes no commit has
    gate: str                   # a hash of its gpap/gate/
    key: str                    # a hash of its sources: two sides with one key are one version
    held: tuple = field(default=(), compare=False, repr=False)      # its `hold`s


def _git(repo: Path, *args, binary=False):
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True)
    if r.returncode != 0:
        raise ValueError(f"git {' '.join(args)}: {r.stderr.decode(errors='replace').strip()}")
    return r.stdout if binary else r.stdout.decode().strip()


def _changed(repo: Path) -> bool:
    return bool(_git(repo, "status", "--porcelain", "--", *SOURCES))


def _own(folder: Path) -> bool:
    """Is this folder a checkout itself, and not a copy that lies inside one?"""
    try:
        return Path(_git(folder, "rev-parse", "--show-toplevel")).resolve() == folder.resolve()
    except ValueError:
        return False


def _commit(repo: Path, name: str) -> str:
    try:
        return _git(repo, "rev-parse", "--verify", "--quiet", f"{name}^{{commit}}")
    except ValueError:
        raise ValueError(f"no version called {name!r} here: name a commit, a branch, a tag or a "
                         f"built checkout") from None


def _is_commit(repo: Path, name: str) -> bool:
    try:
        return bool(_commit(repo, name))
    except ValueError:
        return False


def default_base(repo: Path, head: "str | None" = None) -> str:
    """The commit the new side's work began at: where it left main. On main itself that is HEAD,
    for a change not committed yet. A new side with the same sources is refused, since a change of
    the docs or the tests alone moves no answer."""
    at = repo                                   # the checkout whose files are the new side
    if head is not None and Path(head).is_dir():
        at, head = Path(head).resolve(), None
        if not _own(at):
            raise NothingToCompare(f"{at} is no git checkout, so nothing says where its work left "
                                   "main: name a version with --base")
    tip = "HEAD" if head is None else _commit(at, head)
    mains = [m for m in ("origin/main", "main") if _is_commit(at, m)]
    if not mains:
        raise NothingToCompare("no main branch to compare with: name a version with --base")
    try:
        base = _git(at, "merge-base", tip, mains[0])
    except ValueError:
        raise NothingToCompare(f"no commit in common with {mains[0]} (a shallow clone has only the "
                               "last few): name a version with --base") from None
    if at != repo and not _is_commit(repo, base):
        raise NothingToCompare(f"{at} left main at {base[:10]}, which this checkout does not have: "
                               "name a version with --base")
    moved = _git(at, "diff", "--name-only", base, *([tip] if head is not None else []), "--",
                 *SOURCES)
    if head is None:
        moved = moved or _git(at, "ls-files", "-o", "--exclude-standard", "--", *SOURCES)
    if not moved:
        raise NothingToCompare("nothing that decides an answer has changed since main: name a "
                               "version with --base, or check this one by itself with --no-base")
    return base


def _working_files(repo: Path) -> "dict[str, bytes]":
    """The checkout as it stands: tracked files with their edits, and new ones git does not
    ignore. A tracked file that was deleted is not there."""
    names = _git(repo, "ls-files", "-z", "-co", "--exclude-standard", "--", *SOURCES,
                 binary=True).decode().split("\0")
    return {n: (repo / n).read_bytes() for n in sorted(set(names)) if n and (repo / n).is_file()}


def _revision_files(repo: Path, rev: str) -> "dict[str, bytes]":
    there = _git(repo, "ls-tree", "--name-only", rev).splitlines()
    tar = _git(repo, "archive", rev, "--", *(s for s in SOURCES if s in there), binary=True)
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        return {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}


def _key(files: "dict[str, bytes]", *extra: str) -> str:
    h = hashlib.sha256()
    for part in extra:
        h.update(part.encode() + b"\0")
    for name in sorted(files):
        h.update(name.encode() + b"\0" + hashlib.sha256(files[name]).digest())
    return h.hexdigest()[:20]


def _toolchain() -> str:
    """What else a library's bytes follow from: the kernel compiler and the GPU it compiles for."""
    try:
        from importlib.metadata import version
        triton = version("triton")
    except Exception:                                     # noqa: BLE001 — a build then fails, by name
        triton = "none"
    tool = Path(__file__).resolve().parents[2] / "cpp" / "tools" / "cuda_device.py"
    r = subprocess.run([sys.executable, str(tool)], capture_output=True, text=True)
    return f"triton-{triton} sm_{r.stdout.strip() or '80'}"


def build_library(tree: Path, out: Path) -> Path:
    """Build `tree`'s library into `out` with its own build script."""
    env = dict(os.environ, GPAP_BUILD_DIR=str(out), PYTHON=sys.executable)
    r = subprocess.run(["bash", str(tree / "scripts" / "build_core.sh")], cwd=tree, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lib = out / "libgpap.so"
    if r.returncode != 0 or not lib.exists():
        raise BuildFailed(f"{tree} does not build:\n" + "\n".join(r.stdout.splitlines()[-30:]))
    return lib


def _write_tree(files: "dict[str, bytes]", dest: Path) -> None:
    part = dest.with_name(f"{dest.name}.part{os.getpid()}")
    shutil.rmtree(part, ignore_errors=True)
    for name, data in files.items():
        p = part / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        if name.endswith(".sh"):
            p.chmod(0o755)
    part.rename(dest)


def _intact(root: Path, files: "dict[str, bytes]") -> bool:
    """Does a kept copy still hold what it should?"""
    return all((root / n).is_file() and (root / n).read_bytes() == data
               for n, data in files.items())


@contextlib.contextmanager
def locked(folder: Path):
    """One gate at a time copies, builds and clears here: another waits, and then finds the work
    done. The lock goes with the process that holds it."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def _used_now(folder: Path) -> None:
    """Date a kept folder by the clock: the file system's own stamps can tie."""
    now = time.time_ns()
    os.utime(folder, ns=(now, now))


def _hold_file(folder: Path) -> Path:
    return folder.with_name(folder.name + ".lock")


def hold(folder: Path):
    """Keep `prune` from a folder for as long as the returned object lives; many may hold one. The
    lock goes with the process, however that ends. Taken under the lock `prune` runs under."""
    f = _hold_file(folder).open("a+")           # on NFS a shared lock needs a file open for reading
    fcntl.flock(f, fcntl.LOCK_SH)
    return f


def prune(folder: Path, keep: int, age=lambda p: p.stat().st_mtime_ns) -> None:
    """Remove all but the `keep` newest folders in `folder`, and none that a gate holds."""
    kept = sorted((p for p in folder.iterdir() if p.is_dir()), key=age, reverse=True)
    for p in kept[keep:]:
        with _hold_file(p).open("w") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:                     # held, or a file system that cannot say
                continue
            shutil.rmtree(p, ignore_errors=True)
            _hold_file(p).unlink()


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _gate_key(files: "dict[str, bytes]") -> str:
    return _key({n: d for n, d in files.items() if n.startswith(GATE)})


def _from_files(files, label, dirty, build) -> Side:
    if RUNNER not in files:
        raise NothingToCompare(f"{label} is from before `gpap gate`: it has no {RUNNER}, and each "
                               f"version is run by its own")
    with locked(paths.gate_dir()):
        return _copy_and_build(files, label, dirty, build)


def _copy_and_build(files, label, dirty, build) -> Side:
    trees, libs = paths.gate_dir() / "trees", paths.gate_dir() / "libs"
    trees.mkdir(parents=True, exist_ok=True)
    libs.mkdir(parents=True, exist_ok=True)
    key = _key(files)
    root = trees / key
    if not _intact(root, files):
        shutil.rmtree(root, ignore_errors=True)
        _write_tree(files, root)
    _used_now(root)
    lib_dir = libs / _key({n: d for n, d in files.items() if n.startswith(LIBRARY)}, _toolchain())
    lib, done = lib_dir / "libgpap.so", lib_dir / "done"
    if not (done.is_file() and lib.is_file() and done.read_text() == _digest(lib)):
        # Built under its final name (a build directory does not survive a move) and marked at the
        # end with the library's hash: without the mark, or with another file under it, what is
        # there is thrown away.
        shutil.rmtree(lib_dir, ignore_errors=True)
        build(root, lib_dir)
        done.write_text(_digest(lib))
    _used_now(lib_dir)
    held = hold(root), hold(lib_dir)
    prune(trees, KEEP)
    prune(libs, KEEP)
    return Side(f"{label}+{key[:6]}" if dirty else label, root, lib, dirty, _gate_key(files), key,
                held)


def _built_folder(root: Path) -> Side:
    lib = root / "build" / "libgpap.so"
    if not lib.is_file():
        raise ValueError(f"{root} holds no build/libgpap.so: build it first (scripts/build_core.sh)")
    runner = root / RUNNER
    if not runner.is_file():
        raise NothingToCompare(f"{root} is from before `gpap gate`: it has no {RUNNER}")
    built = lib.stat().st_mtime_ns
    for p in (root / "cpp").rglob("*"):
        if (p.is_file() and "generated" not in p.parts and "__pycache__" not in p.parts
                and p.stat().st_mtime_ns > built):
            raise ValueError(f"{lib} is older than {p}: build it again (scripts/build_core.sh)")
    if _own(root):
        files, dirty = _working_files(root), _changed(root)
        name = _git(root, "rev-parse", "--short", "HEAD")
    else:                                       # a copy: no commit says what it holds
        found = (p for top in SOURCES for p in (root / top, *(root / top).rglob("*")))
        files = {str(p.relative_to(root)): p.read_bytes() for p in found
                 if p.is_file() and not {"generated", "__pycache__"} & set(p.parts)}
        name, dirty = root.name, False
    key = _key(files)
    label = f"{name}+{key[:6]}" if dirty or not _own(root) else name
    return Side(label, root, lib, dirty, _gate_key(files), key)


def prepare(spec: "str | None", repo: Path, *, build=build_library) -> Side:
    """The side `spec` names: None is the checkout as it stands, an existing folder is a checkout
    built already and used as it is, anything else is a revision."""
    if spec is None:
        dirty = _changed(repo)
        return _from_files(_working_files(repo), _git(repo, "rev-parse", "--short", "HEAD"), dirty,
                           build)
    if not spec.strip():                        # as a path it would be the current folder
        raise ValueError("--base or --head is empty: name a version, or leave it out")
    if Path(spec).is_dir():
        return _built_folder(Path(spec).resolve())
    rev = _commit(repo, spec)
    return _from_files(_revision_files(repo, rev), _git(repo, "rev-parse", "--short", rev), False,
                       build)
