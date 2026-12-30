"""How the gate gets its two sides (gpap/gate/trees.py): what is copied, what a library is keyed
on, and when it is built again. A stale library is the failure this exists to rule out, so these
run on a small git repository with a build that only records what it was given."""
import os
import shutil
import subprocess

import pytest

from gpap.gate import trees
from gpap.gate.trees import BuildFailed, NothingToCompare, default_base, prepare


def git(repo, *args):
    r = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A checkout with the files the gate copies and two that it leaves, committed on `main`, with
    `origin/main` where the tests branch from."""
    monkeypatch.setenv("GPAP_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(trees, "_toolchain", lambda: "triton-x sm_00")
    r = tmp_path / "repo"
    for p, text in {r / "gpap/gate/worker.py": "PROTOCOL = 1\n", r / "gpap/engine.py": "x = 1\n",
                    r / "cpp/src/engine.cpp": "int a;\n", r / "scripts/build_core.sh": "true\n",
                    r / "pyproject.toml": "[project]\n", r / "docs" / "guide.md": "words\n",
                    r / ".gitignore": "generated/\n", r / "cpp/generated/old.c": "stale\n"}.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    git(r, "init", "-q", "-b", "main")
    git(r, "add", "-A")
    git(r, "commit", "-qm", "one")
    git(r, "update-ref", "refs/remotes/origin/main", "HEAD")
    return r


class Build:
    """Stands in for scripts/build_core.sh: the library it `builds` holds the C++ it was given."""

    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def __call__(self, tree, out):
        self.calls.append(tree)
        out.mkdir(parents=True, exist_ok=True)
        lib = out / "libgpap.so"
        lib.write_text("".join(p.read_text() for p in sorted((tree / "cpp").rglob("*.cpp"))))
        if self.fail:
            raise BuildFailed("no compiler")
        return lib


def test_an_untracked_source_file_is_part_of_the_side(repo):
    """A kernel file not yet added to git is what is being tested: it is copied, and the library is
    built again for it. A file git ignores, and one outside the sources, are not."""
    b = Build()
    first = prepare(None, repo, build=b)
    (repo / "cpp/src/new.cpp").write_text("int b;\n")
    side = prepare(None, repo, build=b)
    assert (side.root / "cpp/src/new.cpp").read_text() == "int b;\n"
    assert side.lib != first.lib and side.lib.read_text() == "int a;\nint b;\n"
    assert side.dirty and not first.dirty
    assert not (side.root / "cpp/generated").exists() and not (side.root / "docs").exists()


def test_an_edit_is_never_run_on_yesterdays_library(repo):
    """The key is the content: a file edited and then given its old time back is still an edit."""
    b, f = Build(), repo / "cpp/src/engine.cpp"
    prepare(None, repo, build=b)
    when = f.stat()
    f.write_text("int c;\n")
    os.utime(f, ns=(when.st_atime_ns, when.st_mtime_ns))
    assert prepare(None, repo, build=b).lib.read_text() == "int c;\n"
    f.write_text("int a;\n")
    prepare(None, repo, build=b)
    assert len(b.calls) == 2, "the first library is still there and still right"


def test_a_python_change_shares_the_library(repo):
    """Two sides with one cpp/ load one file, so the comparison is of the Python alone."""
    b = Build()
    git(repo, "checkout", "-qb", "work")
    (repo / "gpap/engine.py").write_text("x = 2\n")
    old, new = prepare("origin/main", repo, build=b), prepare(None, repo, build=b)
    assert old.lib == new.lib and len(b.calls) == 1
    assert old.root != new.root
    assert (old.root / "gpap/engine.py").read_text() == "x = 1\n"
    assert (new.root / "gpap/engine.py").read_text() == "x = 2\n"


def test_a_change_of_the_gate_itself_shows(repo):
    """The gate that judges is the new side's own. Any file of it can lose a call or loosen a rule,
    so a change to any of them is told apart, not one to its runner alone."""
    old = prepare("HEAD", repo, build=Build())
    for name in ("worker.py", "compare.py", "cases.py"):
        (repo / "gpap/gate" / name).write_text(f"PROTOCOL = 1  # {name}\n")
        assert prepare(None, repo, build=Build()).gate != old.gate
        git(repo, "reset", "-q", "--hard")
        git(repo, "clean", "-qfd")
    (repo / "gpap/engine.py").write_text("x = 2\n")
    assert prepare(None, repo, build=Build()).gate == old.gate


def test_a_side_is_named_by_what_it_holds(repo, tmp_path):
    """Two uncommitted trees on one commit are two versions, and their names say so. One set of
    sources is one version however it is named: a revision, the checkout, a folder, a copy."""
    clean = prepare("HEAD", repo, build=Build())
    assert clean.label == git(repo, "rev-parse", "--short", "HEAD")
    assert prepare(None, repo, build=Build()).key == clean.key
    (repo / "build").mkdir()
    (repo / "build/libgpap.so").write_text("built")
    here = prepare(str(repo), repo, build=Build())
    assert (here.label, here.key) == (clean.label, clean.key)
    shutil.copytree(repo, tmp_path / "copy", ignore=shutil.ignore_patterns(".git"))
    copy = prepare(str(tmp_path / "copy"), repo, build=Build())
    assert copy.key == clean.key and copy.label == f"copy+{clean.key[:6]}"
    labels = {clean.label}
    for i in range(2):
        (repo / "gpap/engine.py").write_text(f"x = {i + 7}\n")
        one, two = (prepare(at, repo, build=Build()) for at in (None, str(repo)))
        assert (one.label, one.key) == (two.label, two.key) and one.dirty and two.dirty
        labels.add(one.label)
    assert len(labels) == 3


def test_a_build_that_failed_is_not_used_next_time(repo):
    """What a failed build left behind is never taken for a library."""
    with pytest.raises(BuildFailed):
        prepare(None, repo, build=Build(fail=True))
    b = Build()
    assert prepare(None, repo, build=b).lib.is_file() and len(b.calls) == 1


def test_a_version_from_before_the_gate_is_refused(repo):
    """Each side runs its own runner, so a revision without one cannot be a side, and says so."""
    (repo / "gpap/gate/worker.py").unlink()
    git(repo, "commit", "-qam", "no gate here")
    with pytest.raises(NothingToCompare, match="gpap gate"):
        prepare("HEAD", repo, build=Build())


def test_an_unknown_revision_is_an_error_that_names_it(repo):
    """A typo is not compared with something else."""
    with pytest.raises(ValueError, match="no-such-branch"):
        prepare("no-such-branch", repo, build=Build())


@pytest.mark.parametrize("spec", ["", " "])
def test_a_side_without_a_name_is_refused(repo, monkeypatch, spec):
    """`--base "$BASE"` with the variable empty is a slip. Read as a path it is the current folder:
    a built checkout would be compared with itself, and pass."""
    (repo / "build").mkdir()
    (repo / "build/libgpap.so").write_text("built")
    monkeypatch.chdir(repo)
    with pytest.raises(ValueError, match="empty"):
        prepare(spec, repo, build=Build())


def test_a_built_folder_older_than_its_sources_is_refused(repo):
    """A folder is not copied or built, so its library's date is all there is to go by: sources
    edited after the build are not what the library holds."""
    lib = repo / "build/libgpap.so"
    lib.parent.mkdir()
    lib.write_text("built")
    os.utime(lib, (1, 1))
    with pytest.raises(ValueError, match="older than"):
        prepare(str(repo), repo, build=Build())


def test_a_copy_that_lost_a_file_is_written_again(repo):
    """A kept copy is compared with what it should hold before it is used."""
    b = Build()
    side = prepare(None, repo, build=b)
    (side.root / "gpap/engine.py").unlink()
    (side.root / "cpp/src/engine.cpp").write_text("int z;\n")
    again = prepare(None, repo, build=b)
    assert again.root == side.root
    assert (side.root / "gpap/engine.py").is_file()
    assert (side.root / "cpp/src/engine.cpp").read_text() == "int a;\n"


def test_two_gates_at_once_build_a_library_once(repo):
    """The second waits for the first, and does not clear away what it is building."""
    from concurrent.futures import ThreadPoolExecutor
    import time

    class Slow(Build):
        def __call__(self, tree, out):
            time.sleep(0.3)
            assert not (out / "libgpap.so").exists()
            return super().__call__(tree, out)
    b = Slow()
    with ThreadPoolExecutor(2) as pool:
        one, two = pool.map(lambda _: prepare(None, repo, build=b), range(2))
    assert one.lib == two.lib and one.lib.is_file() and len(b.calls) == 1


def test_a_built_folder_is_taken_as_it_is(repo):
    """A checkout that is already built is a side without a copy or a build."""
    with pytest.raises(ValueError, match="libgpap"):
        prepare(str(repo), repo, build=Build())
    (repo / "build").mkdir()
    (repo / "build/libgpap.so").write_text("built")
    b = Build()
    side = prepare(str(repo), repo, build=b)
    assert (side.root, side.lib) == (repo, repo / "build/libgpap.so") and not b.calls


def test_the_old_side_is_where_the_branch_began(repo):
    """By default the change is measured against its own starting point, not against what main has
    become since; on main itself against the last commit, and with nothing changed there is nothing
    to compare."""
    start = git(repo, "rev-parse", "HEAD")
    with pytest.raises(NothingToCompare, match="nothing"):
        default_base(repo)
    (repo / "gpap/engine.py").write_text("x = 3\n")
    assert default_base(repo) == start
    git(repo, "checkout", "-qb", "work")
    git(repo, "commit", "-qam", "two")
    git(repo, "update-ref", "refs/remotes/origin/main",
        git(repo, "commit-tree", f"{start}^{{tree}}", "-p", start, "-m", "elsewhere"))
    assert default_base(repo) == start
    git(repo, "checkout", "-q", "main")
    assert default_base(repo, "work") == start, "the branch that is named, not the one we stand on"


def test_a_folder_as_the_new_side_began_where_it_left_main(repo, tmp_path):
    """Another worktree as the new side: the old one is where that one left main, not where the
    checkout we stand in did. A copy has no history to ask."""
    start = git(repo, "rev-parse", "HEAD")
    git(repo, "worktree", "add", "-q", "-b", "work", str(tmp_path / "B"))
    (tmp_path / "B" / "gpap/engine.py").write_text("x = 4\n")
    (repo / "gpap/engine.py").write_text("x = 5\n")
    git(repo, "commit", "-qam", "main moves on")
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    assert default_base(repo, str(tmp_path / "B")) == start
    shutil.copytree(repo, tmp_path / "copy", ignore=shutil.ignore_patterns(".git"))
    with pytest.raises(NothingToCompare, match="--base"):
        default_base(repo, str(tmp_path / "copy"))


def test_what_is_missing_is_named(repo):
    """A mistyped new side is not a missing main branch, nor is a main without a common commit."""
    with pytest.raises(ValueError, match="no version called 'wrok'"):
        default_base(repo, "wrok")
    git(repo, "checkout", "-q", "--orphan", "other")
    git(repo, "commit", "-qm", "elsewhere")
    with pytest.raises(NothingToCompare, match="no commit in common with origin/main"):
        default_base(repo)


def test_a_change_that_moves_no_answer_is_told_at_once(repo):
    """A commit to the docs, or to the tests, leaves both sides the same sources: a quarter of an
    hour would then say "same answers" about nothing. An added source file is a change."""
    git(repo, "checkout", "-qb", "work")
    (repo / "docs" / "guide.md").write_text("other words\n")
    git(repo, "commit", "-qam", "docs")
    for head in (None, "work"):
        with pytest.raises(NothingToCompare, match="nothing that decides an answer"):
            default_base(repo, head)
    (repo / "gpap/new.py").write_text("y = 1\n")
    assert default_base(repo)


def test_old_copies_go(repo, monkeypatch):
    """The cache keeps the newest few."""
    monkeypatch.setattr(trees, "KEEP", 3)
    kept = []
    for i in range(6):
        (repo / "cpp/src/engine.cpp").write_text(f"int a{i};\n")
        side = prepare(None, repo, build=Build())
        kept.append((side.root, side.lib))
    del side
    (root, lib), (_, newest), (before, _) = kept[0], kept[-1], kept[-2]
    assert not root.exists() and not lib.exists()
    assert newest.is_file() and before.is_dir()


def test_a_side_in_use_is_not_cleared(repo, monkeypatch):
    """A long gate runs on its copy while others come and go. The copy and its library stay as long
    as the side they belong to, and go with the rest after that."""
    monkeypatch.setattr(trees, "KEEP", 2)

    def edits(n):
        for i in range(4):
            (repo / "cpp/src/engine.cpp").write_text(f"int {n}{i};\n")
            prepare(None, repo, build=Build())
    running = prepare(None, repo, build=Build())
    root, lib = running.root, running.lib
    edits("a")
    assert root.is_dir() and lib.is_file()
    del running
    edits("b")
    assert not root.exists() and not lib.exists()


def test_a_shared_folder_can_be_held(repo, monkeypatch):
    """Home folders of a cluster are often on NFS, where the system takes `flock` as `lockf`: a
    shared lock then needs a file open for reading, an exclusive one a file open for writing."""
    monkeypatch.setattr(trees.fcntl, "flock", trees.fcntl.lockf)
    side = prepare(None, repo, build=Build())
    assert side.lib.is_file() and side.held


def test_a_damaged_library_is_built_again(repo):
    """A kept library is used only while its bytes are the ones the build left."""
    b = Build()
    lib = prepare(None, repo, build=b).lib
    lib.write_text("int")
    assert prepare(None, repo, build=b).lib.read_text() == "int a;\n" and len(b.calls) == 2
