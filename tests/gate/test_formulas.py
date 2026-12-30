"""The gate's formula list: which formulas a set holds, where their files are looked for, and that
a download is kept only when its bytes are the listed ones."""
import hashlib
import io
import lzma
import re

import pytest

from gpap import paths
from gpap.gate import formulas
from gpap.gate.formulas import Entry, entries, fetch, locate

CNF = b"c a comment\np cnf 2 2\n1 2 0\n-1 0\n"
HASH = "0123456789abcdef0123456789abcdef"


def entry(sha256):
    return Entry(set="quick", name=HASH, family="test", clauses=2, variables=2, longest_clause=2,
                 answer="sat", sha256=sha256, why="a test", cycles=0)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("GPAP_HOME", str(tmp_path))
    return tmp_path


def test_the_wide_set_holds_the_quick_one():
    """`wide` is run in place of `quick`, so whatever quick covers it must cover too."""
    quick, wide = entries("quick"), entries("wide")
    assert set(quick) < set(wide)
    assert {e.set for e in quick} == {"quick", "sampler"}
    assert entries("none") == []
    with pytest.raises(ValueError, match="quick"):
        entries("everything")


def test_no_formula_is_listed_twice():
    """A duplicate would run twice and count twice in the verdict."""
    names = [e.name for e in entries("wide")]
    assert len(set(names)) == len(names)


def test_every_family_of_the_list_is_in_the_wide_set_once_at_least():
    """The set is chosen by family: a list that shrank to a few of them would still pass every
    other test here."""
    wide = [e for e in entries("wide") if e.set != "sampler"]
    assert len({e.family for e in wide}) >= 150
    quick = [e for e in wide if e.set == "quick"]
    assert len({e.family for e in quick}) >= 25


def test_every_listed_file_can_be_checked():
    """A fetched formula has a checksum, and a formula of the repository a file that is there."""
    for e in entries("wide"):
        if re.fullmatch(r"[0-9a-f]{32}", e.name):
            assert re.fullmatch(r"[0-9a-f]{64}", e.sha256), e.name
        else:
            assert locate(e) is not None and locate(e).is_file(), e.name


def test_a_good_download_is_kept_unpacked_and_found(home):
    """The file lands where `locate` looks, unpacked, byte for byte."""
    e = entry(hashlib.sha256(CNF).hexdigest())
    asked = []

    def opener(url, timeout=None):
        asked.append(url)
        return io.BytesIO(lzma.compress(CNF))

    assert locate(e) is None
    assert fetch([e], opener=opener) == []
    assert locate(e).read_bytes() == CNF
    assert locate(e).is_relative_to(paths.benchmarks_dir())
    assert len(asked) == 1 and asked[0].endswith(HASH)
    assert fetch([e], opener=opener) == [] and len(asked) == 1, "a file already there is not fetched"


@pytest.mark.parametrize("body", [lzma.compress(CNF + b"2 0\n"), b"<html>not found</html>"])
def test_a_download_that_is_not_the_listed_file_is_refused(home, body):
    """Bytes that changed upstream, or an error page, are reported and nothing is kept."""
    e = entry(hashlib.sha256(CNF).hexdigest())
    assert fetch([e], opener=lambda url, timeout=None: io.BytesIO(body)) == [HASH]
    assert locate(e) is None
    assert not list(paths.benchmarks_dir().rglob("*")) or \
        all(p.is_dir() for p in paths.benchmarks_dir().rglob("*"))


def test_a_failed_download_leaves_the_others(home):
    """One formula that cannot be had does not cost the rest."""
    good = entry(hashlib.sha256(CNF).hexdigest())
    bad = Entry(**{**good.__dict__, "name": "f" * 32})

    def opener(url, timeout=None):
        if url.endswith("f" * 32):
            raise OSError("no route")
        return io.BytesIO(lzma.compress(CNF))

    assert fetch([bad, good], opener=opener) == [bad.name]
    assert locate(good) is not None


def test_the_list_is_read_from_the_package():
    """The list ships as package data beside the module."""
    assert formulas.LIST.is_file() and formulas.LIST.parent.name == "gate"
