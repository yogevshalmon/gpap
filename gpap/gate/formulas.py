"""The formulas the gate runs on: a list in the repository (formulas.tsv), the files fetched.

`quick` is for every change; `wide`, which contains it, takes one formula from each family the
list knows, and is for changes to the engine and the kernels. Both were drawn by family and by what
drives the engine (clause count and length, the share of binary clauses, occurrence lists), never
by how gpap did on them, with some that once stressed it added by name. `sampler` rows are files
of the repository: circuits, for the encoders, and formulas with a declared sampling support.

A fetched formula is named by its hash in the public benchmark database and kept only when its
bytes have the listed SHA-256, so every machine runs the same files.
"""
from __future__ import annotations

import csv
import hashlib
import lzma
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from gpap import paths

LIST = Path(__file__).resolve().parent / "formulas.tsv"
URL = "https://benchmark-database.de/file/"
SETS = {"none": (), "quick": ("quick", "sampler"), "wide": ("quick", "sampler", "wide")}


@dataclass(frozen=True)
class Entry:
    set: str             # "quick", "wide" or "sampler"
    name: str            # the database's hash, or a path inside the repository
    family: str
    clauses: int
    variables: int
    longest_clause: "int | None"
    answer: str          # "sat", "unsat" or "unknown"
    sha256: str          # of the unpacked file; "" for a file of the repository
    why: str
    cycles: int          # a circuit's unroll depth; 0 for a CNF

    @property
    def id(self) -> str:
        """What a case on this formula is called."""
        return f"formula:{self.name[:8]}" if self.sha256 else f"repo:{Path(self.name).stem}"


def entries(which: str) -> "list[Entry]":
    """The formulas of a set, smallest first."""
    if which not in SETS:
        raise ValueError(f"unknown formula set {which!r} (have: {', '.join(SETS)})")
    with LIST.open(newline="") as fh:
        rows = [Entry(set=r["set"], name=r["name"], family=r["family"],
                      clauses=int(r["clauses"]), variables=int(r["variables"]),
                      longest_clause=int(r["longest_clause"]) if r["longest_clause"] else None,
                      answer=r["answer"], sha256=r["sha256"], why=r["why"],
                      cycles=int(r["cycles"]))
                for r in csv.DictReader(fh, delimiter="\t")]
    return sorted((r for r in rows if r.set in SETS[which]), key=lambda r: (r.clauses, r.name))


def _fetched(e: Entry) -> Path:
    return paths.benchmarks_dir() / "gate" / f"{e.name}.cnf"


def locate(e: Entry) -> "Path | None":
    """The formula's file on this machine, or None where it still has to be fetched. A file that
    is there is trusted: `fetch` checked it, or the user put it (or a link) there."""
    if e.sha256:
        p = _fetched(e)
    else:
        root = paths.repo_root()
        if root is None:
            return None
        p = root / e.name
    return p if p.is_file() else None


def fetch(es: "list[Entry]", *, opener=urllib.request.urlopen, say=lambda s: None) -> "list[str]":
    """Download the formulas that are not here yet, unpack them and check their bytes. Returns the
    names of those it could not get; the rest are in place. Nothing is left under a formula's name
    unless its checksum matched, an interrupted download included."""
    missing = []
    for e in es:
        if not e.sha256 or locate(e) is not None:
            continue
        dest = _fetched(e)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(f".part{os.getpid()}")
        digest = hashlib.sha256()
        try:
            with opener(URL + e.name, timeout=60) as r, lzma.open(r) as src, part.open("wb") as out:
                while block := src.read(1 << 20):
                    digest.update(block)
                    out.write(block)
            if digest.hexdigest() != e.sha256:
                raise OSError("its bytes are not the listed file's")
            part.replace(dest)
            say(f"fetched {e.name[:8]} ({e.family})")
        except (OSError, EOFError, lzma.LZMAError) as err:
            missing.append(e.name)
            say(f"could not fetch {e.name[:8]} ({e.family}): {err}")
        finally:
            part.unlink(missing_ok=True)
    return missing
