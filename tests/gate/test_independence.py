"""What `gpap/gate` may lean on. The paper's evaluation layer and `gpap bench` leave this repository
(issue 105), and the gate is what stays to say that nothing changed when they do."""
import ast
from pathlib import Path

import pytest

from tests.conftest import REPO_ROOT

GATE = sorted((Path(REPO_ROOT) / "gpap" / "gate").glob("*.py"))
LEAVING = ("eval", "gpap.benchmark")


def imported(path):
    """Every module a file imports, in functions too."""
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield node.module or ""
            yield from (f"{node.module}.{a.name}" for a in node.names)


def leaving(name):
    return any(name == m or name.startswith(m + ".") for m in LEAVING)


def test_the_check_sees_an_import_in_a_function(tmp_path):
    """The next test passes on files it can read, so show that it can fail."""
    p = tmp_path / "m.py"
    p.write_text("def f():\n    from gpap import benchmark\n")
    assert any(leaving(m) for m in imported(p))


@pytest.mark.parametrize("path", GATE, ids=lambda p: p.name)
def test_the_gate_needs_nothing_that_is_leaving(path):
    """No module of the gate imports the evaluation layer or the benchmark driver."""
    assert not [m for m in imported(path) if leaving(m)]
