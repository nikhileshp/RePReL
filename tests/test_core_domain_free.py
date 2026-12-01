"""The core (Part A of the plan) must not know any concrete domain.

A core file may not import ``reprel.domains`` and may not contain, in a string used by the
code, an atom of a concrete domain's predicate (``at(``, ``delivered(``) or one of its object,
type or action names. Docstrings are documentation and are not checked.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

import reprel.domains  # noqa: F401  (registers the concrete domains)
from reprel.core.domain import DOMAINS

ROOT = Path(__file__).resolve().parents[1]

CORE_FILES = (
    "reprel/execution/subtask.py",
    "reprel/abstraction/nodes.py",
    "reprel/abstraction/dbn.py",
    "reprel/abstraction/node_abstraction.py",
    "reprel/planning/registry.py",
    "reprel/scripts/verify.py",
    "reprel/scripts/refine.py",
    "reprel/scripts/llm_refine.py",
    "reprel/scripts/ground_check.py",
)
# reprel/scripts/common.py is exempt: it is the existing wiring module, imports
# ``reprel.domains`` to fill the registries, and picks Taxi's option baselines by name.


def core_files() -> list[Path]:
    listed = [ROOT / f for f in CORE_FILES]
    return sorted({*listed, *(ROOT / "reprel" / "verification").glob("*.py")})


def domain_vocabulary() -> tuple[frozenset[str], frozenset[str]]:
    """(predicate names, other names) of every registered concrete domain."""
    predicates: set[str] = set()
    words: set[str] = set()
    for name, cls in DOMAINS.items():
        if not cls.__module__.startswith("reprel.domains"):
            continue
        predicates |= set(cls.predicates)
        words |= {name, *cls.actions, *(t for t in cls.types)}
    return frozenset(predicates), frozenset(words - {"object"})


def violations(source: str) -> list[str]:
    predicates, words = domain_vocabulary()
    tree = ast.parse(source)
    found: list[str] = []
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    atom_like = re.compile(r"\b(" + "|".join(sorted(predicates)) + r")\(")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names if a.name.startswith("reprel.domains")]
            found += [f"imports {name}" for name in names]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module.startswith("reprel.domains") or (
                module == "reprel" and any(a.name == "domains" for a in node.names)
            ):
                found.append(f"imports from {module}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in docstrings:
                continue
            if atom_like.search(node.value):
                found.append(f"atom of a concrete domain in {node.value!r}")
            elif node.value in words:
                found.append(f"name of a concrete domain: {node.value!r}")
    return found


def test_checker_flags_imports_atoms_and_names() -> None:
    assert violations("import reprel.domains.taxi\n")
    assert violations("from reprel.domains.taxi import TaxiDomain\n")
    assert violations("from reprel import domains\n")
    assert violations("x = 'in(P,taxi)'\n")
    assert violations("x = 'dropoff'\n")


def test_checker_ignores_docstrings_keywords_and_neutral_strings() -> None:
    source = '"""Example: at(taxi,L)."""\nfor a in b:\n    with c:\n        d = "kept at most"\n'
    assert violations(source) == []


@pytest.mark.parametrize("path", core_files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_core_file_is_domain_free(path: Path) -> None:
    if not path.exists():
        pytest.skip("not written yet")
    assert violations(path.read_text()) == []


def test_every_listed_core_file_exists() -> None:
    missing = [f for f in CORE_FILES if not (ROOT / f).exists()]
    assert missing == []
