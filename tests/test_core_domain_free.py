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

# Repository root; the paths below are relative to it.
ROOT = Path(__file__).resolve().parents[1]

# Core files outside reprel/verification (every file in that package is added by core_files).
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
    """Every file that must be domain-free: the listed ones and all of reprel/verification."""
    listed = [ROOT / f for f in CORE_FILES]
    # the glob picks up verification modules added later, so they are checked automatically
    return sorted({*listed, *(ROOT / "reprel" / "verification").glob("*.py")})


def domain_vocabulary() -> tuple[frozenset[str], frozenset[str]]:
    """(predicate names, other names) of every registered concrete domain."""
    predicates: set[str] = set()
    words: set[str] = set()
    for name, cls in DOMAINS.items():
        # the made-up test domains register themselves too; only real ones count here
        if not cls.__module__.startswith("reprel.domains"):
            continue
        predicates |= set(cls.predicates)
        # the registry name, the action names and the type names of the domain
        words |= {name, *cls.actions, *(t for t in cls.types)}
    # "object" is the generic root type, not a word of any one domain
    return frozenset(predicates), frozenset(words - {"object"})


def violations(source: str) -> list[str]:
    """Every place where Python ``source`` refers to a concrete domain, as readable messages."""
    predicates, words = domain_vocabulary()
    tree = ast.parse(source)
    found: list[str] = []
    # identities of the string constants that are docstrings (first statement of a module,
    # class or function); these are exempt from the check
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    # a predicate name directly followed by "(" reads as an atom, e.g. "at(" or "in("; the
    # bare word "at" inside a sentence does not match
    atom_like = re.compile(r"\b(" + "|".join(sorted(predicates)) + r")\(")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            # import reprel.domains...
            names = [a.name for a in node.names if a.name.startswith("reprel.domains")]
            found += [f"imports {name}" for name in names]
        elif isinstance(node, ast.ImportFrom):
            # from reprel.domains... import x, and from reprel import domains
            module = node.module or ""
            if module.startswith("reprel.domains") or (
                module == "reprel" and any(a.name == "domains" for a in node.names)
            ):
                found.append(f"imports from {module}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in docstrings:
                continue
            if atom_like.search(node.value):
                # a string that contains an atom of a concrete domain's predicate
                found.append(f"atom of a concrete domain in {node.value!r}")
            elif node.value in words:
                # a string that is exactly a domain, action or type name
                found.append(f"name of a concrete domain: {node.value!r}")
    return found


def test_checker_flags_imports_atoms_and_names() -> None:
    """The checker itself works: each kind of domain reference is caught.

    Without this, the per-file test below could pass only because the checker finds nothing.
    """
    # the three ways of importing the domains package
    assert violations("import reprel.domains.taxi\n")
    assert violations("from reprel.domains.taxi import TaxiDomain\n")
    assert violations("from reprel import domains\n")
    # a Taxi atom inside a string, and a Taxi action name as a whole string
    assert violations("x = 'in(P,taxi)'\n")
    assert violations("x = 'dropoff'\n")


def test_checker_ignores_docstrings_keywords_and_neutral_strings() -> None:
    """The checker gives no false alarm on text that only looks like domain vocabulary."""
    # a docstring with a Taxi atom, the Python keywords "for ... in" and "with", and a
    # string where "at" is an ordinary English word
    source = '"""Example: at(taxi,L)."""\nfor a in b:\n    with c:\n        d = "kept at most"\n'
    assert violations(source) == []


# One test per core file, named by its path so that a failure says which file it is.
@pytest.mark.parametrize("path", core_files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_core_file_is_domain_free(path: Path) -> None:
    """A core file contains no import, atom or name of a concrete domain."""
    # a listed file that is not there is reported by test_every_listed_core_file_exists
    if not path.exists():
        pytest.skip("not written yet")
    assert violations(path.read_text()) == []


def test_every_listed_core_file_exists() -> None:
    """Every path in ``CORE_FILES`` is a real file, so the test above skips nothing silently."""
    missing = [f for f in CORE_FILES if not (ROOT / f).exists()]
    assert missing == []
