"""A small first-order language for abstractions, with an evaluator and a printer.

A formula is a string in Python syntax: ``exists(l, at(P, l) & beyond(here, d, l))``. The sort of a
quantified variable follows from its name: l, m are cells, d, e directions, o, q objects. A cell
variable is always bound by an atom ``at(T, l)`` in the same scope. T is an object, an operator
parameter or a place defined by a formula (``PLACES`` in ``logic_library``).

Terms: ``here`` (the agent's cell), ``next(l, d)``, ``go(k, d)`` (k times next from here),
``right(d)``, ``left(d)``, ``back(d)``; of the action: ``to`` (its cell), ``arg`` (its object),
``way`` (its direction, for turn). ``beyond(l, d, m)``: m lies further in direction d than l.
``within(l, k, m)``: m is at most k steps from l, ignoring walls (first-order for a fixed k).
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from functools import cache

DIRS = ("N", "S", "W", "E")
TURN = {"right": dict(zip("NESW", "ESWN", strict=True)),
        "left": dict(zip("NESW", "WNES", strict=True)),
        "back": dict(zip("NESW", "SWNE", strict=True))}
CELL, WAY, OBJECT = ("l", "m"), ("d", "e"), ("o", "q")


class World:
    """One state, the operator's parameters and one action, as a structure of the language."""

    vec: dict[str, tuple[int, int]]

    def __init__(self, here: tuple, pos: dict[str, list[tuple]], role: dict[str, str]) -> None:
        self.here, self.pos, self.role = here, pos, role
        self.rel: dict[str, set] = {}  # relation -> its tuples
        self.num: dict[str, dict] = {}  # function to numbers -> values
        self.test: dict[str, Callable] = {}  # relations given by a function
        self.name, self.to, self.arg, self.way = "", None, None, None
        self.memo: dict = {}

    def obj(self, t: str) -> str:
        return self.role.get(t, t)

    def at(self, t: str) -> list[tuple]:
        if t in PLACES:
            if t not in self.memo:
                near = {c for cs in self.pos.values() for c in cs}
                near |= {self.next(c, d) for c in near for d in DIRS}
                f = compiled(PLACES[t], ("l",))
                self.memo[t] = [c for c in sorted(near) if f(self, c)]
            return self.memo[t]
        return self.pos.get(self.obj(t), [])

    def next(self, c: tuple, d: str, k: int = 1) -> tuple:
        v = self.vec[d]
        return c[0] + k * v[0], c[1] + k * v[1]

    def beyond(self, a: tuple, d: str, b: tuple) -> bool:
        v = self.vec[d]
        return (b[0] - a[0]) * v[0] + (b[1] - a[1]) * v[1] > 0

    def holds(self, p: str, *args) -> bool:  # noqa: ANN002
        if None in args:  # an action without this argument
            return False
        args = tuple(self.obj(a) if isinstance(a, str) else a for a in args)
        if p in self.test:
            return bool(self.test[p](*args))
        return args in self.rel.get(p, ())


def steps(a: tuple, b: tuple) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


PLACES: dict[str, str] = {}
DEFINED: dict[str, tuple[tuple[str, ...], str]] = {}  # predicate -> (parameters, formula)


# ------------------------------------------------------------------ evaluation
def _src(n: ast.AST, bound: frozenset[str]) -> str:  # noqa: PLR0911, C901
    r = lambda x: _src(x, bound)  # noqa: E731
    if isinstance(n, ast.BoolOp | ast.IfExp):
        raise ValueError("use &, | and ~")
    if isinstance(n, ast.BinOp):
        op = {ast.BitAnd: "and", ast.BitOr: "or", ast.Add: "+", ast.Sub: "-",
              ast.Mult: "*"}[type(n.op)]
        return f"({r(n.left)} {op} {r(n.right)})"
    if isinstance(n, ast.UnaryOp):
        return f"(not {r(n.operand)})"
    if isinstance(n, ast.Compare):
        sides = (n.left, *n.comparators)
        if len(sides) > 2 or any(isinstance(x, ast.BinOp) and isinstance(
                x.op, ast.BitAnd | ast.BitOr) for x in sides):
            raise ValueError("put comparisons in brackets: & and | bind tighter in Python")
        op = {ast.Eq: "==", ast.NotEq: "!=", ast.GtE: ">=", ast.Gt: ">"}[type(n.ops[0])]
        return f"({r(n.left)} {op} {r(n.comparators[0])})"
    if isinstance(n, ast.Constant):
        return repr(n.value)
    if isinstance(n, ast.Name):
        if n.id in bound:
            return n.id
        if n.id in ("here", "to", "way", "arg"):
            return f"W.{n.id}"
        return repr(n.id) if n.id in DIRS else f"W.obj({n.id!r})"
    f, a = n.func.id, n.args
    if f in ("exists", "atleast", "total"):
        body = a[-1] if f != "total" else a[1]
        v = a[1 if f == "atleast" else 0].id
        new = bound | {v}
        if v in CELL:
            t = _guard(body, v)
            over = f"W.at({_name(t, bound)})"
        else:
            over = "DIRS" if v in WAY else "W.pos"
        inner = _src(body, new)
        if f == "exists":
            return f"any({inner} for {v} in {over})"
        if f == "total":
            return f"sum({_src(a[2], new)} for {v} in {over} if {inner})"
        return f"(sum(bool({inner}) for {v} in {over}) >= {r(a[0])})"
    if f == "at":
        return f"({r(a[1])} in W.at({_name(a[0], bound)}))"
    if f in ("next", "beyond"):
        return f"W.{f}({', '.join(map(r, a))})"
    if f == "go":
        return f"W.next(W.here, {r(a[1])}, {r(a[0])})"
    if f in TURN:
        return f"TURN[{f!r}][{r(a[0])}]"
    if f == "within":
        return f"(steps({r(a[0])}, {r(a[2])}) <= {r(a[1])})"
    if f == "longer":  # longer(d, l): l is further away along d's axis than along the other
        return f"longer(W, {r(a[0])}, {r(a[1])})"
    if f == "closer":
        return f"(steps(W.here, {r(a[0])}) < steps(W.here, {r(a[1])}))"
    if f == "lessFar":  # lessFar(a, b, c, e): a is closer to b than c to e
        return f"(steps({r(a[0])}, {r(a[1])}) < steps({r(a[2])}, {r(a[3])}))"
    if f in ("vertical", "horizontal"):
        return f"({r(a[0])} in {tuple('NS' if f == 'vertical' else 'EW')!r})"
    if f == "act":
        return f"(W.name == {a[0].id!r})"
    if f in ("hp", "dmg"):
        return f"W.num[{f!r}].get({r(a[0])}, 0)"
    if f in DEFINED:
        args = [_name(x, bound) if p == "T" else r(x)
                for p, x in zip(DEFINED[f][0], a, strict=True)]
        return f"call({f!r})(W, {', '.join(args)})"
    return f"W.holds({f!r}{''.join(', ' + r(x) for x in a)})"


def _name(t: ast.AST, bound: frozenset[str]) -> str:
    return t.id if t.id in bound or t.id == "T" else repr(t.id)


def _guard(body: ast.AST, v: str) -> ast.AST:
    """T of the conjunct at(T, v)."""
    todo = [body]
    while todo:
        n = todo.pop(0)
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitAnd):
            todo += [n.left, n.right]
        elif isinstance(n, ast.Call) and n.func.id == "at" and getattr(n.args[1], "id", "") == v:
            return n.args[0]
    raise ValueError(f"cell variable {v} is not bound by at(T, {v})")


def longer(w: World, d: str, c: tuple) -> bool:
    i = 0 if w.vec[d][0] else 1
    return abs(c[i] - w.here[i]) > abs(c[1 - i] - w.here[1 - i])


@cache
def compiled(text: str, params: tuple[str, ...] = ()) -> Callable:
    src = _src(ast.parse(text, mode="eval").body, frozenset(params))
    env = {"DIRS": DIRS, "TURN": TURN, "steps": steps, "longer": longer, "call": call}
    return eval(f"lambda {', '.join(('W', *params))}: bool({src})", env)  # noqa: S307 - our text


@cache
def call(name: str) -> Callable:
    return compiled(DEFINED[name][1], DEFINED[name][0])


# ------------------------------------------------------------------ printing
def show(text: str) -> str:
    return _show(ast.parse(text, mode="eval").body)[0]


def _show(n: ast.AST) -> tuple[str, int]:
    """(text, how tightly it binds)."""
    if isinstance(n, ast.BinOp):
        op, p = {ast.BitAnd: (" ∧ ", 2), ast.BitOr: (" ∨ ", 1), ast.Add: (" + ", 4),
                 ast.Sub: (" - ", 4), ast.Mult: ("·", 5)}[type(n.op)]
        return op.join(s if q >= p else f"({s})" for s, q in map(_show, (n.left, n.right))), p
    if isinstance(n, ast.UnaryOp):
        s, q = _show(n.operand)
        return "¬" + (s if q >= 6 else f"({s})"), 6
    if isinstance(n, ast.Compare):
        op = {ast.Eq: "=", ast.NotEq: "≠", ast.GtE: "≥", ast.Gt: ">"}[type(n.ops[0])]
        return f"{_show(n.left)[0]} {op} {_show(n.comparators[0])[0]}", 3
    if isinstance(n, ast.Constant):
        return str(n.value), 9
    if isinstance(n, ast.Name):
        return n.id, 9
    f, a = n.func.id, [_show(x)[0] for x in n.args]
    if f == "exists":
        return f"∃{a[0]} ({a[1]})", 6
    if f == "atleast":
        return f"∃≥{a[0]} {a[1]} ({a[2]})", 6
    if f == "total":
        return f"Σ{a[0]}: {a[1]} ({a[2]})", 3
    return f"{f}({', '.join(a)})", 9
