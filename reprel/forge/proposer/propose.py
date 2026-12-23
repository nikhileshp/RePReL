"""Proposer for fixed-size substitute variables, as code.

Run from the RePReL repo root (largo-cmi), e.g.

  # 1. build the prompt for one operator from its current fixed-size state
  uv run python reprel/forge/proposer/propose.py prompt \
      --domain boxworld --operator pick_key \
      --features results/archive/largo/dqn_features/boxworld.json \
      --describe reprel/forge/proposer/describe_boxworld.json \
      --out /tmp/prop/pick_key_prompt.txt

  # 2. get an answer: --model calls Claude (needs ANTHROPIC_API_KEY); otherwise paste the
  #    model's JSON reply into the answer file yourself
  uv run --with anthropic python .../propose.py ask --prompt /tmp/prop/pick_key_prompt.txt \
      --model claude-opus-5-5 --out /tmp/prop/pick_key_answer.json

  # 3. check the answer (code runs, values hashable, value count on n vs n+1 objects) and
  #    write a spec usable as --features
  uv run python .../propose.py check --domain boxworld --operator pick_key \
      --features results/archive/largo/dqn_features/boxworld.json \
      --answer /tmp/prop/pick_key_answer.json --out /tmp/prop/spec.json

  # 4. learn or audit with the proposed state: any largo_learn / largo_audit arguments
  #    after "--"; --features may be a spec written by "check"
  uv run python .../propose.py learn -- --domain boxworld --kept /tmp/empty.json \
      --features /tmp/prop/spec.json --conditions largo_fixed --steps 500000
  uv run python .../propose.py audit -- --domain boxworld --operator pick_key \
      --passengers 3 --features /tmp/prop/spec.json --out /tmp/prop/audit

Spec format (per operator; a plain list of column names still works):
  {"pick_key": {"keep": ["neighbor(Dir,Sensed)"],
                "new": [{"name": "offset_k", "code": "def offset_k(v): ..."}],
                "inputs": ["at(K,Location)", "at(agent,Location)", ...]}}
"inputs" are the current variables the code may read (the state given to the proposer).

The proposer's code is executed in this process with a small set of builtins. Read it
before running "check" on an answer you did not write.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Hashable, Mapping
from pathlib import Path

PROMPT = """\
You are given one subtask of a reinforcement-learning agent and the variables of its
current abstract state. These variables keep the optimal action in every state, but some
may be finer than needed, or may take more values when the number of objects grows.

Subtask: {operator}({params})
Agent actions: {actions}

Value types (the constants that appear inside variable values):
{types}

Current variables. Your code receives them as a Python dict `v`. Each variable is an
atom pattern; its value is a tuple with one entry per true atom matching the pattern,
each entry a tuple of the values the pattern's free variables take in that atom
(an empty tuple when no such atom is true).
{variables}

Task: write up to {k} new variables, each as a Python function

    def <name>(v: dict) -> Hashable:
        \"\"\"<one-line meaning>\"\"\"
        ...

using only the entries of `v` above and Python builtins (no imports). Together with the
current variables you choose to keep, the new variables must
  1. keep the information needed to choose the best action,
  2. take a number of values that does not grow with the number of objects,
  3. be coarser than the current variables (fewer distinct values).
Return values should be ints, strings, None, or tuples of these.

Reply with one JSON object and nothing else:
{{"keep": [<names of current variables to keep>],
 "new": [{{"name": "<name>", "code": "<the function source>", "reason": "<one line>"}}]}}
"""

SAFE_BUILTINS = {
    n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n)
    for n in ("abs", "min", "max", "sum", "len", "range", "sorted", "tuple", "list", "dict",
              "set", "frozenset", "int", "float", "str", "bool", "any", "all", "zip",
              "enumerate", "round", "isinstance", "None", "True", "False", "map", "filter")
}


# --- columns ------------------------------------------------------------------------------

def base_columns(problem, op: str) -> dict:
    """Every column the repo can build for ``op``: scope, joins, ``any``, offsets, nearest."""
    from reprel.abstraction.nodes import build_node_sets  # noqa: F401  (import check)
    from reprel.largo.scope import conditioned_join_columns, join_columns
    from reprel.largo.substitute import any_columns, nearest_columns, object_types, offset_column
    from reprel.largo.table import scope_columns
    from reprel.scripts.largo_learn import _located_types, build_node_sets as bns

    nodes = bns(problem.domain, problem.planner.operator_specs)
    objects = object_types(nodes)
    spec = {s.name: s for s in problem.planner.operator_specs}[op]
    extra = nearest_columns(problem.domain.predicates, _located_types(problem)) + [
        offset_column(r) for r, _ in spec.params]
    cols = (scope_columns(nodes[op]) + join_columns(nodes[op])
            + any_columns(nodes[op], objects, {"dir": 4, "sensed": 8})
            + conditioned_join_columns(nodes[op]) + extra)
    if getattr(problem, "name", "") == "craftworld":
        cols.append(craftworld_grid_column(problem.domain.size))
    return {c.name: c for c in cols}


GRID = "grid(DR,DC,Kind)"


def craftworld_grid_column(size: int):  # noqa: ANN201
    """CraftWorld's agent-centred grid, as the DQN encoder sees it (results/archive/largo/ego_2m):
    every cell within 7 rows and columns of the agent (all of the 8 x 8 board from any
    cell), as (row offset, column offset, kind) for each non-empty cell. Kind = 'wall' off
    the board, 'P' for the operator's own object, else the object's type ('rock', 'tree',
    'chopped_tree', 'sticks', 'built_sticks', 'wheat', 'baked_wheat', 'bread', 'axe',
    'hammer'). No object names. The held object is carried by the agent and not listed. Its
    size depends on the board, not on the number of objects."""
    from reprel.core.atoms import Atom
    from reprel.largo.table import Column

    def value(state, binding):  # noqa: ANN001, ANN202
        held = next((a.args[0] for a in state.atoms_with("holding")), None)
        cells = {}
        agent = None
        for a in state.atoms_with("at"):
            obj, loc = a.args
            if obj == "agent":
                agent = loc
            elif obj != held:
                cells.setdefault(loc, []).append(obj)
        _, ar, ac = agent.split("_")
        ar, ac = int(ar), int(ac)
        targets = set(binding.values())
        out = []
        for dr in range(-7, 8):
            for dc in range(-7, 8):
                r, c = ar + dr, ac + dc
                if not (0 <= r < size and 0 <= c < size):
                    if abs(dr) <= 1 and abs(dc) <= 1:
                        out.append((dr, dc, "wall"))
                    continue
                for obj in cells.get(f"l_{r}_{c}", ()):
                    k = obj.split("_")[0]
                    if obj in targets:
                        k = "P"
                    elif k == "tree" and state.holds(Atom("chopped", (obj,))):
                        k = "chopped_tree"
                    elif k == "sticks" and state.holds(Atom("built", (obj,))):
                        k = "built_sticks"
                    elif k == "wheat" and state.holds(Atom("baked", (obj,))):
                        k = "baked_wheat"
                    out.append((dr, dc, k))
        return tuple(sorted(out))

    return Column(GRID, value)


def compile_new(entry: Mapping) -> callable:
    ns: dict = {"__builtins__": SAFE_BUILTINS, "Hashable": Hashable}
    exec(entry["code"], ns)  # noqa: S102  (proposer code; see module text)
    fn = ns.get(entry["name"])
    if not callable(fn):
        fns = [v for v in ns.values() if type(v).__name__ == "function"]
        if len(fns) != 1:
            raise ValueError(f"no function named {entry['name']!r} in its code")
        fn = fns[0]
    return fn


def spec_columns(problem, op: str, spec) -> list:
    """Columns for one operator from a plain name list or a {keep, new, inputs} spec."""
    from reprel.largo.table import Column

    avail = base_columns(problem, op)
    if isinstance(spec, list):
        return [avail[n] for n in spec]
    inputs = [avail[n] for n in spec.get("inputs", spec.get("keep", []))]
    cols = [avail[n] for n in spec.get("keep", [])]
    for entry in spec.get("new", []):
        fn = compile_new(entry)

        def value(state, binding, fn=fn):  # noqa: ANN001, ANN202
            return fn({c.name: c.fn(state, binding) for c in inputs})

        cols.append(Column(entry["name"], value))
    return cols


def patch_learner() -> None:
    """Let largo_learn / largo_audit read a spec file as --features."""
    import reprel.scripts.largo_learn as ll
    from reprel.largo.substitute import FeatureAbstraction

    def feature_abstraction(problem, features):  # noqa: ANN001, ANN202
        return FeatureAbstraction({op: spec_columns(problem, op, s) for op, s in features.items()})

    ll.feature_abstraction = feature_abstraction


# --- samples ------------------------------------------------------------------------------

def samples(domain: str, n: int, op: str, rows: int, seed: int = 0) -> list:
    """(state, binding) pairs of ``op`` from the repo's own exploration data."""
    from reprel.scripts.largo_learn import make_instance
    from reprel.scripts.largo_run import collect

    problem = make_instance(domain, n)
    table = collect(problem, rows, seed, cap=True)[op]
    out = [(s, b) for s, b, ok in zip(table.states, table.bindings, table.in_scope, strict=True)
           if ok]
    return problem, out


def default_n(domain: str) -> int:
    return 2 if domain == "boxworld" else 3


# --- commands -----------------------------------------------------------------------------

def cmd_prompt(a) -> int:
    problem, pairs = samples(a.domain, a.n or default_n(a.domain), a.operator, a.rows)
    names = json.loads(Path(a.features).read_text())[a.operator]
    if isinstance(names, dict):
        names = names.get("inputs", names.get("keep", []))
    avail = base_columns(problem, a.operator)
    desc = json.loads(Path(a.describe).read_text()) if a.describe else {}
    if "variables" not in desc:  # old flat format: variable -> meaning
        desc = {"variables": desc}
    tdesc, vdesc = desc.get("types", {}), desc["variables"]
    spec = {s.name: s for s in problem.planner.operator_specs}[a.operator]
    params = {r for r, _ in spec.params}
    used = []
    lines = []
    for nm in names:
        col = avail[nm]
        ex = []
        for s, b in pairs:
            val = col.fn(s, b)
            if val not in ex:
                ex.append(val)
            if len(ex) == 3:
                break
        meaning = vdesc.get(nm, "(no description given)")
        args = [x.strip() for x in nm[nm.find("(") + 1:nm.rfind(")")].split(",")] if "(" in nm else []
        free = [x for x in args if x[:1].isupper() and x not in params]
        used += [x for x in free if x not in used]
        shape = ("entries: (" + ", ".join(free) + ")") if free else "no free variables"
        lines.append(f'- v["{nm}"]: {meaning}\n    {shape}; example values: '
                     + "; ".join(repr(x) for x in ex))
    types = "\n".join(f"- {t}: {tdesc.get(t, '(no description given)')}" for t in used)
    acts = ", ".join(str(x) for x in problem.domain.actions)
    if "actions" in tdesc:
        acts += f" ({tdesc['actions']})"
    text = PROMPT.format(operator=a.operator, params=", ".join(r for r, _ in spec.params),
                         actions=acts, types=types or "- (none)",
                         variables="\n".join(lines), k=a.k)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(text)
    return 0


def cmd_ask(a) -> int:
    import anthropic

    text = Path(a.prompt).read_text()
    client = anthropic.Anthropic()
    msg = client.messages.create(model=a.model, max_tokens=4000,
                                 messages=[{"role": "user", "content": text}])
    reply = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    start, end = reply.find("{"), reply.rfind("}")
    answer = json.loads(reply[start:end + 1])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"model": a.model, "prompt": text, "reply": reply,
                                       **answer}, indent=1))
    print(json.dumps(answer, indent=1))
    return 0


def cmd_check(a) -> int:
    answer = json.loads(Path(a.answer).read_text())
    inputs = json.loads(Path(a.features).read_text())[a.operator]
    spec = {"keep": answer.get("keep", []),
            "new": [{"name": e["name"], "code": e["code"]} for e in answer.get("new", [])],
            "inputs": inputs if isinstance(inputs, list) else inputs.get("inputs", [])}
    n0 = a.n or default_n(a.domain)
    report = {}
    for n in (n0, n0 + 1):
        problem, pairs = samples(a.domain, n, a.operator, a.rows)
        cols = spec_columns(problem, a.operator, spec)
        old = spec_columns(problem, a.operator, spec["inputs"])
        seen = {c.name: set() for c in cols}
        keys_new, keys_old, errors = set(), set(), {}
        for s, b in pairs:
            row = []
            for c in cols:
                try:
                    v = c.fn(s, b)
                    hash(v)
                except Exception as e:  # noqa: BLE001
                    errors[c.name] = f"{type(e).__name__}: {e}"
                    v = "<error>"
                seen[c.name].add(v)
                row.append(v)
            keys_new.add(tuple(row))
            keys_old.add(tuple(c.fn(s, b) for c in old))
        report[n] = {"values per variable": {k: len(v) for k, v in seen.items()},
                     "abstract states (proposed)": len(keys_new),
                     "abstract states (current)": len(keys_old), "errors": errors}
    for n, r in report.items():
        print(f"== {n} objects: {json.dumps(r, indent=1)}")
    out = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
    out[a.operator] = spec
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("spec written:", a.out, "(next: propose.py audit / learn)")
    return 1 if any(r["errors"] for r in report.values()) else 0


def cmd_run(module: str, rest: list[str]) -> int:
    patch_learner()
    if module == "learn":
        from reprel.scripts.largo_learn import main
    else:
        from reprel.scripts.largo_audit import main
    return main(rest)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("learn", "audit"):
        rest = argv[1:]
        if rest and rest[0] == "--":
            rest = rest[1:]
        return cmd_run(argv[0], rest)
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("prompt", "check"):
        q = sub.add_parser(name)
        q.add_argument("--domain", required=True)
        q.add_argument("--operator", required=True)
        q.add_argument("--features", required=True, help="current fixed-size state (JSON)")
        q.add_argument("--n", type=int, default=0, help="objects (default 2 boxes / 3 passengers)")
        q.add_argument("--rows", type=int, default=2000)
        q.add_argument("--out", required=True)
        if name == "prompt":
            q.add_argument("--describe", default="", help="JSON: variable -> meaning")
            q.add_argument("--k", type=int, default=3)
        else:
            q.add_argument("--answer", required=True)
    q = sub.add_parser("ask")
    q.add_argument("--prompt", required=True)
    q.add_argument("--model", default="claude-opus-5-5")
    q.add_argument("--out", required=True)
    a = p.parse_args(argv)
    return {"prompt": cmd_prompt, "check": cmd_check, "ask": cmd_ask}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
