"""Convert an LLM EDGES/RATIONALES response into a two-slice DBN (JSON) and a D-FOCI spec (YAML).

python edges_to_dbn.py prompts/taxi/initial_prompt.txt responses/sample_response.txt --out dbn/pickup [--png]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml

# Prompt vocabulary -> taxi state atoms. None = not a state atom (dropped from D-FOCI).
TAXI = {
    "taxi_at": "at(taxi,{0})",
    "at": "at({0},{1})",
    "in_taxi": "in({0},taxi)",
    "dest": "dest({0},{1})",
    "at_dest": "delivered({0})",
    "action": None,
}
TYPES = {"P": "passenger", "Q": "passenger", "L": "location"}


def split(label: str) -> tuple[str, list[str]]:
    m = re.match(r"(\w+)\s*(?:\((.*)\))?", label.strip())
    return m.group(1), [a.strip() for a in (m.group(2) or "").split(",") if a.strip()]


INVISIBLE = dict.fromkeys(map(ord, "​‌‍⁠﻿­"))


def header(ln: str) -> str:
    """Normalise a heading line: drop invisible chars (pasted LLM output), '#', '*', ':' and case."""
    return ln.translate(INVISIBLE).strip().strip("#*: ").strip().upper()


def section(text: str, start: str, end: str | None) -> list[str]:
    lines = text.translate(INVISIBLE).splitlines()
    try:
        i = next(k for k, ln in enumerate(lines) if header(ln) == start.upper())
    except StopIteration:
        raise SystemExit(f"error: section header '{start}' not found") from None
    j = next((k for k in range(i + 1, len(lines)) if end and header(lines[k]) == end.upper()),
             len(lines))
    return lines[i + 1 : j]


def norm(label: str) -> str:
    """Canonical form of a node name for matching: no whitespace, backticks or case."""
    return re.sub(r"[\s`]", "", label).lower()


# "Now taxi_at(L) -> Next in_taxi(P)" (current prompt) or "n1,c3" (older ID-based prompts).
NAMED_EDGE = re.compile(r"\s*[-*\d.)]*\s*now\s+(.+?)\s*(?:->|→|=>)\s*next\s+([^:]+?)\s*(?::\s*(.*))?$",
                        re.IGNORECASE)
ID_EDGE = re.compile(r"\s*[-*]?\s*([nc]\d+)\s*,\s*([nc]\d+)\s*(?::\s*(.*))?$")


def parse(prompt: str, response: str) -> dict:
    operator = next(ln.strip() for ln in section(prompt, "Operator", "Nodes") if ln.strip())

    # Nodes are listed by name under "Now:" / "Next:"; give them internal IDs n1.., c1.. by order.
    nodes: dict[str, str] = {}
    lookup: dict[tuple[str, str], str] = {}  # (slice, normalised name) -> internal ID
    prefix = None
    for ln in section(prompt, "Nodes", "Task"):
        h = header(ln)
        if h in ("NOW", "NEXT"):
            prefix = "n" if h == "NOW" else "c"
            continue
        m = re.match(r"\s{2,}(?:[nc]\d+\s+)?(.+?)\s*$", ln)  # indented node line, old IDs optional
        if prefix and m:
            nid = f"{prefix}{sum(k.startswith(prefix) for k in nodes) + 1}"
            nodes[nid] = m.group(1)
            lookup[(prefix, norm(m.group(1)))] = nid

    def resolve(line: str) -> tuple[str, str, str | None] | None:
        if m := NAMED_EDGE.match(line):
            src, dst = lookup.get(("n", norm(m.group(1)))), lookup.get(("c", norm(m.group(2))))
            if not (src and dst):
                print(f"skipping invalid edge: {line.strip()}")
                return None
            return src, dst, m.group(3)
        if m := ID_EDGE.match(line):
            src, dst = m.group(1), m.group(2)
            if not (src.startswith("n") and dst.startswith("c") and src in nodes and dst in nodes):
                print(f"skipping invalid edge {src},{dst}")
                return None
            return src, dst, m.group(3)
        return None

    edges = []
    for ln in section(response, "EDGES", "RATIONALES"):
        if (r := resolve(ln)) and r[:2] not in edges:
            edges.append(r[:2])
    reasons = {}
    for ln in section(response, "RATIONALES", None):
        if (r := resolve(ln)) and r[2]:
            reasons[r[:2]] = r[2]

    return {
        "operator": operator,
        "now": {k: v for k, v in nodes.items() if k.startswith("n")},
        "next": {k: v for k, v in nodes.items() if k.startswith("c")},
        "edges": [{"from": s, "to": d, "rationale": reasons.get((s, d), "")} for s, d in edges],
        "parents": {c: [s for s, d in edges if d == c] for c in nodes if c.startswith("c")},
    }


def readable(dbn: dict) -> dict:
    """The DBN with node names instead of internal IDs. Edges always run Now -> Next, so
    "from" names a Now node and "to" names a Next node."""
    now, nxt = dbn["now"], dbn["next"]
    return {
        "operator": dbn["operator"],
        "now": list(now.values()),
        "next": list(nxt.values()),
        "edges": [{"from": now[e["from"]], "to": nxt[e["to"]], "rationale": e["rationale"]}
                  for e in dbn["edges"]],
        "parents": {nxt[c]: [now[p] for p in ps] for c, ps in dbn["parents"].items()},
    }


def to_dfoci(dbn: dict, domain: str = "taxi") -> dict:
    op_name, op_args = split(dbn["operator"])
    keep = set(op_args) | {"Q"}
    renames: dict[str, dict[str, str]] = {}
    counter: dict[str, int] = {}
    types: dict[str, str] = {a: TYPES[a] for a in op_args if a in TYPES}

    def literal(label: str) -> str | None:
        pred, args = split(label)
        if TAXI.get(pred, "") is None:
            return None
        # Give each predicate its own free variables (L -> L1, L2, ...), shared across slices.
        names = renames.setdefault(label, {})
        out = []
        for a in args:
            if a not in keep and a[0].isupper():
                if a not in names:
                    counter[a] = counter.get(a, 0) + 1
                    names[a] = f"{a}{counter[a]}"
                a = names[a]
            if a.rstrip("0123456789") in TYPES:
                types[a] = TYPES[a.rstrip("0123456789")]
            out.append(a)
        return TAXI[pred].format(*out) if pred in TAXI else f"{pred}({','.join(out)})"

    head = f"{op_name}({','.join(op_args)})"
    statements, reward, term = [], [], []
    for c, label in dbn["next"].items():
        parents = [p for p in (literal(dbn["now"][n]) for n in dbn["parents"][c]) if p]
        parents = list(dict.fromkeys(parents))
        if label == "reward":
            reward = parents
        elif label == "terminated":
            term = parents
        elif parents:
            statements.append({"operator": head, "influences": parents, "target": literal(label)})

    return {
        "domain": domain,
        "source": "learned",
        "types": types,
        "reward_parents": [],
        "statements": statements,
        "operators": {head: {"reward_parents": reward, "termination_parents": term}},
    }


def plot(dbn: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    now, nxt = list(dbn["now"]), list(dbn["next"])
    rows = max(len(now), len(nxt))
    pos = {n: (0.0, rows - i) for i, n in enumerate(now)}
    pos |= {c: (1.0, rows - i) for i, c in enumerate(nxt)}

    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
               "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#000080", "#b8860b"]
    color = {c: palette[i % len(palette)] for i, c in enumerate(nxt)}

    fig, ax = plt.subplots(figsize=(9, 0.5 * rows + 1.5))
    for e in dbn["edges"]:
        (x0, y0), (x1, y1) = pos[e["from"]], pos[e["to"]]
        ax.annotate("", xy=(x1 - 0.02, y1), xytext=(x0 + 0.02, y0),
                    arrowprops={"arrowstyle": "->", "color": color[e["to"]], "lw": 1.4})
    for n, label in dbn["now"].items():
        ax.text(0, pos[n][1], f"{label}  ", ha="right", va="center")
    for c, label in dbn["next"].items():
        ax.text(1, pos[c][1], f"  {label}", ha="left", va="center", color=color[c],
                weight="bold")
    ax.scatter(*zip(*pos.values()), s=30, color="black", zorder=3)
    ax.text(0, rows + 1, "t", ha="center", weight="bold")
    ax.text(1, rows + 1, "t+1", ha="center", weight="bold")
    ax.set_title(f"DBN for {dbn['operator']}")
    ax.set_xlim(-0.8, 1.8)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prompt")
    ap.add_argument("response")
    ap.add_argument("--out", required=True, help="output path without extension")
    ap.add_argument("--png", action="store_true", help="also save a plot of the DBN")
    args = ap.parse_args(argv)

    dbn = parse(Path(args.prompt).read_text(), Path(args.response).read_text())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(readable(dbn), indent=2))
    with out.with_suffix(".yaml").open("w") as fh:
        yaml.safe_dump(to_dfoci(dbn), fh, sort_keys=False)
    if args.png:
        plot(dbn, out.with_suffix(".png"))
    print(f"{dbn['operator']}: {len(dbn['edges'])} edges -> {out}.json, {out}.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
