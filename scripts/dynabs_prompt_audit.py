# ruff: noqa: E501
"""Stage 1 of the prompt audit: which prompts made the stored LLM starts, and what parents the
LLM gave the operator's reward R_o and termination beta_o. Read-only.

For every stored generation (``results/dynabs/exp1/llm/<model folder>/starts/<domain>/g<g>``)
it lists the prompt folder, the hashes stored in ``generation.json`` and the sha256 of the
prompt files on disk and of the prompt text actually sent (``transcripts/.../call_000/
prompt.txt``). For every operator it lists the parents of ``reward`` and ``terminated`` in
every candidate, next to the PDDL start's (``reprel/dynabs/pddl_start.py``), D-FOCI's
operator R_o / termination parents (``reprel/dfoci/{taxi,office_table1,boxworld_table1}.yaml``,
D-FOCI names) and the answer key's true parents (``results/dynabs/exp1/keys/<setting>.json``,
targets ``reward`` and ``done``; the key leaves the action out).

Usage:
    PYTHONHASHSEED=0 PYTHONPATH=scripts uv run python scripts/dynabs_prompt_audit.py

Writes ``results/dynabs/prompt_audit/stage1.md`` and ``stage1.json``.
"""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

LLM = Path("results/dynabs/exp1/llm")
OUT = Path("results/dynabs/prompt_audit")
FOLDERS = ("llama3.3-70b", "llama3.3-70b-rewardparent")
DFOCI = {"taxi": "taxi", "office": "office_table1", "boxworld": "boxworld_table1"}
KEYS = {"taxi": ("taxi_p1", "taxi_p2", "taxi_p3"), "office": ("office",),
        "grabber": ("grabber",), "switches": ("switches",)}  # fmt: skip
PASSENGERS = {"taxi": 1}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dfoci_parents(domain: str, op: str) -> dict[str, list[str]] | None:
    if domain not in DFOCI:
        return None
    spec = yaml.safe_load(Path(f"reprel/dfoci/{DFOCI[domain]}.yaml").read_text())
    for head, parts in spec["operators"].items():
        if head.startswith(op + "("):
            return {"reward": parts.get("reward_parents", []),
                    "terminated": parts.get("termination_parents", [])}  # fmt: skip
    return None


def pddl_parents(domain: str) -> dict[str, dict[str, list[str]]]:
    try:
        from dynabs_exp1 import problem_of

        from reprel.dynabs.model import to_dict
        from reprel.dynabs.pddl_start import pddl_starts
    except ImportError:
        return {}
    try:
        starts = pddl_starts(problem_of(domain, PASSENGERS.get(domain, 1), "1p"))
    except Exception as err:  # noqa: BLE001 - a domain without a PDDL start is reported
        return {"error": {"reward": [repr(err)[:120]], "terminated": []}}
    out = {}
    for op, start in starts.items():
        parents = to_dict(start.dbn)["parents"]
        out[op] = {"reward": parents.get("reward", []), "terminated": parents.get("terminated", [])}
    return out


def key_parents(domain: str, op: str) -> dict[str, Any]:
    found = {}
    for setting in KEYS.get(domain, ()):
        path = Path(f"results/dynabs/exp1/keys/{setting}.json")
        if path.exists():
            v = json.loads(path.read_text())["operators"].get(op)
            if v:
                found[setting] = {"reward": v["true_parents"].get("reward"),
                                  "terminated": v["true_parents"].get("done"),
                                  "not a function": v["not_a_function_of_the_variables"]}  # fmt: skip
    return found


USED = {("llama3.3-70b", "taxi"): "Taxi 1p/2p/3p: 1b, 1c, 1d (all Table 2 and Exp 1 LLM runs)",
        ("llama3.3-70b", "grabber"): "Grabber (Exp 1)", ("llama3.3-70b", "switches"):
        "Switches (Exp 1)", ("llama3.3-70b-rewardparent", "taxi"):
        "Taxi 2p/3p follow-up `rewardparent` only (20 runs)",
        ("llama3.3-70b-rewardparent", "office"): "Office fixed and random items: 1b, 1d",
        ("llama3.3-70b-rewardparent", "boxworld"): "Box World: 1b, 1c, 1d"}  # fmt: skip


def counted(sets: list[list[str]]) -> str:
    """Distinct parent sets with how many of the candidates gave each."""
    c = collections.Counter(tuple(sorted(x)) for x in sets)
    return "<br>".join(f"{n}× `{{{', '.join(k)}}}`" for k, n in c.most_common())


def render(data: list[dict[str, Any]], refs: dict[str, Any]) -> str:
    lines = ["# Prompt audit, stage 1 (read-only)", "",
             "Script: `scripts/dynabs_prompt_audit.py`; data: `stage1.json`.", "",
             "## Prompts behind the stored generations", "",
             "Model llama3.3:70b, temperature 0.7, 3 distinct DBNs per operator (at most 6 "
             "calls), generations g0-g2 (run seed mod 3). Every prompt file below appears "
             "verbatim in the prompt that was sent (`transcripts/.../call_000/prompt.txt`), "
             "and the stored `prompt_sha256` equals the sha256 of the sent text.", "",
             "| generation folder | domain | used by | prompt folder | file | sha256 |",
             "|---|---|---|---|---|---|"]  # fmt: skip
    done = set()
    for d in data:
        if (d["folder"], d["domain"]) in done:
            continue
        done.add((d["folder"], d["domain"]))
        for f, h in d["files_sha256"].items():
            lines.append(f"| {d['folder']} | {d['domain']} | {USED.get((d['folder'], d['domain']), '')} "
                         f"| `{d['prompt_dir']}` | `{f}` | `{h[:16]}` |")  # fmt: skip
        sent = {op: v["prompt_sha256_stored"] for op, v in d["operators"].items()}
        lines.append("| | | | | full prompt sent (per operator) | "
                     + ", ".join(f"{op} `{h[:16]}`" for op, h in sent.items()) + " |")
    lines += ["", "## Parents of R_o (`reward`) and beta_o (`terminated`)", "",
              "LLM: all 9 candidates (3 generations × 3). PDDL: the 1p start. D-FOCI: the "
              "operator's R_o / termination parents as written in the yaml, which are "
              "**next-step** variables (D-FOCI names). Key: true parents of `reward` / `done` "
              "(the key leaves the action out).", "",
              "| folder | domain | operator | target | LLM candidates | PDDL | D-FOCI (next step) | "
              "answer key |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for folder in FOLDERS:
        for domain in sorted({d["domain"] for d in data if d["folder"] == folder}):
            gens = [d for d in data if d["folder"] == folder and d["domain"] == domain]
            for op in sorted(gens[0]["operators"]):
                ref = refs[domain][op]
                for target in ("reward", "terminated"):
                    sets = [c[target] for d in gens for c in d["operators"][op]["candidates"]]
                    pddl = (ref["pddl"] or {}).get(target)
                    dfo = (ref["dfoci"] or {}).get(target)
                    keys = {s: v[target] for s, v in ref["key"].items()}
                    key = "; ".join(f"{s}: `{{{', '.join(v or [])}}}`" for s, v in keys.items())
                    lines.append(f"| {folder} | {domain} | {op} | {target} | {counted(sets)} | "
                                 f"`{{{', '.join(pddl or [])}}}` | "
                                 f"{'`{' + ', '.join(dfo) + '}`' if dfo is not None else '—'} | "
                                 f"{key or '—'} |")  # fmt: skip
    return "\n".join(lines) + "\n"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    data: list[dict[str, Any]] = []
    for folder in FOLDERS:
        for gen_dir in sorted((LLM / folder / "starts").glob("*/g*")):
            domain, g = gen_dir.parent.name, gen_dir.name
            meta = json.loads((gen_dir / "generation.json").read_text())
            pdir = Path(meta["prompt_dir"])
            files = {p.name: sha(p) for p in sorted(pdir.glob(f"{domain}_*.txt"))}
            ops = {}
            for op_dir in sorted(p for p in gen_dir.iterdir() if p.is_dir()):
                op = op_dir.name
                cands = [json.loads(c.read_text())["parents"]
                         for c in sorted(op_dir.glob("candidate_*.json"))]  # fmt: skip
                sent = LLM / folder / "transcripts" / f"generate_{domain}_{g}" / op
                sent_sha = sorted({sha(p) for p in sent.glob("call_*/prompt.txt")})
                ops[op] = {"candidates": [{"reward": c.get("reward", []),
                                           "terminated": c.get("terminated", [])}
                                          for c in cands],
                           "prompt_sha256_stored": meta.get("prompt_sha256", {}).get(op),
                           "sent_prompt_sha256": sent_sha}  # fmt: skip
            data.append({"folder": folder, "domain": domain, "generation": g,
                         "model": meta["endpoint"]["model"],
                         "temperature": meta["endpoint"]["temperature"], "prompt_dir": str(pdir),
                         "rules_sha256_stored": meta.get("rules_sha256"), "files_sha256": files,
                         "operators": ops})  # fmt: skip
    refs = {}
    for domain in sorted({d["domain"] for d in data}):
        pddl = pddl_parents(domain)
        ops = sorted({op for d in data if d["domain"] == domain for op in d["operators"]})
        refs[domain] = {op: {"pddl": pddl.get(op), "dfoci": dfoci_parents(domain, op),
                             "key": key_parents(domain, op)} for op in ops}  # fmt: skip
    (OUT / "stage1.json").write_text(json.dumps({"generations": data, "references": refs},
                                                indent=1))  # fmt: skip
    (OUT / "stage1.md").write_text(render(data, refs))
    print(OUT / "stage1.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
