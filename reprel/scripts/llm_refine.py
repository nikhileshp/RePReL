"""Refine one operator's DBN with an LLM that is shown the verifier's counterexamples.

    python -m reprel.scripts.llm_refine --config CFG --operator NAME --rounds DIR
        [--dbn PATH] [--hint none|diff|node] [--max-rounds N] [--max-examples N]
        [--policy never|always|dominated] [--reviser endpoint|file] [--set key=value ...]

Without ``--dbn`` the first prompt is sent and the answer is the starting DBN. The LLM is the
endpoint of the config's ``llm`` block, or, with ``--reviser file``, a person: the prompt is
written to ``DIR/transcript/call_<n>/prompt.txt`` and the run stops until the answer is in
``response.txt`` beside it. Every call is stored and replayed, so the same command resumes.

Writes ``DIR/first_prompt.txt``, one folder per round (prompt, response, DBN, report),
``DIR/final_dbn.json`` and ``DIR/llm_refine.json``. Exit code 0 when no violation is left,
1 when the run ended otherwise, 2 on an invalid config, 3 while a manual response is pending.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from reprel.abstraction import DBN, load_dbn
from reprel.config import load_config, parse_overrides
from reprel.logging.runlog import note, run_log, traced
from reprel.verification.feedback import render_prompt
from reprel.verification.llm_refine import llm_refine
from reprel.verification.reviser import ResponsePending

from .common import (
    build_domain,
    build_planner,
    build_policy,
    build_reviser,
    build_verifier,
    find_operator,
    load_prompt_text,
)


def dbn_to_dict(dbn: DBN) -> dict[str, Any]:
    """A DBN in the form :func:`reprel.abstraction.load_dbn` reads."""
    nodes = dbn.nodes
    return {
        "operator": f"{nodes.operator}({','.join(nodes.roles)})",
        "parents": {child: sorted(ps) for child, ps in sorted(dbn.parents.items()) if ps},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--operator", required=True)
    parser.add_argument("--rounds", required=True, help="output folder of this run")
    parser.add_argument("--dbn", default=None, help="starting DBN; default: ask the LLM")
    parser.add_argument("--hint", default=None, choices=("none", "diff", "node"))
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--policy", default=None, choices=("never", "always", "dominated"))
    parser.add_argument("--reviser", default="endpoint", choices=("endpoint", "file"))
    parser.add_argument("--set", nargs="*", default=[], help="dotted overrides key=value")
    args = parser.parse_args(argv)
    # Everything below runs inside a run log: script name first, then each traced function.
    with run_log("llm_refine", args.rounds, argv):
        code = run(args)
        note(f"exit code {code}")
        return code


@traced
def run(args: argparse.Namespace) -> int:
    """The script's work, given parsed arguments. Returns the process exit code."""
    out = Path(args.rounds)
    try:
        cfg = load_config(args.config, parse_overrides(args.set))
        domain = build_domain(cfg)
        planner = build_planner(cfg)
        spec = find_operator(planner, args.operator)
        verifier = build_verifier(cfg, domain, planner)
        nodes = verifier.node_sets[spec.name]
        aliases = cfg.abstraction.params.get("aliases")
        base_prompt = render_prompt(nodes, load_prompt_text(cfg, spec.name))
        initial = load_dbn(args.dbn, nodes, aliases=aliases) if args.dbn else None
        mode = args.policy or cfg.verification.policy
        policy = build_policy(mode, verifier, cfg)
        hint = args.hint or cfg.llm.hint
        out.mkdir(parents=True, exist_ok=True)
        (out / "first_prompt.txt").write_text(base_prompt)
        reviser = build_reviser(cfg, args.reviser, out / "transcript")
        result = llm_refine(
            verifier,
            spec,
            initial,
            reviser,
            base_prompt=base_prompt,
            hint=hint,
            max_rounds=cfg.llm.max_rounds if args.max_rounds is None else args.max_rounds,
            max_examples=args.max_examples or cfg.llm.max_examples,
            policy=policy,
            other_names=cfg.abstraction.params.get("other_names", "kept"),
            max_depth=cfg.abstraction.params.get("max_depth"),
            aliases=aliases,
        )
    except ResponsePending as pending:
        print(str(pending), file=sys.stderr)
        return 3
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"llm_refine failed: {exc}", file=sys.stderr)
        return 2
    for r in result.rounds:
        folder = out / f"round_{r.index:03d}"
        folder.mkdir(exist_ok=True)
        (folder / "dbn.json").write_text(json.dumps(dbn_to_dict(r.dbn), indent=2))
        (folder / "report.json").write_text(json.dumps(r.report.to_dict(), indent=2))
        if r.prompt:
            (folder / "prompt.txt").write_text(r.prompt)
            (folder / "response.txt").write_text(r.response)
    (out / "final_dbn.json").write_text(json.dumps(dbn_to_dict(result.final), indent=2))
    payload = {
        "config": cfg.to_dict(),
        "operator": spec.name,
        "hint": hint,
        "policy": mode,
        "reviser": args.reviser,
        "model": cfg.llm.model,
        "started_from": args.dbn or "first prompt",
        "result": result.to_dict(),
    }
    (out / "llm_refine.json").write_text(json.dumps(payload, indent=2))
    print(
        f"{spec.name}: {result.status} after {len(result.rounds)} round(s); kept "
        f"{sorted(result.final.kept())}; LLM calls {result.llm_calls}; verifier calls "
        f"{result.counters.verifier_calls}; simulator steps {result.counters.simulator_steps}"
    )
    return 0 if result.status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
