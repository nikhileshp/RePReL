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
    # ``operator`` is written with its role variables, e.g. ``turn_on(S)``. ``parents`` maps
    # each Next node to the Now nodes that influence it; nodes without parents are left out
    # and everything is sorted so that two equal DBNs give identical files.
    return {
        "operator": f"{nodes.operator}({','.join(nodes.roles)})",
        "parents": {child: sorted(ps) for child, ps in sorted(dbn.parents.items()) if ps},
    }


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, open the run log and call :func:`run`. Returns the exit code."""
    # The module docstring doubles as the help text printed by ``--help``.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    # Name of the operator whose DBN is refined.
    parser.add_argument("--operator", required=True)
    parser.add_argument("--rounds", required=True, help="output folder of this run")
    parser.add_argument("--dbn", default=None, help="starting DBN; default: ask the LLM")
    # How much a counterexample shown to the LLM gives away: nothing beyond the two states
    # ("none"), the atoms in which they differ ("diff"), or also the responsible node ("node").
    parser.add_argument("--hint", default=None, choices=("none", "diff", "node"))
    # Limits on the rounds of feedback and on the counterexamples shown per round. Like
    # ``--hint`` and ``--policy`` they default to the values in the config.
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument("--max-examples", type=int, default=None)
    # What to do with exceptions (see ``build_policy`` in ``common.py``).
    parser.add_argument("--policy", default=None, choices=("never", "always", "dominated"))
    # Who answers the prompts: the configured LLM endpoint, or a person through files.
    parser.add_argument("--reviser", default="endpoint", choices=("endpoint", "file"))
    # Config values changed from the command line, e.g. ``llm.model=NAME``.
    parser.add_argument("--set", nargs="*", default=[], help="dotted overrides key=value")
    args = parser.parse_args(argv)
    # Everything below runs inside a run log: script name first, then each traced function.
    with run_log("llm_refine", args.rounds, argv):
        code = run(args)
        # Record the outcome in the log, so the log alone tells how the run ended.
        note(f"exit code {code}")
        return code


# ``@traced`` writes one log line when ``run`` starts and one when it returns or raises.
@traced
def run(args: argparse.Namespace) -> int:
    """The script's work, given parsed arguments. Returns the process exit code."""
    # All files of this run go under the ``--rounds`` folder.
    out = Path(args.rounds)
    try:
        # Read the YAML config and apply the ``--set`` overrides on top of it.
        cfg = load_config(args.config, parse_overrides(args.set))
        # The simulator and the planner whose operators are the subtasks.
        domain = build_domain(cfg)
        planner = build_planner(cfg)
        # Look the operator up by name; an unknown name raises KeyError (exit code 2 below).
        spec = find_operator(planner, args.operator)
        verifier = build_verifier(cfg, domain, planner)
        # The operator's nodes: the lifted state variables a DBN edge may name.
        nodes = verifier.node_sets[spec.name]
        # Other spellings of node names that are accepted and mapped to the canonical names,
        # because the LLM does not always write a node exactly as it was listed.
        aliases = cfg.abstraction.params.get("aliases")
        # The first prompt: the hand-written rules and operator description of the domain,
        # followed by the list of node names the LLM may use.
        base_prompt = render_prompt(nodes, load_prompt_text(cfg, spec.name))
        # With ``--dbn`` the loop starts from that file; without it ``initial`` is None and
        # the loop sends the first prompt and starts from the DBN in the answer.
        initial = load_dbn(args.dbn, nodes, aliases=aliases) if args.dbn else None
        # The exception policy: the command-line choice wins over the config.
        mode = args.policy or cfg.verification.policy
        policy = build_policy(mode, verifier, cfg)
        hint = args.hint or cfg.llm.hint
        # Save the first prompt on its own, so it can be read without running anything.
        out.mkdir(parents=True, exist_ok=True)
        (out / "first_prompt.txt").write_text(base_prompt)
        # The reviser sends a prompt and returns the answer. It stores every call under
        # ``transcript/`` and replays stored calls, which is what lets a rerun resume.
        reviser = build_reviser(cfg, args.reviser, out / "transcript")
        # Run the loop. Each round: derive the kept set from the DBN, verify it, put up to
        # ``max_examples`` counterexamples in a prompt, and add the edges of the answer to
        # the DBN (edges are never removed). The loop ends when the verifier finds nothing
        # the policy acts on, when ``max_rounds`` is used up, when an answer adds no edge, or
        # when an answer cannot be read twice in a row.
        # ``--max-rounds 0`` is meaningful (verify the starting DBN only), hence the test
        # against None instead of ``or``.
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
        # Manual mode: the prompt file was written and its response file does not exist yet.
        # The message says which file to fill in; rerunning the same command continues.
        print(str(pending), file=sys.stderr)
        return 3
    # RuntimeError covers a failed LLM call and a missing API-key variable.
    except (ValueError, KeyError, FileNotFoundError, RuntimeError) as exc:
        # Bad input (config, operator name, DBN file, prompt text): exit code 2, no traceback.
        print(f"llm_refine failed: {exc}", file=sys.stderr)
        return 2
    # One folder per round with everything that round saw and produced.
    for r in result.rounds:
        folder = out / f"round_{r.index:03d}"
        folder.mkdir(exist_ok=True)
        # The DBN tested in this round and what the verifier reported about it.
        (folder / "dbn.json").write_text(json.dumps(dbn_to_dict(r.dbn), indent=2))
        (folder / "report.json").write_text(json.dumps(r.report.to_dict(), indent=2))
        # The texts exchanged with the LLM. A round without a call (for example the last
        # one, where the verifier was satisfied) has an empty prompt and writes neither file.
        if r.prompt:
            (folder / "prompt.txt").write_text(r.prompt)
            (folder / "response.txt").write_text(r.response)
    # The DBN the run ended with, in the format ``--dbn`` and the ``reprel_dbn`` condition read.
    (out / "final_dbn.json").write_text(json.dumps(dbn_to_dict(result.final), indent=2))
    # The machine-readable record: the settings of the run (including which LLM answered and
    # where the DBN started from) and the full result with its cost.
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
    # One summary line: how the run ended, the final kept set, and the cost in LLM calls,
    # verifier calls and simulator steps (the quantities compared with the baseline loop).
    print(
        f"{spec.name}: {result.status} after {len(result.rounds)} round(s); kept "
        f"{sorted(result.final.kept())}; LLM calls {result.llm_calls}; verifier calls "
        f"{result.counters.verifier_calls}; simulator steps {result.counters.simulator_steps}"
    )
    # Success means the verifier was satisfied; every other ending is exit code 1.
    return 0 if result.status == "passed" else 1


# Run the command when the file is executed as ``python -m reprel.scripts.llm_refine``.
if __name__ == "__main__":
    raise SystemExit(main())
