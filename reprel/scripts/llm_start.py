"""One generation of the LLM's starting DBNs of one domain (old Experiment 1: 1b, 1c, 1d).

There are three independent generations per domain (``--generation 0|1|2``); a run with
seed s starts from generation s mod 3. Each generation has its own transcript folder, so
its calls are new samples and not replays of another generation.

The prompt text is that of ``reprel/llm_start/generate/prompts/exp1`` (the rules give the intrinsic subtask
reward; see the README there).

For every operator the same prompt is sent until three different DBNs have come back or
six calls were made, whichever is first (``LLMGenerator``). Every call goes through
``TranscriptReviser``: prompt and answer are stored, and a second run of this script
replays them without calling the endpoint.

The key is read from the environment variable named by ``--api-key-env``; only the name
of that variable is stored, never the key.

``--slip-prob`` and ``--fickle-prob`` (Taxi) generate for the Fickle Taxi: the problem's
variables then include ``dest-fixed(P)``, so the prompt's node list offers it and the answer
is read against it. Use them with ``--prompt-dir reprel/llm_start/generate/prompts/exp1_fickle`` and an output
folder of its own; both values are recorded in ``generation.json`` (``taxi_noise``).

With ``--show`` nothing is called: the endpoint settings and every prompt are written to
``<out>/starts/<domain>/prompts/`` and the script ends.

Usage:
    PYTHONHASHSEED=0 uv run python -m reprel.scripts.llm_start --domain taxi --show
    PYTHONHASHSEED=0 uv run python -m reprel.scripts.llm_start --domain taxi \
        --generation 0 --base-url URL --model NAME --api-key-env VARIABLE \
        [--temperature 0.7] [--out results/archive/dynabs/exp1]

Writes ``<out>/starts/<domain>/g<g>/<operator>/candidate_<i>.json`` (the form ``load_dbn``
reads), ``<out>/starts/<domain>/g<g>/generation.json`` (endpoint without key, calls,
duplicates, unreadable answers, hashes of the prompts) and the transcripts under
``<out>/transcripts/generate_<domain>_g<g>/<operator>/``.

A generation is written once and never rewritten or deleted. When its ``generation.json``
exists, the script checks that the endpoint and the prompts asked for are the stored ones
(it stops if not) and ends without a call. A run that stopped half-way has no
``generation.json``; running it again replays the stored calls and goes on from there.
Exit code 1 when an operator got no readable DBN at all.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from reprel.abstraction.nodes import build_node_sets
from reprel.llm_start.answer import READER
from reprel.llm_start.claude import ANTHROPIC_URL, EFFORT, NOT_SENT, ClaudeEndpoint, is_claude
from reprel.llm_start.endpoint import (
    SEED_SCHEME,
    MeasuredEndpoint,
    MeasuredTranscript,
    call_seed,
)
from reprel.llm_start.generator import LLMGenerator
from reprel.llm_start.model import to_dict
from reprel.llm_start.prompt import load_prompts
from reprel.llm_start.reviser import (
    EndpointConfig,
    RecordedReviser,
    Reviser,
    TranscriptReviser,
)
from reprel.logging.runlog import _git_hash, note, run_log, traced
from reprel.problems import DOMAINS, PROMPT_DIR, make_problem

EXP1_PROMPT_DIR = PROMPT_DIR
# Sampling temperature and most calls per operator (old ``dynabs.Settings`` defaults).
GENERATE_TEMPERATURE = 0.7
MAX_GENERATE_CALLS = 6


class _WithPrompts:
    """A problem with its node sets and the prompt text of one folder."""

    def __init__(self, problem: Any, prompt_dir: Path) -> None:
        self.problem = problem
        self.operators = problem.operators
        self._prompts = load_prompts(prompt_dir, problem.name, problem.operators)

    def node_sets(self) -> Any:
        return build_node_sets(self.problem.domain, self.problem.planner.operator_specs)

    def prompts(self) -> Any:
        return self._prompts

# Candidates asked for per operator.
K = 3
# Independent generations per domain (0-9). A run with seed s uses generation s mod 3 (the
# default, generations 0-2) or, with ``--generation-rule index``, generation s - 3000.
GENERATIONS = 10
# Retries of a call after an unreadable answer, before the call counts as failed.
MAX_RETRIES = 2


def sha256(text: str) -> str:
    """Hash of a text, to notice later that a prompt or a file has changed."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def start_folder(out: Path, domain: str, generation: int) -> Path:
    """Folder of one generation's starting DBNs."""
    return out / "starts" / domain / f"g{generation}"


def endpoint_of(args: argparse.Namespace, temperature: float) -> EndpointConfig:
    """The endpoint settings of the command line (the key's variable name, not the key)."""
    return EndpointConfig(
        base_url=args.base_url,
        model=args.model,
        api_key_env=args.api_key_env,
        temperature=temperature,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout,
    )


def endpoint_client(endpoint: EndpointConfig) -> Any:
    """The client of one endpoint: Claude through the Anthropic SDK, else the HTTP one."""
    return ClaudeEndpoint(endpoint) if is_claude(endpoint.model) else MeasuredEndpoint(endpoint)


# Settings of a Claude model that are not part of the endpoint, recorded as the "server".
CLAUDE_SERVER = {"provider": "anthropic", "thinking": "adaptive", "effort": EFFORT,
                 "temperature": NOT_SENT, "seed": "not sent"}  # fmt: skip


@traced
def problem_with_prompts(
    domain: str, prompt_dir: Path, slip_prob: float = 0.0, fickle_prob: float = 0.0
) -> Any:
    """The domain's problem with the prompt text of ``prompt_dir``; ``slip_prob`` and
    ``fickle_prob`` make Taxi the Fickle Taxi."""
    return _WithPrompts(make_problem(domain, 1, slip_prob, fickle_prob), prompt_dir)


@traced
def show(domain: str, folder: Path, endpoint: EndpointConfig | None,
         prompt_dir: Path = EXP1_PROMPT_DIR, slip_prob: float = 0.0,
         fickle_prob: float = 0.0) -> None:  # fmt: skip
    """Write every prompt of the domain, and the endpoint settings, without any call."""
    problem = problem_with_prompts(domain, prompt_dir, slip_prob, fickle_prob)
    generator = LLMGenerator(RecordedReviser([]), problem.node_sets(), problem.prompts())
    prompts = folder / "prompts"
    prompts.mkdir(parents=True, exist_ok=True)
    for operator in problem.operators:
        (prompts / f"{operator}.txt").write_text(generator.prompt(operator), encoding="utf-8")
    described = dataclasses.asdict(endpoint) if endpoint else None
    (prompts / "endpoint.json").write_text(json.dumps(described, indent=1))
    note(f"wrote {len(problem.operators)} prompt(s) to {prompts}; no call was made")


@traced
def generate(
    domain: str,
    out: Path,
    endpoint: EndpointConfig,
    max_calls: int,
    generation: int,
    inner: Reviser | None = None,
    server: dict[str, Any] | None = None,
    prompt_dir: Path = EXP1_PROMPT_DIR,
    slip_prob: float = 0.0,
    fickle_prob: float = 0.0,
) -> tuple[Path, bool]:
    """Sample one generation of starting DBNs of every operator and store them.

    ``inner`` makes the calls; without it the endpoint is called (a test passes a scripted
    reviser). ``server`` holds settings of the model server that the endpoint does not
    send (the context length); they are recorded and checked like the endpoint.
    ``slip_prob`` and ``fickle_prob`` make Taxi the Fickle Taxi (recorded as
    ``taxi_noise``; a change also changes the prompts' hashes, which are checked). Returns
    the path of ``generation.json`` and whether every operator got at least one DBN.
    """
    if endpoint.temperature <= 0:
        # At temperature 0 the generations (and the calls of one) would be the same sample.
        raise ValueError("the sampling temperature must be above 0")
    problem = problem_with_prompts(domain, prompt_dir, slip_prob, fickle_prob)
    prompts = problem.prompts()
    folder = start_folder(out, domain, generation)
    record: dict[str, Any] = {
        "domain": domain, "generation": generation, "git_hash": _git_hash(), "k": K,
        "max_calls": max_calls, "endpoint": dataclasses.asdict(endpoint),
        "server": dict(server or {}),
        "reader": READER, "max_retries": MAX_RETRIES, "seed_scheme": SEED_SCHEME,
        "prompt_dir": str(prompt_dir),
        "taxi_noise": {"slip_prob": slip_prob, "fickle_prob": fickle_prob},
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "rules_sha256": sha256(next(iter(prompts.values())).rules),
        "prompt_sha256": {}, "operators": {},
    }  # fmt: skip
    # The prompts as they would be sent now, hashed before anything is called.
    asking = LLMGenerator(RecordedReviser([]), problem.node_sets(), prompts)
    record["prompt_sha256"] = {op: sha256(asking.prompt(op)) for op in problem.operators}
    path = folder / "generation.json"
    if path.exists():
        # Written once: runs may have used it, and their records carry its hash.
        stored = json.loads(path.read_text())
        for name in ("endpoint", "server", "reader", "max_retries", "seed_scheme", "rules_sha256",
                     "prompt_sha256", "max_calls"):  # fmt: skip
            if stored.get(name, {}) != record[name]:
                raise RuntimeError(
                    f"{path} was written with another {name}; keep it and use another "
                    "generation number or output folder"
                )
        note(f"{path} exists and matches; nothing was called or written")
        return path, all(found["distinct"] for found in stored["operators"].values())
    transcripts = out / "transcripts" / f"generate_{domain}_g{generation}"
    for operator in problem.operators:
        # Candidate files without the calls that gave them: stop before any new call.
        orphans = list((folder / operator).glob("candidate_*.json"))
        if orphans and not list((transcripts / operator).glob("call_*/response.txt")):
            raise RuntimeError(
                f"{folder / operator} holds candidate files but {transcripts / operator} "
                "has no stored call; keep them and use another generation number"
            )
    complete = True
    for operator in problem.operators:
        # One transcript folder per generation and operator: a rerun finds the same call
        # numbers, and another generation never replays these answers.
        # ``MeasuredEndpoint`` keeps the reasoning and each call's time and tokens, and
        # ``MeasuredTranscript`` stores that record beside the call.
        # Each call is seeded from (model, domain, generation, operator, call number).
        def seed_of(call: int, operator: str = operator) -> int:
            return call_seed(endpoint.model, domain, generation, operator, call)

        reviser = MeasuredTranscript(
            TranscriptReviser(
                transcripts / operator,
                inner if inner is not None else endpoint_client(endpoint),
            ),
            seed_of,
        )
        generator = LLMGenerator(
            reviser, problem.node_sets(), prompts, max_calls=max_calls, max_retries=MAX_RETRIES
        )
        found = generator.propose(operator, K)
        texts = [json.dumps(to_dict(dbn), indent=1) for dbn in found]
        (folder / operator).mkdir(parents=True, exist_ok=True)
        stored = sorted((folder / operator).glob("candidate_*.json"))
        if stored and [p.read_text() for p in stored] != texts:
            # Never overwrite or delete starting DBNs that runs may already have used.
            raise RuntimeError(
                f"{folder / operator} already holds other candidate files; keep them and "
                "use another generation number or output folder"
            )
        for i, text in enumerate(texts):
            (folder / operator / f"candidate_{i}.json").write_text(text)
        if not found:
            complete = False
            note(f"generation {generation}: no readable DBN for {operator}")
        record["operators"][operator] = {
            "distinct": len(found),
            "calls": generator.calls[operator],
            "llm_calls_with_retries": reviser.calls,
            "replayed_from_disk": reviser.replayed,
            "duplicates": [list(d) for d in generator.duplicates],
            # Answers not in the required format, the retries they caused, and the calls
            # that stayed unreadable after the last retry (these gave no DBN).
            "unreadable": [list(u) for u in generator.unreadable],
            "retries": generator.retries.get(operator, 0),
            "failures": [list(f) for f in generator.failures],
            # One entry per answer: readable or not, time and tokens (``call_record``).
            "attempts": generator.attempts,
        }
    path.write_text(json.dumps(record, indent=1))
    return path, complete


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--domain", choices=DOMAINS, required=True)
    parser.add_argument("--generation", type=int, choices=range(GENERATIONS), default=None)
    # The URL is stored with the results: it must not carry a key (keys go in the variable).
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--temperature", type=float, default=GENERATE_TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds per call")
    parser.add_argument(
        "--context-length", type=int, default=None,
        help="the server's context length (recorded; set it on the server, e.g. "
        "OLLAMA_CONTEXT_LENGTH)",
    )  # fmt: skip
    parser.add_argument("--max-calls", type=int, default=MAX_GENERATE_CALLS)
    parser.add_argument("--show", action="store_true", help="write the prompts, call nothing")
    parser.add_argument("--prompt-dir", default=str(EXP1_PROMPT_DIR),
                        help="folder of the prompt text (default: reprel/llm_start/generate/prompts/exp1)")
    parser.add_argument("--out", default="results/archive/dynabs/exp1")
    parser.add_argument("--slip-prob", type=float, default=0.0,
                        help="Taxi: probability a move slips sideways (Fickle Taxi: 0.2)")
    parser.add_argument("--fickle-prob", type=float, default=0.0,
                        help="Taxi: probability a passenger changes destination (Fickle: 0.3)")
    args = parser.parse_args(argv)
    out = Path(args.out)
    with run_log("llm_start", out, sys.argv[1:] if argv is None else argv):
        claude = is_claude(args.model)
        if claude and not args.base_url:
            args.base_url = ANTHROPIC_URL
        named = bool(args.base_url and args.model)
        endpoint = endpoint_of(args, args.temperature) if named else None
        if args.show:
            show(args.domain, out / "starts" / args.domain, endpoint, Path(args.prompt_dir),
                 args.slip_prob, args.fickle_prob)
            return 0
        if endpoint is None or args.generation is None:
            parser.error("--base-url, --model and --generation are needed for a real call")
        if args.context_length is None and not claude:
            # The server's context length is part of the model's settings and is recorded.
            parser.error("--context-length is needed for a real call (the server's setting)")
        path, complete = generate(
            args.domain, out, endpoint, args.max_calls, args.generation,
            server=CLAUDE_SERVER if claude
            else {"context_length": args.context_length} if args.context_length else None,
            prompt_dir=Path(args.prompt_dir), slip_prob=args.slip_prob,
            fickle_prob=args.fickle_prob,
        )  # fmt: skip
        note(f"wrote {path}")
        # An operator without any DBN is a result to report, and no run can start from it.
        return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
