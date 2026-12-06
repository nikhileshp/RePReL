"""Time one real DBN-generation call per model, outside the experiment (nothing stored in the repo).

Sends the exact prompt dynabs_exp1_generate.py would send for one operator, with the
experiment's settings (temperature 0.7, max_tokens 2000) but a long client timeout, so the
true latency is seen. A model is loaded only if MemAvailable covers its estimated need plus
a margin; otherwise it is skipped. Each model is unloaded before the next.

Usage (from the repo root):
    PYTHONPATH=scripts uv run python ~/.local/ollama/probe/probe_models.py \
        --base-url http://127.0.0.2:11434/v1 MODEL...
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

from dynabs_problems import llm_problem, make_problem

from reprel.abstraction.dbn import DBNError, parse_edges
from reprel.dynabs.generate import LLMGenerator
from reprel.dynabs.model import restrict
from reprel.verification.reviser import RecordedReviser

# Weights + KV cache at an 8k context + compute buffers, GB (from the earlier load logs).
NEED_GB = {"qwen3:30b": 22, "llama3.3:70b": 48, "gpt-oss:120b": 67}  # at a 16k context
GUARD_GB = 10  # guard.sh kills the runner below this
MARGIN_GB = 6


def avail_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    raise RuntimeError("no MemAvailable")


def post(url: str, body: dict, timeout: float) -> tuple[dict, float]:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
        payload = json.loads(r.read().decode())
    return payload, time.monotonic() - t0


def report(line: dict, out: Path) -> None:
    print(json.dumps(line), flush=True)
    with (out / "results.jsonl").open("a") as f:
        f.write(json.dumps(line) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--domain", default="taxi")
    ap.add_argument("--operator", default="pickup")
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--out", type=Path, default=Path.home() / ".local/ollama/probe/out")
    args = ap.parse_args()
    problem = llm_problem(make_problem(args.domain))
    gen = LLMGenerator(RecordedReviser([]), problem.node_sets(), problem.prompts())
    prompt = gen.prompt(args.operator)
    nodes = restrict(problem.node_sets()[args.operator])
    root = args.base_url.rstrip("/")
    native = root.removesuffix("/v1")
    args.out.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        need = NEED_GB.get(model, 999)
        free = avail_gb()
        if free < need + GUARD_GB + MARGIN_GB:
            report({"model": model, "skipped": f"MemAvailable {free:.0f} GB < need {need} "
                    f"+ guard {GUARD_GB} + margin {MARGIN_GB}"}, args.out)
            continue
        try:
            _, load_s = post(f"{native}/api/generate", {"model": model}, 900)
            payload, call_s = post(
                f"{root}/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": prompt}],
                 "temperature": 0.7, "max_tokens": args.max_tokens},
                args.timeout,
            )
        except Exception as exc:  # noqa: BLE001 - report any failure and go on
            report({"model": model, "error": f"{type(exc).__name__}: {exc}"}, args.out)
            continue
        finally:
            low = avail_gb()
        choice = payload["choices"][0]
        content = choice["message"].get("content") or ""
        reasoning = choice["message"].get("reasoning") or ""
        usage = payload.get("usage", {})
        try:
            dbn = parse_edges(content, nodes, aliases=None)
            parsed = f"ok, {sum(len(p) for p in dbn.parents.values())} edges"
        except DBNError as exc:
            parsed = f"FAILED: {exc}"
        (args.out / f"{model.replace(':', '_')}.json").write_text(json.dumps(payload, indent=1))
        report({
            "model": model, "load_s": round(load_s, 1), "call_s": round(call_s, 1),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "tok_per_s": round((usage.get("completion_tokens") or 0) / call_s, 1),
            "finish_reason": choice.get("finish_reason"),
            "content_chars": len(content), "reasoning_chars": len(reasoning),
            "max_tokens": args.max_tokens, "within_120s": call_s <= 120, "parse": parsed,
            "mem_avail_before_gb": round(free), "mem_avail_after_gb": round(low),
        }, args.out)
        post(f"{native}/api/generate", {"model": model, "keep_alive": 0}, 300)
        time.sleep(5)


if __name__ == "__main__":
    main()
