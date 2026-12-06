"""Prompt a LLM and build a DBN from its response.

python run_llm_dbn.py prompts/taxi/initial_prompt.txt --out dbn/pickup --png                 # local Ollama
python run_llm_dbn.py prompts/taxi/initial_prompt.txt --backend groq --model llama-3.3-70b-versatile --out dbn/pickup
python run_llm_dbn.py prompts/taxi/initial_prompt.txt --backend openai --model gpt-4o --out dbn/pickup
python run_llm_dbn.py prompts/taxi/initial_prompt.txt --backend gemini --model gemini-2.5-flash --out dbn/pickup
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edges_to_dbn  # noqa: E402

# backend -> (base url, API key env var)
BACKENDS = {
    "ollama": ("http://localhost:11434", None),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
}


def post(url: str, payload: dict, key: str | None, timeout: int) -> dict:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, json.dumps(payload).encode(), headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def supports_temperature(model: str) -> bool:
    """OpenAI reasoning models (o1, o3, o4-mini, gpt-5...) only accept their default temperature."""
    return not re.match(r"(openai/)?(o\d|gpt-5)", model)


def ask(prompt: str, backend: str, model: str, temperature: float, timeout: int,
        no_think: bool = False) -> str:
    base, key_env = BACKENDS[backend]
    if no_think:
        prompt += "\n\n/no_think"  # qwen3 soft switch
    messages = [{"role": "user", "content": prompt}]
    if backend == "ollama":
        payload = {"model": model, "messages": messages, "stream": False,
                   "options": {"temperature": temperature, "num_ctx": 8192}}
        if no_think:
            payload["think"] = False
        out = post(f"{base}/api/chat", payload, None, timeout)
        return out["message"]["content"]
    key = os.environ.get(key_env or "")
    if not key:
        raise SystemExit(f"error: set {key_env}")
    payload = {"model": model, "messages": messages}
    if supports_temperature(model):
        payload["temperature"] = temperature
    out = post(f"{base}/chat/completions", payload, key, timeout)
    return out["choices"][0]["message"]["content"]


def clean(text: str) -> str:
    """Drop <think> blocks and code fences."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"^```\w*\s*$", "", text, flags=re.M)
    return text.strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt")
    ap.add_argument("--out", required=True, help="output path without extension")
    ap.add_argument("--backend", choices=BACKENDS, default="ollama")
    ap.add_argument("--model", default="qwen3")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout", type=int, default=600, help="seconds")
    ap.add_argument("--png", action="store_true", help="also plot the DBN")
    ap.add_argument("--no-think", action="store_true", help="skip reasoning (qwen3)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"asking {args.backend}:{args.model} ...")
    raw = ask(Path(args.prompt).read_text(), args.backend, args.model,
              args.temperature, args.timeout, args.no_think)
    out.with_suffix(".raw.txt").write_text(raw)
    response = out.with_suffix(".response.txt")
    response.write_text(clean(raw))

    dbn_args = [args.prompt, str(response), "--out", str(out)] + (["--png"] if args.png else [])
    return edges_to_dbn.main(dbn_args)


if __name__ == "__main__":
    raise SystemExit(main())
