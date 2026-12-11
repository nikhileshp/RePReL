"""Job lists of the prompt runs (plan/2026-12-10-online-k64-prompts.md), from the k64 main batch.

Each Ours (LLM start) command of ``results/dynabs/online_k<k>/jobs.txt`` with ``--starts`` and
``--out`` replaced (everything else identical):
- ablation: N in {25K, 100K}; Taxi 2p/3p with reward-parent (``llm/llama3.3-70b-rewardparent``),
  Office and Box World with v1 (``llm/llama3.3-70b``) -> ``jobs_ablation.txt`` (80);
- v2: every setting and N, ``llm/llama3.3-70b-v2`` with ``--generation-rule index`` (seed 3000+k
  uses g<k>) -> ``jobs_v2.txt`` (160).
Out: ``results/dynabs/online_k64_prompts/<prompt>/steps_<N>``, in the main list's order.

Usage:
    uv run python scripts/dynabs_online_k_prompt_jobs.py [--k 64]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

LLM = "results/dynabs/exp1/llm"
FOLDER = {"v1": f"{LLM}/llama3.3-70b", "reward-parent": f"{LLM}/llama3.3-70b-rewardparent",
          "v2": f"{LLM}/llama3.3-70b-v2"}  # fmt: skip


def command(base: str, prompt: str, n: int, root: Path, extra: str = "") -> str:
    """``base`` with the prompt's generation folder and its own output folder."""
    cmd = re.sub(r"--starts \S+", f"--starts {FOLDER[prompt]}", base)
    return f"{cmd}{extra} --out {root}/{prompt}/steps_{n}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--k", type=int, default=64)
    args = parser.parse_args(argv)
    src = Path(f"results/dynabs/online_k{args.k}/jobs.txt").read_text().splitlines()
    root = Path(f"results/dynabs/online_k{args.k}_prompts")
    ours = [j for j in src if "--condition 1d" in j and "--refine off" not in j]
    ablation, v2 = [], []
    for job in ours:
        domain = re.search(r"--domain (\S+)", job).group(1)  # type: ignore[union-attr]
        n = int(re.search(r"--steps-per-round (\d+)", job).group(1))  # type: ignore[union-attr]
        base = re.sub(r" --out \S+", "", job)
        v2.append(command(base, "v2", n, root, " --generation-rule index"))
        if n in (25_000, 100_000):
            ablation.append(command(base, "reward-parent" if domain == "taxi" else "v1", n, root))
    root.mkdir(parents=True, exist_ok=True)
    (root / "jobs_ablation.txt").write_text("\n".join(ablation) + "\n")
    (root / "jobs_v2.txt").write_text("\n".join(v2) + "\n")
    print(f"{len(ablation)} ablation, {len(v2)} v2 jobs -> {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
