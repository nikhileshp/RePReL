"""The LLM conditions of Experiment 1: prompt copies, generations, tie-break set-up.

No test calls an endpoint: every LLM answer is scripted (``RecordedReviser``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

# The experiment scripts are not a package; they import each other by bare name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import dynabs_exp1 as exp1  # noqa: E402
import dynabs_exp1_analyse as analyse  # noqa: E402
import dynabs_exp1_generate as gen  # noqa: E402
from dynabs_problems import (  # noqa: E402
    DOMAINS,
    EXP1_PROMPT_DIR,
    PROMPT_DIR,
    llm_problem,
    make_problem,
)

from reprel.dynabs.endpoint import call_seed  # noqa: E402
from reprel.dynabs.settings import Settings  # noqa: E402
from reprel.verification.reviser import EndpointConfig, RecordedReviser  # noqa: E402

ENDPOINT = EndpointConfig(base_url="http://none", model="scripted", temperature=0.7)
# Settings of the model server that the endpoint does not carry.
SERVER = {"context_length": 24576}
# Three answers for ``turn_on`` of Switches: two different DBNs and a repeat of the first.
WEAK = "EDGES\nNow on(S) -> Next on(S)\nNow action -> Next on(S)\n\nRATIONALES\nnone\n"
WIDE = WEAK.replace("\n\nRATIONALES", "\nNow locked(S) -> Next on(S)\n\nRATIONALES")
OTHER = WEAK.replace("\n\nRATIONALES", "\nNow dusty(S) -> Next dusty(S)\n\nRATIONALES")


def test_prompt_copies_differ_in_the_reward_line_only() -> None:
    # Office World and Box World have no prompt text yet (it comes with their 1b runs).
    for domain in [d for d in DOMAINS if d not in ("office", "boxworld")]:
        problem = make_problem(domain)
        # The file conditions and earlier experiments keep their prompt folder.
        assert problem.prompt_dir == PROMPT_DIR
        assert llm_problem(problem).prompt_dir == EXP1_PROMPT_DIR
        for operator in problem.operators:
            for part in (operator, "predicates"):
                name = f"{domain}_{part}.txt"
                assert (EXP1_PROMPT_DIR / name).read_text() == (PROMPT_DIR / name).read_text()
        old = (PROMPT_DIR / f"{domain}_rules.txt").read_text().split("\n")
        new = (EXP1_PROMPT_DIR / f"{domain}_rules.txt").read_text().split("\n")
        changed = [(a, b) for a, b in zip(old, new, strict=True) if a != b]
        assert len(changed) == 1
        before, after = changed[0]
        assert before.startswith("Rewards:")
        assert after.startswith("Rewards:") and "pays" not in after and "further" not in after


def test_generations_are_separate_and_a_rerun_replays(tmp_path: Path) -> None:
    first = RecordedReviser([WEAK, WEAK, WIDE, OTHER])
    path, complete = gen.generate("switches", tmp_path, ENDPOINT, 6, 0, inner=first, server=SERVER)
    record = json.loads(path.read_text())
    assert complete and record["generation"] == 0 and record["prompt_dir"] == str(EXP1_PROMPT_DIR)
    # The model's settings: max tokens and timeout with the endpoint, context with the server.
    assert record["server"] == SERVER and record["endpoint"]["timeout_s"] == 120.0
    # How answers are read is part of the record and of the rerun check.
    assert record["reader"] == "strict-v1" and record["max_retries"] == 2
    # Every call is seeded from (model, domain, generation, operator, transcript call).
    assert "seed" in record["seed_scheme"]
    assert [a["seed"] for a in record["operators"]["turn_on"]["attempts"]] == [
        call_seed("scripted", "switches", 0, "turn_on", call) for call in range(4)
    ]
    assert record["endpoint"]["max_tokens"] == 2000
    found = record["operators"]["turn_on"]
    # Three distinct DBNs after four calls; the second call repeated the first.
    assert (found["distinct"], found["calls"], found["duplicates"]) == (3, 4, [["turn_on", 1, 0]])
    assert found["retries"] == 0 and found["failures"] == [] and found["unreadable"] == []
    assert [a["readable"] for a in found["attempts"]] == [True] * 4
    folder = tmp_path / "starts" / "switches" / "g0" / "turn_on"
    assert len(list(folder.glob("candidate_*.json"))) == 3
    assert set(record["prompt_sha256"]) == {"turn_on"} and len(record["rules_sha256"]) == 64
    # Another generation has its own transcript: its calls are new, not replays.
    second = RecordedReviser([WIDE, OTHER, WEAK])
    other, _ = gen.generate("switches", tmp_path, ENDPOINT, 6, 1, inner=second)
    assert json.loads(other.read_text())["operators"]["turn_on"]["replayed_from_disk"] == 0
    assert len(second.prompts) == 3
    assert (tmp_path / "transcripts" / "generate_switches_g1" / "turn_on" / "call_000").is_dir()
    # A rerun of generation 0 calls nothing and leaves its record as it was, byte for byte.
    before = path.read_bytes()
    again, done = gen.generate(
        "switches", tmp_path, ENDPOINT, 6, 0, inner=RecordedReviser([]), server=SERVER
    )
    assert again == path and done and path.read_bytes() == before
    # Asked with another context length, the stored generation is refused too.
    with pytest.raises(RuntimeError, match="another server"):
        gen.generate("switches", tmp_path, ENDPOINT, 6, 0, inner=RecordedReviser([]))
    # Asked with another model, the stored generation is refused, not rewritten.
    other_model = EndpointConfig(base_url="http://none", model="another", temperature=0.7)
    with pytest.raises(RuntimeError, match="another endpoint"):
        gen.generate("switches", tmp_path, other_model, 6, 0, inner=RecordedReviser([]))
    assert path.read_bytes() == before


def test_generation_refuses_other_files_and_reports_no_dbn(tmp_path: Path) -> None:
    # Candidate files without the calls that gave them are kept, and the script stops.
    folder = tmp_path / "starts" / "switches" / "g2" / "turn_on"
    folder.mkdir(parents=True)
    (folder / "candidate_0.json").write_text("{}")
    scripted = RecordedReviser([WEAK] * 6)
    with pytest.raises(RuntimeError, match="has no stored call"):
        gen.generate("switches", tmp_path, ENDPOINT, 6, 2, inner=scripted)
    # Stopped before any call, and the file is as it was.
    assert not scripted.prompts and (folder / "candidate_0.json").read_text() == "{}"
    # Answers that cannot be read (each call with two retries): no DBN, and that is reported.
    silent = RecordedReviser(["no edges here"] * 6)
    path, complete = gen.generate("switches", tmp_path / "b", ENDPOINT, 2, 0, inner=silent)
    record = json.loads(path.read_text())["operators"]["turn_on"]
    assert not complete and record["distinct"] == 0 and len(record["failures"]) == 2
    assert len(record["unreadable"]) == 6 and record["retries"] == 4
    # Temperature 0 would make every call the same sample.
    cold = EndpointConfig(base_url="http://none", model="scripted", temperature=0.0)
    with pytest.raises(ValueError, match="above 0"):
        gen.generate("switches", tmp_path / "c", cold, 6, 0, inner=RecordedReviser([]))


def test_a_seed_reads_its_own_generation(tmp_path: Path) -> None:
    assert [exp1.generation_of(s) for s in range(3000, 3006)] == [0, 1, 2, 0, 1, 2]
    gen.generate("switches", tmp_path, ENDPOINT, 6, 1, inner=RecordedReviser([WEAK, WIDE, OTHER]))
    problem = make_problem("switches")
    assert len(exp1.llm_starting(problem, tmp_path, 1)["turn_on"]) == 3
    assert len(exp1.starting(problem, "", "1b", tmp_path, 3001)["turn_on"]) == 3
    with pytest.raises(FileNotFoundError, match="--generation 0"):
        exp1.starting(problem, "", "1b", tmp_path, 3000)
    # Candidate files of a generation that never finished (no record) are not used.
    half = tmp_path / "starts" / "switches" / "g2" / "turn_on"
    half.mkdir(parents=True)
    (half / "candidate_0.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="generation.json is missing"):
        exp1.starting(problem, "", "1d", tmp_path, 3002)


def test_tie_breaker_uses_the_rules_and_the_generation_it_was_recorded_with(
    tmp_path: Path,
) -> None:
    path, _ = gen.generate(
        "switches", tmp_path, ENDPOINT, 6, 0, inner=RecordedReviser([WEAK, WIDE, OTHER])
    )
    problem = make_problem("switches")
    scripted = RecordedReviser(["PICK: locked(S)"])
    breaker = exp1.tie_breaker_of(problem, tmp_path, "run", Settings(), 0, inner=scripted)
    assert "The environment gives no other reward" in breaker.rules
    mark = json.loads((tmp_path / "transcripts" / "run" / "start.json").read_text())
    assert mark["generation"] == 0
    # The generation file changes (starting DBNs made anew): the old transcript is refused.
    record = json.loads(path.read_text())
    path.write_text(json.dumps({**record, "k": 99}))
    with pytest.raises(RuntimeError, match="other starting DBNs"):
        exp1.tie_breaker_of(problem, tmp_path, "run", Settings(), 0, inner=scripted)
    # Rules that are not the ones the generation saw are refused too.
    path.write_text(json.dumps({**record, "rules_sha256": "0" * 64}))
    with pytest.raises(RuntimeError, match="rules text has changed"):
        exp1.tie_breaker_of(problem, tmp_path, "other", Settings(), 0, inner=scripted)


def test_a_real_call_needs_the_context_length(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        gen.main(["--domain", "switches", "--generation", "0", "--base-url", "http://none",
                  "--model", "m", "--out", str(tmp_path)])  # fmt: skip
    # Refused before anything was asked or stored.
    assert not (tmp_path / "transcripts").exists()


def test_the_generation_table_shows_answers_retries_failures_tokens_and_time(
    tmp_path: Path,
) -> None:
    bad = WEAK.replace("Now action -> Next on(S)", "action -> on(S)")
    # Two answers as an Ollama endpoint reports them: total tokens only, split estimated.
    stats = [{"completion_tokens": 300, "elapsed_s": 10.0, "reasoning_tokens": 200,
              "answer_tokens": 100, "token_split": "estimated_by_chars"},
             {"completion_tokens": 100, "elapsed_s": 5.0, "reasoning_tokens": 60,
              "answer_tokens": 40, "token_split": "estimated_by_chars"}]  # fmt: skip

    class Measured(RecordedReviser):
        """Scripted answers that report a call record, as ``MeasuredTranscript`` does."""

        @property
        def last_call(self) -> dict[str, Any]:
            return stats[len(self.prompts) - 1]

    gen.generate("switches", tmp_path, ENDPOINT, 1, 0, inner=Measured([bad, WEAK]))
    lines = analyse.llm_tables([], tmp_path)
    header = next(line for line in lines if line.startswith("| domain"))
    row = next(line for line in lines if line.startswith("| switches"))
    names = [c.strip() for c in header.strip("|").split("|")]
    named = dict(zip(names, [c.strip() for c in row.strip("|").split("|")], strict=True))
    assert (named["unreadable answers"], named["retries"], named["failures"]) == ("1", "1", "0")
    # The main numbers are per call; the split keeps its label.
    assert (named["tokens per call"], named["seconds per call"]) == ("200", "7.5")
    assert (named["reasoning tokens"], named["answer tokens"]) == ("260", "140")
    assert named["token split"] == "estimated_by_chars"


def test_the_llm_tables_with_both_a_generation_and_a_run(tmp_path: Path) -> None:
    # Regression: a helper of the generation table once shadowed the run table's ``total``.
    gen.generate("switches", tmp_path, ENDPOINT, 1, 0, inner=RecordedReviser([WEAK]))
    measured = {
        "rounds_until_no_open_tie": 1, "starting_candidates": 3, "open_ties_at_end": 0,
        "picks_all": {"correct": 1, "wrong": 0, "unconfirmed": 0,
                      "no_true_parent_among_candidates": 0},
        "removals_all": {"removed": 2, "harmful": 0, "removed_then_added_again": 0},
        "top_two_ranking": "-", "group_shares": [], "wrong_edges_best": 0,
        "wrong_edges_all": 0, "ranks": {"best_changed": 0},
    }  # fmt: skip
    run = {"condition": "1b", "setting": "switches", "llm": {"operators": {"turn_on": measured}}}
    lines = analyse.llm_tables([run], tmp_path)
    row = next(line for line in lines if line.startswith("| 1b | switches | turn_on |"))
    assert "| 1 / 0 / 0 / 0 |" in row and "| 2 / 0 / 0 |" in row
    # A run whose record names no scoring was ranked the old way.
    assert row.endswith("| {'old scoring': 1} | - |")


def test_scores_per_candidate_and_round_and_the_old_scoring_label() -> None:
    score = {
        "pairs": 7,
        "rows": 9,
        "abstraction_pairs": 4,
        "dbn_pairs": 4,
        "abstraction_rows": 5,
        "dbn_rows": 5,
        "kept": 2,
        "unsupported": 1,
        "edges": 8,
        "unresolved_groups": 2,
        "mixed_only": 1,
        "abstraction_share": 4 / 7,
        "dbn_share": 4 / 7,
        "abstraction_rows_share": 5 / 9,
        "dbn_rows_share": 5 / 9,
    }
    candidate = {
        "rank": 0,
        "ranked": {"index": 0, "unresolved": 2, "kept": 2, "edges": 8, "score": score},
    }
    record = {"run": "1b_x", "settings": {"scoring": "shares"},
              "rounds": [{"round": 0, "candidates": {"op": [candidate]}}]}  # fmt: skip
    (found,) = analyse.score_rows(record)
    assert (found["round"], found["operator"], found["candidate"], found["rank"]) == (0, "op", 0, 0)
    assert found["mixed_only"] == 1 and analyse.scoring_of(record) == "shares"
    # A record written before the new scoring names no scoring and has no scores.
    old = {
        "run": "1b_y",
        "settings": {},
        "rounds": [{"round": 0, "candidates": {"op": [{"rank": 0, "ranked": {}}]}}],
    }
    assert analyse.scoring_of(old) == analyse.OLD_SCORING and analyse.score_rows(old) == []
    lines = analyse.score_table([{"llm": {"scores": [found]}}])
    row = next(line for line in lines if line.startswith("| 1b_x | op | 0 | 0 | 0 |"))
    assert "| 0.571 | 0.571 | 2 | 1 | 8 | 0.556 | 0.556 | 2 | 1 |" in row


def test_runs_ranked_by_different_scorings_get_separate_rows(tmp_path: Path) -> None:
    measured = {
        "rounds_until_no_open_tie": 1, "starting_candidates": 3, "open_ties_at_end": 0,
        "picks_all": {"correct": 0, "wrong": 0, "unconfirmed": 0,
                      "no_true_parent_among_candidates": 0},
        "removals_all": {"removed": 0, "harmful": 0, "removed_then_added_again": 0},
        "top_two_ranking": "-", "group_shares": [], "wrong_edges_best": 0,
        "wrong_edges_all": 0, "ranks": {"best_changed": 0}, "mixed_only_best_last": 1,
    }  # fmt: skip
    runs = [{"condition": "1b", "setting": "taxi_p1",
             "llm": {"operators": {"pickup": measured}, "scoring": scoring}}
            for scoring in ("shares", analyse.OLD_SCORING, "shares")]  # fmt: skip
    rows = [x for x in analyse.llm_tables(runs, tmp_path) if x.startswith("| 1b | taxi_p1 |")]
    assert len(rows) == 2
    assert any(r.endswith("| {'shares': 2} | 2 |") and "| pickup | 2 |" in r for r in rows)
    assert any(r.endswith("| {'old scoring': 1} | 1 |") for r in rows)


def test_the_conditions_name_their_scoring() -> None:
    from reprel.dynabs.settings import SHARES

    assert all(exp1.settings_of("taxi", c).scoring == SHARES for c in exp1.CONDITIONS)
