"""Run logs: every script names itself first, then each traced function as file:function."""

import json
from pathlib import Path

import pytest

import tests.synthetic_domains  # noqa: F401  (registers the toy domains, planners, adapters)
from reprel.logging.runlog import note, run_log, traced
from reprel.scripts import run as run_script
from reprel.scripts import verify as verify_script
from tests.synthetic_domains import SWITCHES_DBN


@traced
def add(a: int, b: int = 0) -> int:
    """A traced function used by the tests below."""
    return a + b


@traced
def explode(values: list[int]) -> None:
    """A traced function that always raises, to test how an exception is logged."""
    raise KeyError("boom")


class Box:
    """A class with a traced method, to test how methods are named in the log."""

    @traced
    def double(self, x: int) -> int:
        """Return ``2 * x`` and write a free-form note from inside a traced call."""
        note(f"doubling {x}")
        return 2 * x


def lines_of(path: Path) -> list[str]:
    """The lines of a log file."""
    return path.read_text().splitlines()


def test_log_starts_with_the_script_and_its_arguments(tmp_path: Path) -> None:
    """The first line says which script ran and how; the last line says how it ended."""
    # open and close a log without doing anything inside
    with run_log("demo", tmp_path, ["--config", "c.yaml"]) as path:
        pass
    lines = lines_of(path)
    # the file is <out>/logs/<script>-<timestamp>.log
    assert path.parent == tmp_path / "logs" and path.name.startswith("demo-")
    # columns are: time | script | where | event | details
    assert "| demo | script | start | script=demo" in lines[0]
    assert "argv=--config c.yaml" in lines[0]
    assert "| demo | script | end |" in lines[-1] and "status=ok" in lines[-1]


def test_traced_function_is_logged_as_file_and_function_on_entry_and_exit(tmp_path: Path) -> None:
    """A ``@traced`` function writes one line when entered and one when it returns."""
    with run_log("demo", tmp_path, []) as path:
        # tracing does not change the result
        assert add(2, b=3) == 5
    text = path.read_text()
    # the entry line names the file and function and lists the arguments by name
    assert "| demo | tests/test_runlog.py:add | enter | a=2 b=3" in text
    # the exit line is there (it also carries the time taken, in seconds)
    # the exit line carries the elapsed time in seconds and the summarised result
    import re

    assert re.search(r"\| demo \| tests/test_runlog.py:add \| exit \| \d+\.\d{3}s -> 5", text)


def test_methods_are_named_with_their_class_and_notes_carry_the_caller(tmp_path: Path) -> None:
    """Methods appear as ``Class.method``; a ``note`` is attributed to the function calling it."""
    with run_log("demo", tmp_path, []) as path:
        Box().double(4)
    text = path.read_text()
    # self is left out of the argument list
    assert "tests/test_runlog.py:Box.double | enter | x=4" in text
    assert "tests/test_runlog.py:Box.double | note | doubling 4" in text


def test_large_arguments_are_summarised_not_dumped(tmp_path: Path) -> None:
    """A big argument is logged by type and size, and an exception is logged and re-raised."""
    # the KeyError must reach the caller; the log is still closed properly
    with pytest.raises(KeyError), run_log("demo", tmp_path, []) as path:
        explode(list(range(10_000)))
    text = path.read_text()
    # the list of 10 000 numbers appears as list[10000], not element by element
    assert "values=list[10000]" in text and "9999" not in text
    # the exception is recorded at the function that raised it
    assert "tests/test_runlog.py:explode | raised | KeyError: 'boom'" in text
    # and the last line marks the whole run as failed
    assert "status=failed" in lines_of(path)[-1]


def test_without_an_active_log_tracing_does_nothing(tmp_path: Path) -> None:
    """Outside ``run_log`` a traced function is just the function: nothing is written."""
    assert add(1, 1) == 2
    assert not (tmp_path / "logs").exists()


def test_nested_logs_each_get_their_own_file(tmp_path: Path) -> None:
    """A log opened inside another gets its own file; the outer log records everything.

    This is the case of the training script, which opens one log for the whole run and one
    more for each seed.
    """
    # add(1) and add(3) run while only the outer log is open, add(2) while both are open
    with run_log("outer", tmp_path / "a", []) as outer:
        add(1)
        with run_log("inner", tmp_path / "b", []) as inner:
            add(2)
        add(3)
    # the inner log has only what ran while it was open
    assert "a=2" in inner.read_text() and "a=1" not in inner.read_text()
    # the outer log has all three calls, including the one made inside the inner log
    outer_text = outer.read_text()
    assert "a=1" in outer_text and "a=3" in outer_text and "a=2" in outer_text


def test_verify_script_writes_a_log_of_what_ran(tmp_path: Path) -> None:
    """A real script run leaves a log that lists the pipeline functions it went through."""
    # a correct DBN for turn_on in Switches, in a folder of DBN files
    folder = tmp_path / "dbn"
    folder.mkdir()
    (folder / "turn_on.json").write_text(
        json.dumps({"operator": "turn_on(S)", "parents": SWITCHES_DBN})
    )
    # a small config that points the verify script at that folder
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "name: v\ncondition: reprel_dbn\ndomain: {name: switches}\n"
        f"abstraction: {{name: nodes, path: {folder}}}\n"
        "verification: {pairs: 200, explore_episodes: 30}\n"
    )
    out = tmp_path / "out"
    verify_script.main(["--config", str(cfg), "--out", str(out)])
    # exactly one log file was written (the unpacking fails otherwise)
    (log,) = (out / "logs").glob("verify-*.log")
    text = log.read_text()
    assert "script=verify" in lines_of(log)[0]
    # one entry from each layer: the script, the builders, exploration, the verifier
    for entry in (
        "reprel/scripts/verify.py:run",
        "reprel/scripts/common.py:build_verifier",
        "reprel/verification/sources.py:explored_states",
        "reprel/verification/verifier.py:Verifier.verify | enter",
    ):
        assert entry in text, entry


def test_training_script_writes_a_log_per_seed(tmp_path: Path) -> None:
    """The training script writes one log per seed folder and one for the whole run."""
    # a very short Taxi training run: 200 steps, one seed (the default)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "name: t\ncondition: reprel_dfoci\n"
        "domain: {name: taxi, num_passengers: 1, layout: five, max_steps: 40}\n"
        "abstraction: {name: dfoci, spec: taxi}\n"
        "training: {total_steps: 200, eval_every: 100, eval_episodes: 1, eval_epsilon: 0.0}\n"
    )
    out = tmp_path / "out"
    assert run_script.main(["--config", str(cfg), "--out", str(out)]) == 0
    # the seed's own log lies beside its metrics and names the seed and the training call
    (seed_log,) = (out / "t" / "reprel_dfoci" / "seed_0" / "logs").glob("run-*.log")
    text = seed_log.read_text()
    assert "reprel/scripts/run.py:run_seed | enter" in text and "seed=0" in text
    assert "reprel/execution/evaluation.py:train | enter" in text
    # the log of the run as a whole is at the top of the output folder
    assert list((out / "logs").glob("run-*.log"))
