"""The picks with the rule of ../main/PLAN.md: only candidates without a loop or failure from the
training states in which a plan begins the operator; then validation, fewest abstract states, earlier.
Writes ours/, fixed_prompt_scores/ no_loops.json."""
import multiprocessing as mp
from pathlib import Path

from reprel.rddl import prompt_ablation as pa
from reprel.rddl import same_main as sm
from reprel.rddl import same_no_feedback as nf

D, HOME = "taxifuel", Path("results/studies/taxi_fuel")
sv = nf.sv


def runs(which: str, op: str, n: int) -> list[dict]:
    out = {"ours": nf.home("feedback", D), "fixed_prompt": HOME / "fixed_prompt",
           "rounds4to6": HOME / ("rounds4to6" if op == "drop" else "none"),
           "no_loop_rounds": HOME / ("no_loop_rounds" if op == "drop" else "fixed_prompt")}[which]
    out = nf.home("feedback", D) if out.name == "none" else out
    return [h for h in pa.history(out, D, op, "through", n) if nf.works(h)]


def val(which: str) -> dict:
    if which in ("fixed_prompt", "no_loop_rounds"):
        v = sv.read(HOME / "fixed_prompt_scores/validation.json")
        return v | (sv.read(HOME / "fixed_prompt_scores/validation_no_loop_rounds.json")
                    if which == "no_loop_rounds" else {})
    v = sv.read(HOME / "ours/validation.json")
    return v | (sv.read(HOME / "ours/validation_rounds4to6.json") if which == "rounds4to6" else {})


def _job(j: tuple) -> tuple[str, dict]:
    w, n, op, h = j
    k, r = sm._loops(("feedback", D, n, op, h))  # noqa: SLF001
    return f"{w}|{k.split('|', 1)[1]}", r


if __name__ == "__main__":
    nf.sr.use("through")
    ways = ("ours", "fixed_prompt", "rounds4to6", "no_loop_rounds")
    for op in ("pickup", "drop"):
        sm.nl.data(D, op)
        print(op, "states in which a plan begins it:", int(sm.begun(D, op).sum()))
    todo = [(w, n, op, h) for w in ways for op in ("pickup", "drop") for n in range(5)
            for h in runs(w, op, n)]
    with mp.get_context("fork").Pool(4) as p:
        got = dict(p.imap_unordered(_job, todo))
    sv.write(HOME / "no_loops.json", got)
    for w in ways:
        v = val(w)
        for op in ("pickup", "drop"):
            for n in range(5):
                hs = runs(w, op, n)
                ok = [h for h in hs if got[f"{w}|{n}|{op}|{sv.cid(h)}"]["starts"] == 0]
                key = lambda h: (-round(v[f"{n}|{op}|{sv.cid(h)}"]["done"], 2),  # noqa: B023,E731
                                 got[f"{w}|{n}|{op}|{sv.cid(h)}"]["states"], h["round"], h["index"])  # noqa: B023
                b = min(ok, key=key, default=None)
                low = min(got[f"{w}|{n}|{op}|{sv.cid(h)}"]["starts"] for h in hs)
                print(w, op, n, "pass", len(ok), "of", len(hs), "least", round(low, 3),
                      (sv.cid(b), v[f"{n}|{op}|{sv.cid(b)}"]["done"]) if b else "NONE")
