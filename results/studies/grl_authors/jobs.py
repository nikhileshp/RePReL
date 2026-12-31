"""python jobs.py (few|zero): the jobs of the final runs, one "domain learner seed size setting set"
per line (spaces in a set as underscores), with the size and setting that choice.py names for
zero-shot or for few-shot. Domains whose choice is not complete are left out.

few: learning curves on the final test maps. Grid domains: group g of 8 maps with the network of
seed g, for g = 0 to 3. Taxi and Box World: one map at a time, with the network of seed (index of
the map) mod 4. zero: every set, all 5 networks in one job (seed "-")."""

import re
import sys

import choice

from reprel.rddl.same_no_feedback import TESTS


def main(what: str) -> None:
    got = choice.few_scores() if what == "few" else choice.scores()
    for d, sets in TESTS.items():
        for m in ("whole", "operators"):
            g, k = choice.pick(got, d, m)
            if k is None:
                print(f"not chosen yet: {d} {m}", file=sys.stderr)
                continue
            for t in sets:
                alone = d in ("taxi", "boxworld")
                seeds = ("-",) if what == "zero" else (
                    (int(re.search(r"\d+$", t)[0]) % 4,) if alone else range(4))
                for s in seeds:
                    print(d, m, s, k, g, t.replace(" ", "_"))


if __name__ == "__main__":
    main(sys.argv[1])
