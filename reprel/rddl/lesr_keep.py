"""Runs LESR's own ``lesr_train.py`` unchanged and keeps the actor of every 100k steps besides the
last one, which is all that theirs keeps.

    LESR_HOME=/path/to/LESR python -m reprel.rddl.lesr_keep [the arguments of lesr_train.py]
"""

import os
import runpy
import shutil
import sys

EVERY, SAVES = 100_000, 5_000  # theirs saves after every 5,000 steps


def main() -> None:
    home = os.environ["LESR_HOME"]
    sys.path.insert(0, home)
    import TD3  # theirs

    save, count = TD3.TD3.save, [0]

    def keep(policy: object, name: str) -> None:
        save(policy, name)
        count[0] += SAVES
        if count[0] % EVERY == 0:
            shutil.copyfile(f"{name}_actor", f"{name}_{count[0]}_actor")

    TD3.TD3.save = keep
    runpy.run_path(os.path.join(home, "lesr_train.py"), run_name="__main__")


if __name__ == "__main__":
    main()
