"""results/largo/ego_2m/grid_run.py with FORGE spec files ({keep, new, inputs}) accepted as
--features (propose.patch_learner), for the CraftWorld FORGE DQN runs."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path("reprel/forge/proposer").resolve()))
from propose import patch_learner  # noqa: E402

patch_learner()
sys.argv[0] = "results/largo/ego_2m/grid_run.py"
runpy.run_path("results/largo/ego_2m/grid_run.py", run_name="__main__")
