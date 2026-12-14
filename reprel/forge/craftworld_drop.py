"""Drop step for CraftWorld: from a largo_run kept.json, write the Refine+Drop state and the
Option B proposer input (state.json: keep = Refine+Drop, inputs = keep + dropped atoms).

A lifted atom has multiple groundings when one of its free variables ranges over a type
whose number of objects is not fixed: here every placed type except the agent, the hammer
and the axe (one each, named as constants), i.e. Rock, Tree, Sticks, Wheat, Bread, and the
other objects Q of the operator's own type. (``substitute.variable_size`` only knows the
operator parameter types, hammer and sticks, so it would miss rocks, trees, wheat, bread.)

  uv run python reprel/forge/craftworld_drop.py KEPT.json OUT_DIR [--start pddl]
"""
import json
import re
import sys
from pathlib import Path

MULTI = {"Rock", "Tree", "Sticks", "Wheat", "Bread", "Q"}


def free_vars(name: str) -> list[str]:
    inner = name[name.find("(") + 1:name.rfind(")")]
    return [x.strip() for x in inner.split(",") if x.strip()[:1].isupper()]


def multi(name: str) -> bool:
    return any(re.sub(r"\d+$", "", v) in MULTI for v in free_vars(name))


def main() -> int:
    kept_path, out = Path(sys.argv[1]), Path(sys.argv[2])
    start = sys.argv[sys.argv.index("--start") + 1] if "--start" in sys.argv else "pddl"
    recs = [r for r in json.loads(kept_path.read_text()) if r["start"] == start]
    refine, drop, state = {}, {}, {}
    for r in recs:
        kept = [k for k in r["kept"] if not k.startswith("exists ")]
        keep = [k for k in kept if not multi(k)]
        dropped = [k for k in kept if multi(k)]
        refine[r["operator"]] = {"keep": kept, "new": [], "inputs": kept}
        drop[r["operator"]] = {"keep": keep, "new": [], "inputs": keep + dropped}
        state[r["operator"]] = {"keep": keep, "inputs": keep + dropped}
        print(r["operator"], "\n  Refine:", kept, "\n  Drop removes:", dropped,
              "\n  Refine+Drop:", keep)
    out.mkdir(parents=True, exist_ok=True)
    (out / "refine_spec.json").write_text(json.dumps(refine, indent=1))
    (out / "refine_drop_spec.json").write_text(json.dumps(drop, indent=1))
    (out / "state.json").write_text(json.dumps(state, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
