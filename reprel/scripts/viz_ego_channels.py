"""Draw the ego_2m DQN input (agent-centred 15x15 grid, one channel per object kind, plus 128
hashed token slots) for one CraftWorld state, under No abstraction and Expert-written.

    uv run python reprel/scripts/viz_ego_channels.py --seed 3 --out DIR
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from reprel.scripts.largo_learn import abstraction_for, make_instance  # noqa: E402

src = Path("results/archive/largo/ego_2m/grid_run.py").read_text()
src = src[src.index("import os"):src.index('if os.environ.get("GRID")')]
G: dict = {}
exec(compile(src, "grid_run.py", "exec"), G)  # ego_encode and constants, exactly as in ego_2m

KIND_NAMES = {"#edge": "off the board"}


def channels(key, order):
    x = G["ego_encode"](key, G["EGO_DIM"])
    W, C = G["EGO_W"], G["EGO_CH"]
    grid = x[: W * W * C].reshape(C, W, W)
    toks = x[W * W * C:]
    inv = {v: k for k, v in G["EGO_CHANNELS"].items()}
    return {inv[c]: grid[c] for c in range(C) if c in inv}, toks, x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--op", default="go_to")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p = make_instance("craftworld", 3)
    s = p.domain.reset(np.random.default_rng(a.seed))
    spec = {o.name: o for o in p.planner.operator_specs}[a.op]
    typ = spec.params[0][1]
    obj = sorted(o for o, t in s.types().items() if t == typ)[0]
    op = spec.instantiate([obj])
    conds = [("No abstraction", "reprel_none"), ("Expert-written", "reprel_dfoci")]
    keys = {n: abstraction_for(c, p, None).abstract(s, op) for n, c in conds}
    # fix the channel order: off-board first, then kinds in a readable order
    order = ["#edge", "?P", "hammer", "axe", "sticks", "rock", "tree", "wheat", "bread", "house"]
    G["EGO_CHANNELS"].clear()
    for k in order[: G["EGO_CH"]]:
        G["EGO_CHANNELS"][k] = len(G["EGO_CHANNELS"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    W, R = G["EGO_W"], G["EGO_R"]
    fig, axes = plt.subplots(len(conds), len(order) + 1, figsize=(2.0 * (len(order) + 1), 2.5 * len(conds) + 0.6))
    lines = [f"# ego_2m input, CraftWorld, {a.op}({obj}), layout seed {a.seed}", ""]
    ag = next(at for at in s.atoms if at.pred == "at" and at.args[0] == "agent").args[1]
    lines.append(f"Agent at {ag}. Grid 15x15 centred on the agent (centre cell = agent), "
                 f"10 channels, then 128 hashed token slots.\n")
    for i, (name, _) in enumerate(conds):
        ch, toks, x = channels(keys[name], order)
        for j, k in enumerate(order):
            axx = axes[i, j]
            img = ch.get(k, np.zeros((W, W)))
            axx.imshow(img, cmap="Greys", vmin=0, vmax=1)
            axx.add_patch(plt.Rectangle((R - .5, R - .5), 1, 1, fill=False, ec="red", lw=1.2))
            axx.set_xticks([]); axx.set_yticks([])
            if i == 0:
                axx.set_title(f"ch {j}: {KIND_NAMES.get(k, k)}", fontsize=8)
            if j == 0:
                axx.set_ylabel(name, fontsize=9)
            axx.text(0.02, 0.02, f"{int(img.sum())}", transform=axx.transAxes, fontsize=7, color="blue")
        axt = axes[i, -1]
        axt.imshow(toks.reshape(8, 16), cmap="Greys", vmin=0, vmax=1)
        axt.set_xticks([]); axt.set_yticks([])
        if i == 0:
            axt.set_title("128 token slots", fontsize=8)
        drawn = sorted(str(at) for at in keys[name] if at.pred == "at" and str(at.args[1]).startswith("l_")
                       and at.args[0] != "agent")
        other = sorted(str(at) for at in keys[name] if not (at.pred == "at" and str(at.args[1]).startswith("l_")))
        lines += [f"## {name}: {len(keys[name])} atoms, {int(x.sum())} inputs on",
                  f"- drawn on the grid ({len(drawn)}): " + ", ".join(drawn),
                  f"- token slots ({len(other)}): " + ", ".join(other), ""]
    fig.suptitle(f"ego_2m DQN input for {a.op}({obj}) (one state; red square = agent; blue = cells on)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"ego_channels_{a.op}.png", dpi=150)
    (out / f"ego_channels_{a.op}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
