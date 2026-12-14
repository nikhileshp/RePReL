"""largo_learn with two optional DQN changes (scratch test, not in the repo).

GRID=1: keys that are sets of atoms with an ``at(agent, l_x_y)`` atom are encoded as a
picture of the grid: one 8x8 channel per kind of located object (agent, target ?P, rock,
tree, ...; kind = object name without its _N suffix), 1 where such an object is. Atoms
without a location go to one-hot token slots after the grid. Other keys (tuples, e.g. TRIM
fixed-size) use the repo encoder unchanged.

DEEP=1: DQN settings of DeepRePReL's Taxi example (harshakokel/DeepRePReL): batch 128,
replay 100k, soft target update every step with tau = 1e-3 (hidden 256 and lr 3e-4 are
passed on the command line).

EPS_END=x: training exploration decays 0.75 -> x over 2000 episodes (repo: 0.01).
"""
import os
import re
import sys
import zlib

import numpy as np

import reprel.agents.dqn as D
import reprel.scripts.largo_learn as L

SIZE, MAX_CH, N_TOK = 8, 12, 128
GRID_DIM = SIZE * SIZE * MAX_CH + N_TOK
LOC = re.compile(r"^l_(\d+)_(\d+)$")
CHANNELS: dict[str, int] = {}  # kind -> channel, in order of first sight (shared)
_orig_encode = D.encode


def _kind(name: str) -> str:
    return re.sub(r"_\d+$", "", name)


def grid_encode(key, dim, coords=False, vocab=None, drop=frozenset(), relative=False, agent="agent"):
    if not (isinstance(key, frozenset)
            and any(getattr(a, "pred", None) == "at" and a.args[0] == agent for a in key)):
        return _orig_encode(key, dim, coords, vocab, drop, relative, agent)
    assert dim >= GRID_DIM, dim
    x = np.zeros(dim, dtype=np.float32)
    for a in key:
        pred, args = getattr(a, "pred", None), getattr(a, "args", ())
        if pred in drop:
            continue
        m = LOC.match(str(args[1])) if pred == "at" and len(args) == 2 else None
        if m:
            k = _kind(str(args[0]))
            if k not in CHANNELS and len(CHANNELS) < MAX_CH:
                CHANNELS[k] = len(CHANNELS)
            ch = CHANNELS.get(k)
            if ch is not None:
                r, c = int(m.group(1)), int(m.group(2))
                x[ch * SIZE * SIZE + r * SIZE + c] = 1.0
                continue
        x[SIZE * SIZE * MAX_CH + zlib.crc32(str(a).encode()) % N_TOK] = 1.0
    return x


EGO_R = 7                      # window reaches 7 cells each way: whole 8x8 board from anywhere
EGO_W = 2 * EGO_R + 1          # 15 x 15
EGO_CH = 10                    # channel 0 = off the board; then one per object kind
EGO_DIM = EGO_W * EGO_W * EGO_CH + N_TOK
EGO_CHANNELS: dict[str, int] = {"#edge": 0}


def ego_encode(key, dim, coords=False, vocab=None, drop=frozenset(), relative=False, agent="agent"):
    """Agent-centred grid: the agent is the centre cell; each located object is drawn at
    (row - agent_row, col - agent_col) in its kind's channel; channel 0 marks cells off the
    board. Atoms without a location go to one-hot token slots after the grid."""
    ag = None
    if isinstance(key, frozenset):
        for a in key:
            if getattr(a, "pred", None) == "at" and a.args[0] == agent:
                m = LOC.match(str(a.args[1]))
                if m:
                    ag = (int(m.group(1)), int(m.group(2)))
    if ag is None:
        return _orig_encode(key, dim, coords, vocab, drop, relative, agent)
    assert dim >= EGO_DIM, dim
    x = np.zeros(dim, dtype=np.float32)
    ar, ac = ag
    plane = EGO_W * EGO_W
    for dr in range(-EGO_R, EGO_R + 1):
        for dc in range(-EGO_R, EGO_R + 1):
            if not (0 <= ar + dr < SIZE and 0 <= ac + dc < SIZE):
                x[(dr + EGO_R) * EGO_W + (dc + EGO_R)] = 1.0
    for a in key:
        pred, args = getattr(a, "pred", None), getattr(a, "args", ())
        if pred in drop or (pred == "at" and args and args[0] == agent):
            continue
        m = LOC.match(str(args[1])) if pred == "at" and len(args) == 2 else None
        if m:
            k = _kind(str(args[0]))
            if k not in EGO_CHANNELS and len(EGO_CHANNELS) < EGO_CH:
                EGO_CHANNELS[k] = len(EGO_CHANNELS)
            ch = EGO_CHANNELS.get(k)
            if ch is not None:
                dr, dc = int(m.group(1)) - ar, int(m.group(2)) - ac
                x[ch * plane + (dr + EGO_R) * EGO_W + (dc + EGO_R)] = 1.0
                continue
        x[EGO_W * EGO_W * EGO_CH + zlib.crc32(str(a).encode()) % N_TOK] = 1.0
    return x


if os.environ.get("GRID"):
    D.encode = grid_encode
if os.environ.get("EGO"):
    D.encode = ego_encode

if os.environ.get("DEEP"):
    TAU = 1e-3
    _Base = D.DQNAgent

    class DeepDQN(_Base):
        def __init__(self, *a, **kw):
            kw.update(batch=128, buffer=100_000, target_every=10**12)
            super().__init__(*a, **kw)

        def _learn(self):
            super()._learn()
            for t, p in zip(self.target.params(), self.net.params(), strict=True):
                t *= 1.0 - TAU
                t += TAU * p

    D.DQNAgent = DeepDQN

if os.environ.get("EPS_END"):
    import dataclasses
    from reprel.agents.schedules import LinearSchedule
    _mk = L.make_instance

    def make_instance(*a, **kw):
        prob = _mk(*a, **kw)
        return dataclasses.replace(
            prob, schedule=LinearSchedule(0.75, float(os.environ["EPS_END"]), 2000))

    L.make_instance = make_instance

sys.exit(L.main(sys.argv[1:]))
