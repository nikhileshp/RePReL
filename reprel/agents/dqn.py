"""DQN on abstract keys, in plain numpy (no torch dependency).

The key an abstraction returns (a tuple of column values, or a frozenset of atoms) is turned
into a fixed-width vector by hashing tokens into ``dim`` bins. Every atom or column value gives
one token for its full value; a location ``l_x_y`` also gives tokens for its row and column, so
the network can share what it learns across cells. The same encoder is used for every
abstraction, so conditions differ only in what the key contains.

Network: MLP ``dim -> hidden -> hidden -> n_actions`` with ReLU, Huber loss, Adam,
experience replay and a target network synced every ``target_every`` updates.
"""

from __future__ import annotations

import os
import re
import zlib
from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from reprel.agents.q_learning import Agent

_LOC = re.compile(r"^l_(\d+)_(\d+)$")


def _tokens(key: Hashable) -> Iterable[str]:
    if isinstance(key, frozenset):  # atoms (D-FOCI, none)
        for atom in key:
            pred, args = getattr(atom, "pred", None), getattr(atom, "args", None)
            if pred is None:
                yield f"v|{atom}"
                continue
            yield f"{pred}|{args}"
            for i, arg in enumerate(args):
                m = _LOC.match(str(arg))
                if m:
                    rest = args[:i] + args[i + 1 :]
                    yield f"{pred}|{rest}|{i}|x{m.group(1)}"
                    yield f"{pred}|{rest}|{i}|y{m.group(2)}"
        return
    if isinstance(key, tuple):  # column values (TRIM fixed-size state)
        for c, col in enumerate(key):
            values = col if isinstance(col, tuple) else (col,)
            if not values:
                yield f"{c}|empty"
            for v in values:
                yield f"{c}|{v}"
                parts = v if isinstance(v, tuple) else (v,)
                for j, part in enumerate(parts):
                    m = _LOC.match(str(part))
                    if m:
                        rest = parts[:j] + parts[j + 1 :]
                        yield f"{c}|{rest}|{j}|x{m.group(1)}"
                        yield f"{c}|{rest}|{j}|y{m.group(2)}"
        return
    yield f"v|{key}"


_COORD = re.compile(r"^(.*)\|([xy])(\d+)$")
COORD_SCALE = 10.0  # grid indices are < 10 in every domain here


def encode(
    key: Hashable, dim: int, coords: bool = False, vocab: dict[str, int] | None = None,
    drop: frozenset[str] = frozenset(), relative: bool = False, agent: str = "agent",
) -> np.ndarray:
    """Hashed binary tokens; with ``coords`` each location also sets a continuous channel
    (bin of "<prefix>|cx" / "<prefix>|cy" carries (index + 1) / COORD_SCALE), the same for
    every abstraction. Two locations sharing a prefix keep the larger value."""
    x = np.zeros(dim, dtype=np.float32)

    def index(tok: str) -> int:
        # With a vocabulary each token gets its own input (in order of first sight): no
        # collisions until dim tokens exist; after that, hashed into the inputs.
        if vocab is None:
            return zlib.crc32(tok.encode()) % dim
        if tok not in vocab and len(vocab) < dim:
            vocab[tok] = len(vocab)
        return vocab.get(tok, zlib.crc32(tok.encode()) % dim)

    if drop and isinstance(key, frozenset):  # atoms of static predicates (walls): constant
        key = frozenset(a for a in key if getattr(a, "pred", None) not in drop)
    if relative:
        _encode_relative(key, x, index, agent)
        return x
    for tok in _tokens(key):
        x[index(tok)] = 1.0
        m = _COORD.match(tok) if coords else None
        if m:
            b = index(f"{m.group(1)}|c{m.group(2)}")
            x[b] = max(x[b], (int(m.group(3)) + 1) / COORD_SCALE)
    return x


class _MLP:
    def __init__(self, sizes: list[int], rng: np.random.Generator) -> None:
        self.W = [
            (rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32)
            for a, b in zip(sizes[:-1], sizes[1:], strict=True)
        ]
        self.b = [np.zeros(b, dtype=np.float32) for b in sizes[1:]]

    def params(self) -> list[np.ndarray]:
        return self.W + self.b

    def copy_from(self, other: _MLP) -> None:
        self.W = [w.copy() for w in other.W]
        self.b = [b.copy() for b in other.b]

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        acts = [x]
        h = x
        for i, (w, b) in enumerate(zip(self.W, self.b, strict=True)):
            h = h @ w + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0.0)
            acts.append(h)
        return h, acts

    def backward(self, acts: list[np.ndarray], grad_out: np.ndarray) -> list[np.ndarray]:
        gW: list[np.ndarray] = [np.empty(0)] * len(self.W)
        gb: list[np.ndarray] = [np.empty(0)] * len(self.b)
        g = grad_out
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ g
            gb[i] = g.sum(0)
            if i > 0:
                g = (g @ self.W[i].T) * (acts[i] > 0)
        return gW + gb


# DQN_POSITIONAL=1 (Dec 17): flat tuple column values are encoded by position. Off by default so
# earlier runs stay reproducible; without it a 4-direction value such as ('tree','free','wall',
# 'free') becomes the SET {tree, free, wall} and loses which direction is blocked.
POSITIONAL = bool(os.environ.get("DQN_POSITIONAL"))
# Encoded-input cache per agent (speed only). 200k x 3006 floats = 2.4 GB per agent; set
# DQN_CACHE lower when many runs share memory.
CACHE_MAX = int(os.environ.get("DQN_CACHE", 200_000))


def _encode_relative(key: Hashable, x: np.ndarray, index: Any, agent: str) -> None:
    """Relative, continuous encoding (``--dqn-relative``). The agent's own cell is absolute
    (two continuous inputs). Every other located atom ``p(.., l_x_y, ..)`` gets a fixed slot
    from the dictionary (keyed by the atom without its location): a presence input and two
    continuous inputs (x - x_agent, y - y_agent) / COORD_SCALE. Atoms with no location and
    column values that are not locations are one-hot tokens, as before. A column value that
    is a pair of ints (``offset``, ``nearest``) is already relative: two continuous inputs."""
    if isinstance(key, frozenset):
        ax = ay = None
        for atom in key:
            if getattr(atom, "pred", None) == "at" and atom.args[0] == agent:
                m = _LOC.match(str(atom.args[1]))
                if m:
                    ax, ay = int(m.group(1)), int(m.group(2))
        if ax is not None:
            x[index("agent|cx")] = (ax + 1) / COORD_SCALE
            x[index("agent|cy")] = (ay + 1) / COORD_SCALE
        for atom in key:
            pred, args = getattr(atom, "pred", None), getattr(atom, "args", None)
            if pred is None:
                x[index(f"v|{atom}")] = 1.0
                continue
            if pred == "at" and args[0] == agent:
                continue
            locs = [(i, _LOC.match(str(a))) for i, a in enumerate(args)]
            locs = [(i, m) for i, m in locs if m]
            if not locs or ax is None:
                x[index(f"{pred}|{args}")] = 1.0
                continue
            i, m = locs[0]
            slot = f"{pred}|{args[:i] + args[i + 1:]}|{i}"
            x[index(slot + "|on")] = 1.0
            x[index(slot + "|dx")] = (int(m.group(1)) - ax) / COORD_SCALE
            x[index(slot + "|dy")] = (int(m.group(2)) - ay) / COORD_SCALE
        return
    if isinstance(key, tuple):
        for c, col in enumerate(key):
            if (isinstance(col, tuple) and len(col) == 2
                    and all(isinstance(v, int) for v in col)):
                x[index(f"{c}|on")] = 1.0
                x[index(f"{c}|dx")] = col[0] / COORD_SCALE
                x[index(f"{c}|dy")] = col[1] / COORD_SCALE
                continue
            values = col if isinstance(col, tuple) else (col,)
            if not values:
                x[index(f"{c}|empty")] = 1.0
            if (POSITIONAL and isinstance(col, tuple)
                    and not any(isinstance(v, tuple) for v in col)):
                # a flat tuple is ONE structured value (e.g. what blocks n, s, e, w): keep
                # each entry's position, else ('free','tree') and ('tree','free') coincide
                for j, v in enumerate(col):
                    x[index(f"{c}|{j}|{v}")] = 1.0
                continue
            for v in values:
                x[index(f"{c}|{v}")] = 1.0
        return
    x[index(f"v|{key}")] = 1.0


AGENT_COLUMN = "at(agent,Location)"
MAX_PER_COLUMN = 4  # a name-free column (at(Sticks,Location)) gives its 4 nearest cells


def encode_columns(
    key: tuple, dim: int, vocab: dict[str, int] | None, names: Sequence[str],
) -> np.ndarray:
    """Relative encoding of a tuple key whose column names are known (``--dqn-columns``).

    ``key`` is ``(operator, value_1, ..., value_n)`` and ``names`` the n column names. The
    tuple branch of ``_encode_relative`` cannot tell which column is the agent's cell, so
    every location there is an absolute one-hot token (``"3|('l_2_4',)"``). Here the
    ``at(agent,Location)`` column gives the agent's cell; it is encoded as two continuous
    inputs (``agent|cx``, ``agent|cy``), as in the atom-set branch. Every other binding
    that holds a location ``l_x_y`` gets a slot with a presence input and two continuous
    inputs ``(x - x_agent, y - y_agent) / COORD_SCALE``. The slot is the column, the
    binding without its location (e.g. a direction), and the binding's rank by distance
    from the agent; at most ``MAX_PER_COLUMN`` per column, plus a one-hot count token.
    Values with no location are encoded as in ``_encode_relative``. If the key has no
    agent column, nothing can be made relative and the key is encoded as before."""
    x = np.zeros(dim, dtype=np.float32)

    def index(tok: str) -> int:
        if vocab is None:
            return zlib.crc32(tok.encode()) % dim
        if tok not in vocab and len(vocab) < dim:
            vocab[tok] = len(vocab)
        return vocab.get(tok, zlib.crc32(tok.encode()) % dim)

    cols = list(names)
    if AGENT_COLUMN not in cols or len(key) != len(cols) + 1:
        _encode_relative(key, x, index, "agent")
        return x
    a_col = cols.index(AGENT_COLUMN) + 1
    ax = ay = None
    for binding in key[a_col]:
        m = _LOC.match(str(binding[0] if isinstance(binding, tuple) else binding))
        if m:
            ax, ay = int(m.group(1)), int(m.group(2))
    if ax is None:
        _encode_relative(key, x, index, "agent")
        return x
    x[index("agent|cx")] = (ax + 1) / COORD_SCALE
    x[index("agent|cy")] = (ay + 1) / COORD_SCALE
    x[index(f"0|{key[0]}")] = 1.0
    for c in range(1, len(key)):
        if c == a_col:
            continue
        col = key[c]
        located = []  # (rest, dx, dy) for each binding that holds a location
        if isinstance(col, tuple):
            for binding in col:
                parts = binding if isinstance(binding, tuple) else (binding,)
                hit = next(((j, _LOC.match(str(v))) for j, v in enumerate(parts)
                            if _LOC.match(str(v))), None)
                if hit is not None:
                    j, m = hit
                    located.append((parts[:j] + parts[j + 1:],
                                    int(m.group(1)) - ax, int(m.group(2)) - ay))
        if not located:
            # same tokens as the tuple branch of _encode_relative gives column c
            _encode_relative((col,), x, lambda t, c=c: index(f"{c}|{t[2:]}"), "agent")
            continue
        x[index(f"{c}|n{min(len(located), MAX_PER_COLUMN + 1)}")] = 1.0
        ranks: dict[tuple, int] = {}
        for rest, dx, dy in sorted(located, key=lambda r: (abs(r[1]) + abs(r[2]), r[1], r[2])):
            k = ranks.get(rest, 0)
            ranks[rest] = k + 1
            if k >= MAX_PER_COLUMN:
                continue
            slot = f"{c}|{rest}|{k}"
            x[index(slot + "|on")] = 1.0
            x[index(slot + "|dx")] = dx / COORD_SCALE
            x[index(slot + "|dy")] = dy / COORD_SCALE
    return x


class DQNAgent(Agent):
    def __init__(
        self,
        n_actions: int,
        gamma: float = 0.99,
        *,
        dim: int = 512,
        hidden: int = 64,
        lr: float = 5e-4,
        batch: int = 64,
        buffer: int = 50_000,
        warmup: int = 1_000,
        target_every: int = 1_000,
        seed: int = 0,
        coords: bool = False,
        vocab: bool = False,
        relative: bool = False,
        drop_predicates: frozenset[str] = frozenset(),
        columns: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        self.n_actions, self.gamma, self.dim = n_actions, gamma, dim
        self.coords = coords
        self.relative = relative
        # operator -> column names of its tuple key (``--dqn-columns``): tuple keys are then
        # encoded by ``encode_columns``. None (default) keeps the encoder as it was.
        self.columns = dict(columns) if columns is not None else None
        self.vocab: dict[str, int] | None = {} if vocab else None
        self.drop = frozenset(drop_predicates)
        self.lr, self.batch, self.warmup, self.target_every = lr, batch, warmup, target_every
        self.rng = np.random.default_rng(seed)
        self.net = _MLP([dim, hidden, hidden, n_actions], self.rng)
        self.target = _MLP([dim, hidden, hidden, n_actions], self.rng)
        self.target.copy_from(self.net)
        self.m = [np.zeros_like(p) for p in self.net.params()]
        self.v = [np.zeros_like(p) for p in self.net.params()]
        self.t = 0
        self.cap = buffer
        self.S = np.zeros((buffer, dim), dtype=np.float32)
        self.S2 = np.zeros((buffer, dim), dtype=np.float32)
        self.A = np.zeros(buffer, dtype=np.int64)
        self.R = np.zeros(buffer, dtype=np.float32)
        self.D = np.zeros(buffer, dtype=np.float32)
        self.n, self.i = 0, 0
        self.updates = 0
        self._cache: dict[Hashable, np.ndarray] = {}

    def _x(self, key: Hashable) -> np.ndarray:
        x = self._cache.get(key)
        if x is None:
            names = (self.columns.get(key[0]) if self.columns is not None
                     and isinstance(key, tuple) and key else None)
            if names is not None:
                x = encode_columns(key, self.dim, self.vocab, names)
            else:
                x = encode(key, self.dim, self.coords, self.vocab, self.drop, self.relative)
            if len(self._cache) < CACHE_MAX:
                self._cache[key] = x
        return x

    def q_values(self, key: Hashable) -> np.ndarray:
        return self.net.forward(self._x(key)[None])[0][0]

    def act(self, key: Hashable, rng: np.random.Generator, epsilon: float) -> int:
        if epsilon > 0.0 and rng.random() < epsilon:
            return int(rng.integers(self.n_actions))
        q = self.q_values(key)
        best = np.flatnonzero(q == q.max())
        return int(best[0]) if len(best) == 1 else int(rng.choice(best))

    def update(
        self, key: Hashable, action: int, reward: float, next_key: Hashable, *, terminal: bool
    ) -> None:
        j = self.i
        self.S[j], self.S2[j] = self._x(key), self._x(next_key)
        self.A[j], self.R[j], self.D[j] = action, reward, float(terminal)
        self.i = (self.i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)
        if self.n >= self.warmup:
            self._learn()

    def _learn(self) -> None:
        idx = self.rng.integers(self.n, size=self.batch)
        s, a, r, s2, d = self.S[idx], self.A[idx], self.R[idx], self.S2[idx], self.D[idx]
        # Double DQN target: online net picks, target net evaluates.
        a2 = self.net.forward(s2)[0].argmax(1)
        q2 = self.target.forward(s2)[0][np.arange(self.batch), a2]
        y = r + self.gamma * (1.0 - d) * q2
        q, acts = self.net.forward(s)
        err = q[np.arange(self.batch), a] - y
        g = np.zeros_like(q)
        g[np.arange(self.batch), a] = np.clip(err, -1.0, 1.0) / self.batch  # Huber
        grads = self.net.backward(acts, g)
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for p, gr, m, v in zip(self.net.params(), grads, self.m, self.v, strict=True):
            m *= b1
            m += (1 - b1) * gr
            v *= b2
            v += (1 - b2) * gr * gr
            p -= self.lr * (m / (1 - b1**self.t)) / (np.sqrt(v / (1 - b2**self.t)) + eps)
        self.updates += 1
        if self.updates % self.target_every == 0:
            self.target.copy_from(self.net)

    def value(self, key: Hashable) -> float:
        return float(self.q_values(key).max())

    @property
    def n_keys(self) -> int:
        return len(self._cache)

    def state_dict(self) -> dict[str, Any]:
        return {"n_actions": self.n_actions, "W": self.net.W, "b": self.net.b}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.net.W = [w.copy() for w in state["W"]]
        self.net.b = [b.copy() for b in state["b"]]
        self.target.copy_from(self.net)
