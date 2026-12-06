"""Shared by the figure modules of Experiment 1: colours, plain names, fonts, saving."""

from __future__ import annotations

from pathlib import Path

import matplotlib

# Draw into files; no window is opened.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from reprel.dynabs.render import FONT  # noqa: E402

Captions = list[tuple[str, str]]

# Colours (Okabe-Ito: readable with colour blindness).
BLUE, ORANGE, GREEN, RED, PURPLE, GREY = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#9A9A9A",
)  # fmt: skip
# The Taxi layout of Experiment 1 and the checkpoint distance of figure D (steps).
LAYOUT, CHECKPOINT = "eight", 1000
# Settings in the order they are shown, with their plain names.
SETTINGS = {
    "switches": "Switches", "grabber": "Grabber", "taxi_p1": "Taxi, 1 passenger",
    "taxi_p2": "Taxi, 2 passengers", "taxi_p3": "Taxi, 3 passengers",
}  # fmt: skip
# Evidence behind an edge change (stored name -> glossary words and colour).
EVIDENCE = {
    "proven": ("one-suspect mismatch", BLUE),
    "edge_check_missing": ("one-suspect mismatch on a target's own parents", GREEN),
    "tie_data": ("several suspects, later settled by data", ORANGE),
    "tie_llm": ("LLM pick among several suspects", PURPLE),
    "removal": ("removal", RED),
}
# Figure B's key for the two kinds of evidence that add an edge (stored name -> words).
ADDED_BY = {
    "proven": "added by the model-irrelevance test",
    "edge_check_missing": "added by the parent check",
}
# Colour of a variable that is not kept (figure B).
NOT_KEPT = "#B0B0B0"
# Axis label of a pair's two places (figure I).
PAIR_AXIS = {
    "taxi": "taxi's place / passenger's place",
    "grabber": "hand's place / item's place",
    "switches": "pair",
}
# Kinds of ground state mismatch (stored name -> glossary word and colour).
KINDS = {
    "proven": ("one-suspect", BLUE), "tie": ("several-suspects", ORANGE),
    "hidden": ("mixed", PURPLE), "unexplained": ("other-object", RED),
}  # fmt: skip
# Plain names of the targets and variables that are not self-explaining.
TARGETS = {"reward": "reward", "terminated": "subtask ended"}
PLACES = {
    "at(taxi,Location)": "taxi at", "at(P,Location)": "passenger of the subtask at",
    "at(hand,Pos)": "hand at", "at(X,Pos)": "item of the subtask at",
}  # fmt: skip


def style() -> None:
    """Fonts of at least 14 pt everywhere."""
    plt.rcParams.update({
        "font.size": FONT, "axes.titlesize": FONT + 2, "axes.labelsize": FONT,
        "xtick.labelsize": FONT, "ytick.labelsize": FONT, "legend.fontsize": FONT,
        "figure.titlesize": FONT + 4,
    })  # fmt: skip


def save(fig: Figure, figs: Path, name: str) -> None:
    """Write one figure as PNG and PDF and close it."""
    figs.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(figs / f"{name}.{suffix}", dpi=150, bbox_inches="tight")
    plt.close(fig)
