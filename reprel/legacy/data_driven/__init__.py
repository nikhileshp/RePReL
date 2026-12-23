"""Data-driven check of operator abstractions from logged transitions.

Nothing in this package sets the simulator to a chosen state, except ``truth.py``, which
derives ground truth for the experiments and says so. The check itself reads lifted rows
built from logged steps.
"""

from .instrument import Candidate, Conflict, Report, Table, check
from .rows import DomainHints, GroundStep, LiftedRow, Lifter, collect_random

__all__ = [
    "Candidate",
    "Conflict",
    "DomainHints",
    "GroundStep",
    "LiftedRow",
    "Lifter",
    "Report",
    "Table",
    "check",
    "collect_random",
]
