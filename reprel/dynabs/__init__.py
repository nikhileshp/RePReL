"""The modular loop: generate, unroll, evaluate, update.

One DBN per operator is the model through all four stages. Variables are the role and
global nodes of the existing node generator. The domain must be deterministic; no
statistical test takes part in a decision.
"""

from .evaluate import Conflict, EdgeReport, Ledger, PairCounts, edge_check, model_test, rank
from .generate import FileGenerator, Generator, LLMGenerator
from .loop import RunResult, feed, run
from .model import ModelSet
from .problem import Problem
from .rows import CertHook
from .settings import FROZEN, Settings
from .unroll import abstraction, unroll
from .update import Decision, EdgeChange, UpdateState, decide

__all__ = [
    "FROZEN",
    "CertHook",
    "Conflict",
    "Decision",
    "EdgeChange",
    "EdgeReport",
    "FileGenerator",
    "Generator",
    "LLMGenerator",
    "Ledger",
    "ModelSet",
    "PairCounts",
    "Problem",
    "RunResult",
    "Settings",
    "UpdateState",
    "abstraction",
    "decide",
    "edge_check",
    "feed",
    "model_test",
    "rank",
    "run",
    "unroll",
]
