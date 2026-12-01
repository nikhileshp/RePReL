"""Verification of operator abstractions against the simulator, and their refinement.

- :mod:`.adapter`, :mod:`.perturb`: what a domain supplies, and how second states are made.
- :mod:`.verifier`, :mod:`.attribution`, :mod:`.report`: the sampling verifier.
- :mod:`.exceptions`, :mod:`.ground`: wrong-object violations and the exact check.
- :mod:`.refine`: automatic add-and-prune loop (the baseline).
- :mod:`.llm_refine`, :mod:`.reviser`, :mod:`.feedback`, :mod:`.bank`: LLM-driven refinement.
"""

from .adapter import (
    ADAPTERS,
    DomainAdapter,
    EnumerableAdapter,
    is_enumerable,
    make_adapter,
    register_adapter,
)
from .counters import Counters
from .exceptions import ExceptionPolicy
from .report import Counterexample, OperatorReport
from .verifier import Verifier

__all__ = [
    "ADAPTERS",
    "Counterexample",
    "Counters",
    "DomainAdapter",
    "EnumerableAdapter",
    "ExceptionPolicy",
    "OperatorReport",
    "Verifier",
    "is_enumerable",
    "make_adapter",
    "register_adapter",
]
