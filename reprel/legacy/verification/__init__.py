"""Verification of operator abstractions against the simulator, and their refinement.

- :mod:`.adapter`, :mod:`.perturb`: what a domain supplies, and how second states are made.
- :mod:`.verifier`, :mod:`.attribution`, :mod:`.report`: the sampling verifier.
- :mod:`.exceptions`, :mod:`.ground`: wrong-object violations and the exact check.
- :mod:`.refine`: automatic add-and-prune loop (the baseline).
- :mod:`.llm_refine`, :mod:`.reviser`, :mod:`.feedback`, :mod:`.bank`: LLM-driven refinement.
"""

# Only the names needed to build and run a verifier are re-exported here. The refinement
# loops, the exact solver and the prompt code are imported from their own modules, e.g.
# ``from reprel.legacy.verification.refine import refine``.

# The per-domain adapter: the protocol a domain implements, the registry of adapters, and
# the test for whether an adapter can list every state (needed by the exact solver).
from .adapter import (
    ADAPTERS,
    DomainAdapter,
    EnumerableAdapter,
    is_enumerable,
    make_adapter,
    register_adapter,
)

# Cost counters (simulator steps and similar) shared by the verifier and the loops.
from .counters import Counters

# The policy deciding whether the loops act on wrong-object violations.
from .exceptions import ExceptionPolicy

# What the verifier returns: single counterexamples and the report for one operator.
from .report import Counterexample, OperatorReport

# The sampling verifier itself.
from .verifier import Verifier

# The public names of the package, in alphabetical order (capitals first).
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
