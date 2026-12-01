"""Verification of operator abstractions against the simulator, and their refinement."""

from .adapter import (
    ADAPTERS,
    DomainAdapter,
    EnumerableAdapter,
    is_enumerable,
    make_adapter,
    register_adapter,
)

__all__ = [
    "ADAPTERS",
    "DomainAdapter",
    "EnumerableAdapter",
    "is_enumerable",
    "make_adapter",
    "register_adapter",
]
