"""Registry of planner factories by domain name, so scripts need not know any domain."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from .planner import Planner

PlannerFactory = Callable[..., Planner]
F = TypeVar("F", bound=PlannerFactory)

PLANNERS: dict[str, PlannerFactory] = {}


def register_planner(domain: str) -> Callable[[F], F]:
    """Register a factory called as ``factory(terminal_reward=...)`` for ``domain``."""

    def decorator(factory: F) -> F:
        PLANNERS[domain] = factory
        return factory

    return decorator


def make_planner(domain: str, *, terminal_reward: float) -> Planner:
    if domain not in PLANNERS:
        raise KeyError(
            f"no planner registered for domain {domain!r}; registered: {sorted(PLANNERS)}"
        )
    return PLANNERS[domain](terminal_reward=terminal_reward)
