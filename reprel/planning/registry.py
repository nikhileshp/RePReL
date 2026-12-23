"""Registry of planner factories by domain name, so scripts need not know any domain."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from .planner import Planner

# A planner factory: any callable that returns a Planner. It is called with the keyword
# argument ``terminal_reward`` (see make_planner).
PlannerFactory = Callable[..., Planner]
# Type variable that lets the decorator return the factory with its exact type unchanged.
F = TypeVar("F", bound=PlannerFactory)

# Domain name -> planner factory. Filled when a domain's planning module is imported and
# its factory is decorated with ``@register_planner``.
PLANNERS: dict[str, PlannerFactory] = {}


def register_planner(domain: str) -> Callable[[F], F]:
    """Register a factory called as ``factory(terminal_reward=...)`` for ``domain``."""

    def decorator(factory: F) -> F:
        """Store ``factory`` under the domain name and hand it back unchanged."""
        # Returning the factory itself keeps it usable under its own name after decoration.
        PLANNERS[domain] = factory
        return factory

    return decorator


def make_planner(domain: str, *, terminal_reward: float) -> Planner:
    """Planner for the domain registered as ``domain``.

    ``terminal_reward`` is the bonus a subtask earns on completion; the factory stores it
    in the operator specs it builds.
    """
    # An unregistered domain usually means its planning module was never imported; the
    # message lists what is registered to make that easy to see.
    if domain not in PLANNERS:
        raise KeyError(
            f"no planner registered for domain {domain!r}; registered: {sorted(PLANNERS)}"
        )
    # Build a fresh planner with the requested terminal reward.
    return PLANNERS[domain](terminal_reward=terminal_reward)
