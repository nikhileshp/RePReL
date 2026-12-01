"""Shared builders for verifier tests on the synthetic domains."""

from __future__ import annotations

from typing import Any

from reprel.abstraction.node_abstraction import NodeAbstraction
from reprel.abstraction.nodes import build_node_sets
from reprel.core.domain import Domain
from reprel.planning.planner import Planner
from reprel.verification.adapter import make_adapter
from reprel.verification.verifier import Verifier
from tests.synthetic_domains import Grabber, GrabberPlanner, Switches, SwitchesPlanner

# The planted answer for ``turn_on(S)`` in Switches: the smallest kept set that passes.
SWITCHES_MINIMAL = frozenset({"on(S)", "locked(S)"})
# The kept set for ``get(X)`` in Grabber that mentions only the hand and the operator's own
# item. It leaves violations, all of them exceptions (``grab`` taking another item).
GRABBER_ROLE = frozenset({"at(hand,Pos)", "at(X,Pos)"})


def planner_for(domain: Domain) -> Planner:
    """The synthetic planner that goes with ``domain``."""
    # All Switches variants subclass ``Switches``; anything else is taken to be Grabber.
    return SwitchesPlanner() if isinstance(domain, Switches) else GrabberPlanner()


def make_verifier(domain: Domain | None = None, **kw: Any) -> Verifier:
    """A verifier for a synthetic domain (default: Switches) with a small test budget."""
    domain = domain or Switches()
    planner = planner_for(domain)
    # The nodes of every operator: the lifted state variables a kept set can name.
    node_sets = build_node_sets(domain, planner.operator_specs)
    # Fewer pairs and exploration episodes than the verifier's defaults, to keep tests fast.
    # A test can still pass its own values, and any other ``Verifier`` argument, through
    # ``kw``.
    kw.setdefault("pairs", 600)
    kw.setdefault("explore_episodes", 60)
    # The adapter is looked up by the domain's registry name.
    return Verifier(domain, planner, make_adapter(domain), node_sets, **kw)


def abstraction_for(verifier: Verifier, operator: str, kept: frozenset[str]) -> NodeAbstraction:
    """The abstraction whose key for ``operator`` consists of the nodes in ``kept``."""
    # Only ``operator`` gets a kept set; the tests verify one operator at a time.
    return NodeAbstraction({operator: kept}, verifier.node_sets)


def verify_kept(verifier: Verifier, operator: str, kept: frozenset[str]) -> Any:
    """The verifier's report on ``operator`` when its key is made of ``kept``."""
    # Find the operator's spec by name, then verify the kept set as an abstraction.
    spec = next(s for s in verifier.planner.operator_specs if s.name == operator)
    return verifier.verify(spec, abstraction_for(verifier, operator, kept))


# The names test modules import from here. ``Grabber`` is passed on from
# ``tests.synthetic_domains`` so that a test needs one import line.
__all__ = [
    "GRABBER_ROLE",
    "SWITCHES_MINIMAL",
    "Grabber",
    "abstraction_for",
    "make_verifier",
    "planner_for",
    "verify_kept",
]
