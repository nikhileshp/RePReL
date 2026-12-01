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

SWITCHES_MINIMAL = frozenset({"on(S)", "locked(S)"})
GRABBER_ROLE = frozenset({"at(hand,Pos)", "at(X,Pos)"})


def planner_for(domain: Domain) -> Planner:
    return SwitchesPlanner() if isinstance(domain, Switches) else GrabberPlanner()


def make_verifier(domain: Domain | None = None, **kw: Any) -> Verifier:
    domain = domain or Switches()
    planner = planner_for(domain)
    node_sets = build_node_sets(domain, planner.operator_specs)
    kw.setdefault("pairs", 600)
    kw.setdefault("explore_episodes", 60)
    return Verifier(domain, planner, make_adapter(domain), node_sets, **kw)


def abstraction_for(verifier: Verifier, operator: str, kept: frozenset[str]) -> NodeAbstraction:
    return NodeAbstraction({operator: kept}, verifier.node_sets)


def verify_kept(verifier: Verifier, operator: str, kept: frozenset[str]) -> Any:
    spec = next(s for s in verifier.planner.operator_specs if s.name == operator)
    return verifier.verify(spec, abstraction_for(verifier, operator, kept))


__all__ = [
    "GRABBER_ROLE",
    "SWITCHES_MINIMAL",
    "Grabber",
    "abstraction_for",
    "make_verifier",
    "planner_for",
    "verify_kept",
]
