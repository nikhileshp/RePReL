"""Shared builders for the scripts: domain, planner, abstraction, runner from a RunConfig."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import reprel.domains  # noqa: F401  (registers domains)
from reprel.abstraction import Abstraction, NodeAbstraction, load_dbn, make_abstraction
from reprel.abstraction.nodes import build_node_sets
from reprel.agents import (
    AgentPool,
    ConstantSchedule,
    EpsilonSchedule,
    LinearSchedule,
    QLearningAgent,
)
from reprel.config import RunConfig, load_config, parse_overrides
from reprel.core.domain import Domain, make_domain
from reprel.execution import (
    EpisodeRunner,
    ExecutorConfig,
    FlatExecutor,
    HRLExecutor,
    RePReLExecutor,
    TRLExecutor,
)
from reprel.logging.runlog import traced
from reprel.planning.planner import Planner
from reprel.planning.registry import PLANNERS, make_planner


def results_folder(config: str, overrides: Sequence[str], kind: str | None) -> Path:
    """Folder a script writes to when ``--out`` is not given.

    ``<output_dir>/<kind>/<name>`` from the config for the verification scripts, or the
    config's ``output_dir`` itself when ``kind`` is None (training and exploration). It is
    computed before the run log is opened, so that the log lands beside the results. A config
    that cannot be read gives ``outputs`` (or ``outputs/<kind>``); the script reports the
    config error itself afterwards, inside the log.
    """
    try:
        cfg = load_config(config, parse_overrides(overrides))
    except Exception:  # noqa: BLE001 - any config problem is reported later by the script
        return Path("outputs") / kind if kind else Path("outputs")
    root = Path(cfg.output_dir)
    return root / kind / cfg.name if kind else root


@traced
def build_domain(cfg: RunConfig, overrides: Mapping[str, Any] | None = None) -> Domain:
    """The config's domain; ``overrides`` replace domain parameters (used by transfer stages)."""
    # Start from the config's domain parameters and let the overrides win.
    params = {**cfg.domain.params, **(overrides or {})}
    # Domains are looked up by name in the registry filled by ``import reprel.domains``.
    return make_domain(cfg.domain.name, **params)


@traced
def build_planner(cfg: RunConfig) -> Planner:
    """The planner of the config's domain, with the config's terminal reward on its operators."""
    # Taxi predates the planner registry and is still built directly. The import is local so
    # that this module does not depend on a concrete domain at import time.
    if cfg.domain.name == "taxi":
        from reprel.domains.taxi_planning import make_taxi_planner

        return make_taxi_planner(terminal_reward=cfg.agent.terminal_reward)
    # Fallback for every other domain: the Planner registry, keyed by domain name. A domain
    # (including the synthetic test domains) only has to call ``register_planner`` to be
    # usable by all scripts, without this function knowing about it.
    if cfg.domain.name in PLANNERS:
        return make_planner(cfg.domain.name, terminal_reward=cfg.agent.terminal_reward)
    # Neither Taxi nor registered: there is nothing to plan with.
    raise ValueError(f"no planner registered for domain {cfg.domain.name!r}")


def build_schedule(cfg: RunConfig) -> EpsilonSchedule:
    """The exploration-rate (epsilon) schedule named in the config."""
    e = cfg.epsilon
    # Linear: epsilon falls from ``start`` to ``end`` over ``episodes`` episodes.
    if e.schedule == "linear":
        return LinearSchedule(e.start, e.end, e.episodes)
    # Constant: the same epsilon in every episode.
    if e.schedule == "constant":
        return ConstantSchedule(e.epsilon)
    raise ValueError(f"unknown epsilon schedule {e.schedule!r}")


def build_pool(cfg: RunConfig, domain: Domain) -> AgentPool:
    """An empty pool that creates one tabular Q-learner per operator name on first use."""
    # The pool is given a factory, not agents: every operator gets its own table with the
    # same learning rate and discount.
    return AgentPool(lambda: QLearningAgent(domain.n_actions, cfg.agent.alpha, cfg.agent.gamma))


@traced
def build_dbn_abstraction(cfg: RunConfig, domain: Domain, planner: Planner) -> NodeAbstraction:
    """Abstraction from one DBN file per operator: ``<path>/<operator>.json``.

    ``abstraction`` config keys: ``path`` (required), ``max_depth``, ``other_names``,
    ``aliases`` (other spellings of node names -> canonical names).
    """
    params = cfg.abstraction.params
    # Without a folder of DBN files there is nothing to build the abstraction from.
    if "path" not in params:
        raise ValueError("condition reprel_dbn needs abstraction.path, a folder of DBN files")
    # For every operator, its nodes: the lifted state variables a DBN can refer to.
    node_sets = build_node_sets(domain, planner.operator_specs)
    # Operator name -> kept set (the names of the nodes that form the operator's state key).
    kept: dict[str, frozenset[str]] = {}
    for operator, nodes in node_sets.items():
        # Every operator must have its own DBN file; a missing one is an error, because
        # silently keeping nothing for that operator would give a wrong abstraction.
        file = Path(params["path"]) / f"{operator}.json"
        if not file.exists():
            raise FileNotFoundError(f"no DBN for operator {operator!r}: expected {file}")
        # Read the DBN and check its edges against the operator's nodes.
        dbn = load_dbn(file, nodes, aliases=params.get("aliases"))
        # The kept set is the closure of the DBN: the nodes that influence reward or
        # termination directly or through other nodes, at most ``max_depth`` steps back
        # (no limit when ``max_depth`` is absent).
        kept[operator] = dbn.kept(params.get("max_depth"))
    # ``other_names`` says whether objects other than the operator's own keep their names in
    # the key ("kept") or are replaced by "?" ("erased").
    return NodeAbstraction(kept, node_sets, other_names=params.get("other_names", "kept"))


@traced
def build_abstraction(cfg: RunConfig, domain: Domain, planner: Planner) -> Abstraction:
    """The abstraction of a RePReL condition: full state, D-FOCI, or kept nodes from DBNs."""
    # ``reprel_none``: the key is the full ground state. Only the ``include_binding`` option
    # applies to it; other abstraction parameters in the config are ignored.
    if cfg.condition == "reprel_none":
        none_params = {k: v for k, v in cfg.abstraction.params.items() if k == "include_binding"}
        return make_abstraction("none", **none_params)
    # ``reprel_dbn``: the key is made of the nodes kept by one DBN file per operator.
    if cfg.condition == "reprel_dbn":
        return build_dbn_abstraction(cfg, domain, planner)
    # Otherwise (``reprel_dfoci``): the hand-written D-FOCI statements of the domain. The
    # spec defaults to the domain's name and can be replaced through the config.
    params = {"spec": cfg.domain.name, **cfg.abstraction.params}
    return make_abstraction("dfoci", signature=domain.predicates, **params)










@traced
def build_runner(
    cfg: RunConfig, domain: Domain, pool: AgentPool | None = None, planner: Planner | None = None
) -> tuple[EpisodeRunner, AgentPool]:
    """Runner for the configured condition. ``pool`` is reused across transfer stages."""
    # ``flat``: one Q-table over the full state, no planner.
    if cfg.condition == "flat":
        pool = pool or build_pool(cfg, domain)
        return FlatExecutor(domain, pool.get("flat")), pool
    # Every other condition also learns with agents from the pool; create it if none was
    # passed in.
    pool = pool or build_pool(cfg, domain)
    # ``trl`` and ``hrl``: the option baselines, which exist for Taxi only.
    if cfg.condition in ("trl", "hrl"):
        if cfg.domain.name != "taxi":
            raise ValueError(f"no option baselines for domain {cfg.domain.name!r}")
        # Imported here so that the module does not depend on Taxi unless a baseline is run.
        from reprel.domains.taxi import TaxiDomain
        from reprel.domains.taxi_planning import taxi_operator_target, taxi_reach_options

        # Tells the type checker that ``domain`` is the Taxi domain from here on.
        assert isinstance(domain, TaxiDomain)
        # One "reach this depot" option per depot; both baselines act through them.
        options = taxi_reach_options(domain, cfg.agent.terminal_reward)
        # ``trl``: the planner's operator picks which option to run.
        if cfg.condition == "trl":
            return TRLExecutor(
                domain, planner or build_planner(cfg), options, taxi_operator_target, pool
            ), pool
        # ``hrl``: no planner; a learned meta-controller picks the option.
        return HRLExecutor(
            domain, options, pool, meta_alpha=cfg.agent.alpha, gamma=cfg.agent.gamma
        ), pool
    # The RePReL conditions: a planner, an abstraction that gives each operator its state
    # key, and one agent per operator name, run with the config's executor settings.
    planner = planner or build_planner(cfg)
    abstraction = build_abstraction(cfg, domain, planner)
    executor = RePReLExecutor(
        domain, planner, abstraction, pool, ExecutorConfig(**vars(cfg.executor))
    )
    return executor, pool
