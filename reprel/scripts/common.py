"""Shared builders for the scripts: domain, planner, abstraction, runner from a RunConfig."""

from __future__ import annotations

from collections.abc import Mapping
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
from reprel.config import RunConfig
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
from reprel.planning.operators import OperatorSpec
from reprel.planning.planner import Planner
from reprel.planning.registry import PLANNERS, make_planner
from reprel.verification import make_adapter
from reprel.verification.exceptions import ExceptionPolicy
from reprel.verification.feedback import PromptText
from reprel.verification.ground import ExactSolutions
from reprel.verification.reviser import EndpointConfig, EndpointReviser, TranscriptReviser
from reprel.verification.verifier import Verifier


@traced
def build_domain(cfg: RunConfig, overrides: Mapping[str, Any] | None = None) -> Domain:
    params = {**cfg.domain.params, **(overrides or {})}
    return make_domain(cfg.domain.name, **params)


@traced
def build_planner(cfg: RunConfig) -> Planner:
    if cfg.domain.name == "taxi":
        from reprel.domains.taxi_planning import make_taxi_planner

        return make_taxi_planner(terminal_reward=cfg.agent.terminal_reward)
    if cfg.domain.name in PLANNERS:
        return make_planner(cfg.domain.name, terminal_reward=cfg.agent.terminal_reward)
    raise ValueError(f"no planner registered for domain {cfg.domain.name!r}")


def build_schedule(cfg: RunConfig) -> EpsilonSchedule:
    e = cfg.epsilon
    if e.schedule == "linear":
        return LinearSchedule(e.start, e.end, e.episodes)
    if e.schedule == "constant":
        return ConstantSchedule(e.epsilon)
    raise ValueError(f"unknown epsilon schedule {e.schedule!r}")


def build_pool(cfg: RunConfig, domain: Domain) -> AgentPool:
    return AgentPool(lambda: QLearningAgent(domain.n_actions, cfg.agent.alpha, cfg.agent.gamma))


@traced
def build_dbn_abstraction(cfg: RunConfig, domain: Domain, planner: Planner) -> NodeAbstraction:
    """Abstraction from one DBN file per operator: ``<path>/<operator>.json``.

    ``abstraction`` config keys: ``path`` (required), ``max_depth``, ``other_names``,
    ``aliases`` (other spellings of node names -> canonical names).
    """
    params = cfg.abstraction.params
    if "path" not in params:
        raise ValueError("condition reprel_dbn needs abstraction.path, a folder of DBN files")
    node_sets = build_node_sets(domain, planner.operator_specs)
    kept: dict[str, frozenset[str]] = {}
    for operator, nodes in node_sets.items():
        file = Path(params["path"]) / f"{operator}.json"
        if not file.exists():
            raise FileNotFoundError(f"no DBN for operator {operator!r}: expected {file}")
        dbn = load_dbn(file, nodes, aliases=params.get("aliases"))
        kept[operator] = dbn.kept(params.get("max_depth"))
    return NodeAbstraction(kept, node_sets, other_names=params.get("other_names", "kept"))


@traced
def build_abstraction(cfg: RunConfig, domain: Domain, planner: Planner) -> Abstraction:
    """The abstraction of a RePReL condition: full state, D-FOCI, or kept nodes from DBNs."""
    if cfg.condition == "reprel_none":
        none_params = {k: v for k, v in cfg.abstraction.params.items() if k == "include_binding"}
        return make_abstraction("none", **none_params)
    if cfg.condition == "reprel_dbn":
        return build_dbn_abstraction(cfg, domain, planner)
    params = {"spec": cfg.domain.name, **cfg.abstraction.params}
    return make_abstraction("dfoci", signature=domain.predicates, **params)


@traced
def build_verifier(
    cfg: RunConfig, domain: Domain, planner: Planner, *, seed: int | None = None
) -> Verifier:
    """Verifier for ``domain`` with the config's subtask semantics and sampling settings."""
    v = cfg.verification
    return Verifier(
        domain,
        planner,
        make_adapter(domain),
        build_node_sets(domain, planner.operator_specs),
        ExecutorConfig(**vars(cfg.executor)).semantics,
        pairs=v.pairs,
        per_state=v.per_state,
        explore_episodes=v.explore_episodes,
        max_violation_rate=v.max_violation_rate,
        max_counterexamples=v.max_counterexamples,
        seed=v.seed if seed is None else seed,
    )


def find_operator(planner: Planner, name: str) -> OperatorSpec:
    """The planner's operator called ``name``; an error lists the valid names."""
    for spec in planner.operator_specs:
        if spec.name == name:
            return spec
    valid = ", ".join(s.name for s in planner.operator_specs)
    raise KeyError(f"unknown operator {name!r}; valid: {valid}")


@traced
def build_policy(mode: str, verifier: Verifier, cfg: RunConfig) -> ExceptionPolicy:
    """Exception policy by name. ``dominated`` solves the subtasks exactly, which needs a
    domain whose adapter can enumerate states."""
    if mode != "dominated":
        return ExceptionPolicy(mode)
    solutions = ExactSolutions(
        verifier.domain,
        verifier.adapter,
        verifier.planner.operator_specs,
        verifier.semantics,
        cfg.agent.gamma,
        verifier.counters,
    )
    return ExceptionPolicy("dominated", solutions.dominated)


@traced
def build_reviser(cfg: RunConfig, kind: str, directory: str | Path) -> TranscriptReviser:
    """The LLM call for a run: ``endpoint`` (the ``llm`` block) or ``file`` (manual).

    Either way every call is stored under ``directory`` and replayed on a rerun.
    """
    if kind == "file":
        return TranscriptReviser(directory, None)
    if kind != "endpoint":
        raise ValueError(f"reviser must be 'endpoint' or 'file', got {kind!r}")
    llm = cfg.llm
    if not llm.model:
        raise ValueError("llm.model is not set; name the model the endpoint should use")
    endpoint = EndpointConfig(
        base_url=llm.base_url,
        model=llm.model,
        api_key_env=llm.api_key_env,
        temperature=llm.temperature,
        max_tokens=llm.max_tokens,
        timeout_s=llm.timeout_s,
        retries=llm.retries,
    )
    return TranscriptReviser(directory, EndpointReviser(endpoint))


@traced
def load_prompt_text(cfg: RunConfig, operator: str) -> PromptText:
    """Hand-written prompt text of ``operator`` from ``llm.prompt_dir``.

    Files: ``<domain>_rules.txt`` and ``<domain>_<operator>.txt`` (both required), and
    ``<domain>_predicates.txt`` (optional).
    """
    folder, domain = Path(cfg.llm.prompt_dir), cfg.domain.name
    texts: dict[str, str] = {}
    for part, name, required in (
        ("rules", f"{domain}_rules.txt", True),
        ("operator", f"{domain}_{operator}.txt", True),
        ("predicates", f"{domain}_predicates.txt", False),
    ):
        file = folder / name
        if file.exists():
            texts[part] = file.read_text(encoding="utf-8")
        elif required:
            raise FileNotFoundError(f"prompt text missing: {file}")
    return PromptText(texts["rules"], texts["operator"], texts.get("predicates", ""))


@traced
def build_runner(
    cfg: RunConfig, domain: Domain, pool: AgentPool | None = None, planner: Planner | None = None
) -> tuple[EpisodeRunner, AgentPool]:
    """Runner for the configured condition. ``pool`` is reused across transfer stages."""
    if cfg.condition == "flat":
        pool = pool or build_pool(cfg, domain)
        return FlatExecutor(domain, pool.get("flat")), pool
    pool = pool or build_pool(cfg, domain)
    if cfg.condition in ("trl", "hrl"):
        if cfg.domain.name != "taxi":
            raise ValueError(f"no option baselines for domain {cfg.domain.name!r}")
        from reprel.domains.taxi import TaxiDomain
        from reprel.domains.taxi_planning import taxi_operator_target, taxi_reach_options

        assert isinstance(domain, TaxiDomain)
        options = taxi_reach_options(domain, cfg.agent.terminal_reward)
        if cfg.condition == "trl":
            return TRLExecutor(
                domain, planner or build_planner(cfg), options, taxi_operator_target, pool
            ), pool
        return HRLExecutor(
            domain, options, pool, meta_alpha=cfg.agent.alpha, gamma=cfg.agent.gamma
        ), pool
    planner = planner or build_planner(cfg)
    abstraction = build_abstraction(cfg, domain, planner)
    executor = RePReLExecutor(
        domain, planner, abstraction, pool, ExecutorConfig(**vars(cfg.executor))
    )
    return executor, pool
