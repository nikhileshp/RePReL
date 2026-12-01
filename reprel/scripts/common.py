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
from reprel.planning.operators import OperatorSpec
from reprel.planning.planner import Planner
from reprel.planning.registry import PLANNERS, make_planner
from reprel.verification import make_adapter
from reprel.verification.exceptions import ExceptionPolicy
from reprel.verification.feedback import PromptText
from reprel.verification.ground import ExactSolutions
from reprel.verification.reviser import EndpointConfig, EndpointReviser, TranscriptReviser
from reprel.verification.verifier import Verifier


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
    if cfg.domain.name == "office":
        from reprel.domains.office_planning import make_office_planner

        return make_office_planner(terminal_reward=cfg.agent.terminal_reward)
    if cfg.domain.name == "boxworld":
        from reprel.domains.boxworld_planning import make_boxworld_planner

        return make_boxworld_planner(terminal_reward=cfg.agent.terminal_reward)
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
    # ``reprel_none``: the key is the full ground state. Only the ``include_binding`` and
    # ``exclude`` options apply to it; other abstraction parameters in the config are ignored.
    if cfg.condition == "reprel_none":
        none_params = {
            k: v for k, v in cfg.abstraction.params.items() if k in ("include_binding", "exclude")
        }
        return make_abstraction("none", **none_params)
    # ``reprel_dbn``: the key is made of the nodes kept by one DBN file per operator.
    if cfg.condition == "reprel_dbn":
        return build_dbn_abstraction(cfg, domain, planner)
    # Otherwise (``reprel_dfoci``): the hand-written D-FOCI statements of the domain. The
    # spec defaults to the domain's name and can be replaced through the config.
    params = {"spec": cfg.domain.name, **cfg.abstraction.params}
    return make_abstraction("dfoci", signature=domain.predicates, **params)


@traced
def build_verifier(
    cfg: RunConfig, domain: Domain, planner: Planner, *, seed: int | None = None
) -> Verifier:
    """Verifier for ``domain`` with the config's subtask semantics and sampling settings."""
    v = cfg.verification
    # The verifier needs: the simulator and planner; the domain's adapter (which states are
    # legal and how to print them); the nodes of every operator; and the subtask semantics
    # (how a subtask rewards and ends), taken from the executor settings so that the verifier
    # judges the same subtask the learner would train on. The keyword arguments are the
    # sampling budget and pass threshold from the ``verification`` block of the config.
    # ``seed`` overrides the configured seed; ``verify`` uses this for its held-out pass.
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
    # Return the first (and only) operator spec with that name.
    for spec in planner.operator_specs:
        if spec.name == name:
            return spec
    # Not found: name the valid choices, since the name usually comes from the command line.
    valid = ", ".join(s.name for s in planner.operator_specs)
    raise KeyError(f"unknown operator {name!r}; valid: {valid}")


@traced
def build_policy(mode: str, verifier: Verifier, cfg: RunConfig) -> ExceptionPolicy:
    """Exception policy by name. ``dominated`` solves the subtasks exactly, which needs a
    domain whose adapter can enumerate states."""
    # ``never`` (leave exceptions alone) and ``always`` (treat them like any violation) need
    # nothing besides their name.
    if mode != "dominated":
        return ExceptionPolicy(mode)
    # ``dominated`` leaves an exception alone only if the action involved is strictly worse
    # than the best action in both states, so it cannot change what an optimal agent does.
    # Deciding that needs the true action values, which the exact solver computes. It uses
    # the verifier's domain, semantics and counters, so that its simulator steps are added
    # to the same cost total as the verifier's.
    solutions = ExactSolutions(
        verifier.domain,
        verifier.adapter,
        verifier.planner.operator_specs,
        verifier.semantics,
        cfg.agent.gamma,
        verifier.counters,
    )
    # The policy calls ``solutions.dominated(counterexample)`` for each exception it meets.
    return ExceptionPolicy("dominated", solutions.dominated)


@traced
def build_reviser(cfg: RunConfig, kind: str, directory: str | Path) -> TranscriptReviser:
    """The LLM call for a run: ``endpoint`` (the ``llm`` block) or ``file`` (manual).

    Either way every call is stored under ``directory`` and replayed on a rerun.
    """
    # Manual mode: no inner reviser. The transcript reviser writes each prompt to a file and
    # stops the run until a person has put the answer in the response file beside it.
    if kind == "file":
        return TranscriptReviser(directory, None)
    if kind != "endpoint":
        raise ValueError(f"reviser must be 'endpoint' or 'file', got {kind!r}")
    llm = cfg.llm
    # The model has no default: a run must say which LLM produced its results.
    if not llm.model:
        raise ValueError("llm.model is not set; name the model the endpoint should use")
    # Where and how to call the LLM (an OpenAI-compatible chat endpoint). Only the name of
    # the environment variable holding the API key is passed on, never the key itself.
    endpoint = EndpointConfig(
        base_url=llm.base_url,
        model=llm.model,
        api_key_env=llm.api_key_env,
        temperature=llm.temperature,
        max_tokens=llm.max_tokens,
        timeout_s=llm.timeout_s,
        retries=llm.retries,
    )
    # Wrap the endpoint so that every prompt and response is saved, and a call that is
    # already saved is answered from disk instead of being sent again.
    return TranscriptReviser(directory, EndpointReviser(endpoint))


@traced
def load_prompt_text(cfg: RunConfig, operator: str) -> PromptText:
    """Hand-written prompt text of ``operator`` from ``llm.prompt_dir``.

    Files: ``<domain>_rules.txt`` and ``<domain>_<operator>.txt`` (both required), and
    ``<domain>_predicates.txt`` (optional).
    """
    folder, domain = Path(cfg.llm.prompt_dir), cfg.domain.name
    # Part name -> file content, for the parts that were found.
    texts: dict[str, str] = {}
    # Each entry: the part of the prompt, the file that holds it, and whether the file must
    # exist. The rules describe the domain, the operator text describes the subtask, and the
    # predicates text explains what each predicate means.
    for part, name, required in (
        ("rules", f"{domain}_rules.txt", True),
        ("operator", f"{domain}_{operator}.txt", True),
        ("predicates", f"{domain}_predicates.txt", False),
    ):
        file = folder / name
        # Read the file if it is there; a missing required file is an error naming the path.
        if file.exists():
            texts[part] = file.read_text(encoding="utf-8")
        elif required:
            raise FileNotFoundError(f"prompt text missing: {file}")
    # A missing predicates file becomes an empty string.
    return PromptText(texts["rules"], texts["operator"], texts.get("predicates", ""))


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
