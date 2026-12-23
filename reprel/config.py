"""Experiment configuration: frozen dataclasses loaded from YAML with dotted overrides."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

# Words accepted in ``--set key=value`` overrides besides Python literals.
YAML_WORDS: dict[str, Any] = {"true": True, "false": False, "null": None}
CONDITIONS = ("flat", "reprel_none", "reprel_dfoci", "reprel_dbn", "trl", "hrl")
TOP_KEYS = {
    "name",
    "condition",
    "domain",
    "abstraction",
    "agent",
    "epsilon",
    "executor",
    "training",
    "logging",
    "seeds",
    "transfer",
    "output_dir",
    "explore",
    "verification",
    "llm",
}


def _check(data: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"unknown key(s) {sorted(unknown)} in {where}")


@dataclass(frozen=True)
class DomainConfig:
    name: str
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> DomainConfig:
        d = dict(d)
        return cls(name=str(d.pop("name")), params=d)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, **self.params}


@dataclass(frozen=True)
class AbstractionConfig:
    name: str = "none"
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> AbstractionConfig:
        d = dict(d)
        return cls(name=str(d.pop("name", "none")), params=d)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, **self.params}


@dataclass(frozen=True)
class AgentConfig:
    alpha: float = 0.01
    gamma: float = 0.99
    terminal_reward: float = 1.0


@dataclass(frozen=True)
class EpsilonConfig:
    schedule: str = "linear"
    start: float = 0.75
    end: float = 0.01
    episodes: int = 20_000
    epsilon: float = 0.1  # for the constant schedule


@dataclass(frozen=True)
class ExecutorSettings:
    """The ``executor`` section of a run config: failure handling and subtask semantics.

    The fields mirror ``reprel.execution.executor.ExecutorConfig`` one to one; the defaults
    reproduce the original RePReL behaviour.
    """

    # Steps one operator may take before it counts as failed; None means no limit.
    max_operator_steps: int | None = None
    # After a failed operator, plan again from the current state instead of ending the episode.
    replan_on_timeout: bool = True
    # Upper limit on replans per episode.
    max_replans: int = 10
    # Per-step reward of a subtask learner: "env" (the environment's reward) or
    # "intrinsic" (the fixed step_cost). The terminal reward is added in both cases.
    subtask_reward: str = "env"
    # Reward per step under "intrinsic"; unused under "env".
    step_cost: float = -0.1
    # End a subtask as failed when a step breaks its precondition without completing it.
    fail_on_precondition_break: bool = False
    # Reward added on a failed step; None means minus the operator's terminal reward.
    failure_reward: float | None = None

    def __post_init__(self) -> None:
        """Reject an unknown reward mode when the config is loaded."""
        # Checked here so that a typo in a YAML file fails at once, before any training.
        if self.subtask_reward not in ("env", "intrinsic"):
            raise ValueError(
                f"executor.subtask_reward must be 'env' or 'intrinsic', got {self.subtask_reward!r}"
            )


@dataclass(frozen=True)
class TrainingConfig:
    total_steps: int = 1_000_000
    eval_every: int = 10_000
    eval_episodes: int = 100
    eval_epsilon: float = 0.01


@dataclass(frozen=True)
class LoggingConfig:
    transitions: bool = False


@dataclass(frozen=True)
class ExploreConfig:
    episodes: int = 100
    max_operator_steps: int = 50


@dataclass(frozen=True)
class VerificationConfig:
    """Settings of the verifier and of the refinement loops (see ``reprel.verification``)."""

    # Number of state pairs with equal keys the verifier tests per operator.
    pairs: int = 2000
    # Second states requested for each base state when pairs are built.
    per_state: int = 4
    # Episodes of random play used to collect the base states.
    explore_episodes: int = 100
    # A hidden node passes when the 95% upper bound on its violation rate is at most this.
    max_violation_rate: float = 0.01
    # Counterexamples stored in a report; all violations are counted regardless.
    max_counterexamples: int = 50
    # Seed of the verifier's own random generator, separate from training seeds.
    seed: int = 0
    # What to do with exceptions (counterexamples caused by an action taking effect on an
    # object the operator is not about): "never" leaves them alone, "always" treats them
    # like any other counterexample, "dominated" leaves one alone only if it cannot change
    # which action is best.
    policy: str = "never"
    # Number of different node orders in which pruning of the kept set is tried.
    prune_orders: int = 3
    # Upper limit on iterations of the automatic refinement loop.
    max_iters: int = 50

    def __post_init__(self) -> None:
        """Reject an unknown exception policy when the config is loaded."""
        # Fail on a misspelt policy at load time, not in the middle of a refinement run.
        if self.policy not in ("never", "always", "dominated"):
            raise ValueError(
                f"verification.policy must be never, always or dominated, got {self.policy!r}"
            )


@dataclass(frozen=True)
class LLMConfig:
    """The LLM endpoint and the settings of LLM-driven refinement.

    ``base_url`` is the root of an OpenAI-compatible API (a hosted service or a local
    server). ``api_key_env`` names the environment variable holding the key; the key itself
    never appears in a config. ``prompt_dir`` holds the hand-written prompt text:
    ``<domain>_rules.txt``, ``<domain>_<operator>.txt`` and optionally
    ``<domain>_predicates.txt``.
    """

    # Root URL of the OpenAI-compatible API; the default is a local server.
    base_url: str = "http://localhost:11434/v1"
    # Model name sent with each request; it has no default and must be set for LLM runs.
    model: str = ""
    # Name of the environment variable that holds the API key; None sends no key.
    api_key_env: str | None = None
    # Sampling temperature; 0 makes responses as repeatable as the endpoint allows.
    temperature: float = 0.0
    # Upper limit on the length of one response, in tokens.
    max_tokens: int = 2000
    # Seconds to wait for one response before the request counts as failed.
    timeout_s: float = 120.0
    # How many times a failed request is sent again.
    retries: int = 2
    # Folder with the hand-written prompt text files (see the class description).
    prompt_dir: str = "reprel/llm_start/generate/prompts"
    # How much a counterexample shown to the LLM gives away: "none" shows only the two
    # states and outcomes, "diff" also lists the atoms that differ, "node" also names the
    # responsible node.
    hint: str = "diff"
    # Upper limit on rounds of feedback (counterexamples shown, DBN updated) per operator.
    max_rounds: int = 10
    # Upper limit on counterexamples shown in one feedback prompt.
    max_examples: int = 3

    def __post_init__(self) -> None:
        """Reject an unknown hint level when the config is loaded."""
        # Fail on a misspelt hint at load time, before any request is sent.
        if self.hint not in ("none", "diff", "node"):
            raise ValueError(f"llm.hint must be none, diff or node, got {self.hint!r}")


@dataclass(frozen=True)
class TransferStage:
    domain_params: dict[str, Any]
    total_steps: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], default_steps: int) -> TransferStage:
        d = dict(d)
        steps = int(d.pop("total_steps", default_steps))
        return cls(domain_params=d, total_steps=steps)

    def to_dict(self) -> dict[str, Any]:
        return {**self.domain_params, "total_steps": self.total_steps}


@dataclass(frozen=True)
class TransferConfig:
    stages: tuple[TransferStage, ...]


def _dc(cls: type[Any], d: Mapping[str, Any] | None, where: str) -> Any:
    d = dict(d or {})
    _check(d, {f.name for f in fields(cls)}, where)
    for f in fields(cls):
        if f.name in d and f.type in ("int", "int | None") and isinstance(d[f.name], float):
            if d[f.name] != int(d[f.name]):
                raise ValueError(f"{where}.{f.name} must be an integer, got {d[f.name]!r}")
            d[f.name] = int(d[f.name])
    return cls(**d)


@dataclass(frozen=True)
class RunConfig:
    name: str
    condition: str
    domain: DomainConfig
    abstraction: AbstractionConfig = field(default_factory=AbstractionConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    epsilon: EpsilonConfig = field(default_factory=EpsilonConfig)
    executor: ExecutorSettings = field(default_factory=ExecutorSettings)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    explore: ExploreConfig = field(default_factory=ExploreConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    seeds: tuple[int, ...] = (0,)
    transfer: TransferConfig | None = None
    output_dir: str = "outputs"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunConfig:
        _check(data, TOP_KEYS, "run config")
        condition = str(data.get("condition", "reprel_dfoci"))
        if condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}, got {condition!r}")
        training = _dc(TrainingConfig, data.get("training"), "training")
        transfer = None
        if data.get("transfer"):
            _check(data["transfer"], {"stages"}, "transfer")
            transfer = TransferConfig(
                tuple(
                    TransferStage.from_dict(s, training.total_steps)
                    for s in data["transfer"]["stages"]
                )
            )
        return cls(
            name=str(data["name"]),
            condition=condition,
            domain=DomainConfig.from_dict(data["domain"]),
            abstraction=AbstractionConfig.from_dict(data.get("abstraction") or {}),
            agent=_dc(AgentConfig, data.get("agent"), "agent"),
            epsilon=_dc(EpsilonConfig, data.get("epsilon"), "epsilon"),
            executor=_dc(ExecutorSettings, data.get("executor"), "executor"),
            training=training,
            logging=_dc(LoggingConfig, data.get("logging"), "logging"),
            explore=_dc(ExploreConfig, data.get("explore"), "explore"),
            verification=_dc(VerificationConfig, data.get("verification"), "verification"),
            llm=_dc(LLMConfig, data.get("llm"), "llm"),
            seeds=_seeds(data.get("seeds", [0])),
            transfer=transfer,
            output_dir=str(data.get("output_dir", "outputs")),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "condition": self.condition,
            "domain": self.domain.to_dict(),
            "abstraction": self.abstraction.to_dict(),
            "agent": vars(self.agent),
            "epsilon": vars(self.epsilon),
            "executor": vars(self.executor),
            "training": vars(self.training),
            "logging": vars(self.logging),
            "explore": vars(self.explore),
            "verification": vars(self.verification),
            "llm": vars(self.llm),
            "seeds": list(self.seeds),
            "output_dir": self.output_dir,
        }
        if self.transfer is not None:
            out["transfer"] = {"stages": [s.to_dict() for s in self.transfer.stages]}
        return out


def _seeds(value: Any) -> tuple[int, ...]:
    if isinstance(value, (int, float)):
        return (int(value),)
    return tuple(int(s) for s in value)


def parse_overrides(items: Sequence[str]) -> dict[str, Any]:
    """``["a.b=1", "seeds=[0,1]"]`` -> nested dict with Python-literal values."""
    result: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"override must look like key=value: {item!r}")
        key, raw = item.split("=", 1)
        # YAML spellings of booleans and null, which are not Python literals: without this
        # "false" would stay a non-empty string and count as true.
        if raw in YAML_WORDS:
            value: Any = YAML_WORDS[raw]
        else:
            try:
                value = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                value = raw
        node = result
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return result


def _merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _merge(dict(out[k]), v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path, overrides: Mapping[str, Any] | None = None) -> RunConfig:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if overrides:
        data = _merge(data, overrides)
    return RunConfig.from_dict(data)
