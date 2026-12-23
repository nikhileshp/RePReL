"""What the round loop needs to know about one domain, in one record.

A per-domain file (``reprel/dynabs/taxi.py`` for Taxi) builds a :class:`Problem`: the
simulator and planner, the lifting hints, the operators, how a subtask is rewarded and
ends, how the learner is trained, and where the starting DBNs and the prompt text are.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from reprel.abstraction.nodes import NodeSet, build_node_sets
from reprel.agents.schedules import EpsilonSchedule
from reprel.core.domain import Domain
from reprel.legacy.data_driven.rows import DomainHints
from reprel.execution.executor import ExecutorConfig
from reprel.planning.planner import Planner
from reprel.legacy.verification.feedback import PromptText

from .rows import NodeLifter


@dataclass(frozen=True)
class Problem:
    """One domain set up for the loop.

    Attributes:
        name: Name of the domain.
        domain: The simulator. Only ``reset`` and ``step`` are used; no state is set.
        planner: The planner; its operator specs are the operators.
        hints: How actions are lifted (see ``DomainHints``).
        executor: Subtask reward and failure rule of the learner.
        alpha: Learning rate of the Q-learner.
        gamma: Discount of the Q-learner.
        schedule: Share of random actions per training episode.
        eval_every: Environment steps between evaluations during training.
        eval_episodes: Episodes per evaluation.
        eval_epsilon: Share of random actions in an evaluation.
        dbn_dir: Folder with one starting DBN file per operator, or ``None``.
        prompt_dir: Folder with the hand-written prompt text, or ``None``.
        lift_actions: The learner's actions are renamed by the operator's roles, as the key
            and the log rename objects (see ``reprel.legacy.dynabs.actions``).
    """

    name: str
    domain: Domain
    planner: Planner
    hints: DomainHints
    executor: ExecutorConfig
    alpha: float
    gamma: float
    schedule: EpsilonSchedule
    eval_every: int
    eval_episodes: int
    eval_epsilon: float
    dbn_dir: Path | None = None
    prompt_dir: Path | None = None
    lift_actions: bool = False

    @property
    def operators(self) -> tuple[str, ...]:
        """Names of the planner's operators."""
        return tuple(spec.name for spec in self.planner.operator_specs)

    def node_sets(self) -> dict[str, NodeSet]:
        """The full node set of every operator, from the existing node generator."""
        return build_node_sets(self.domain, self.planner.operator_specs)

    def lifters(self, node_sets: Mapping[str, NodeSet]) -> dict[str, NodeLifter]:
        """One lifter per operator, with the learner's subtask reward and failure rule."""
        return {
            spec.name: NodeLifter(
                self.domain, spec, node_sets[spec.name], self.executor.semantics, self.hints
            )
            for spec in self.planner.operator_specs
        }

    def prompts(self) -> dict[str, PromptText]:
        """Prompt text per operator from ``prompt_dir``.

        Files, as the existing loader expects them: ``<name>_rules.txt`` and
        ``<name>_<operator>.txt`` (both required), ``<name>_predicates.txt`` (optional).
        """
        if self.prompt_dir is None:
            raise ValueError(f"no prompt folder is set for domain {self.name!r}")
        folder = Path(self.prompt_dir)
        rules = (folder / f"{self.name}_rules.txt").read_text(encoding="utf-8")
        glossary = folder / f"{self.name}_predicates.txt"
        predicates = glossary.read_text(encoding="utf-8") if glossary.exists() else ""
        return {
            operator: PromptText(
                rules,
                (folder / f"{self.name}_{operator}.txt").read_text(encoding="utf-8"),
                predicates,
            )
            for operator in self.operators
        }
