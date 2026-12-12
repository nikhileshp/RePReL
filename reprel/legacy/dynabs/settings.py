"""Every setting of the modular loop in one frozen object.

The first block holds the values the new code decides with. The second block holds the
remaining values of the settings table in ``results/data_driven/CODE_MAP.md`` (section 3).
They belong to statistical tests and to summary variables, which the new code does not use;
they are kept here so that one object records every value an earlier result depended on.
"""

from __future__ import annotations

from dataclasses import dataclass

# The two ways to treat a tie between variables that could each explain a conflict.
WAIT, LLM = "wait", "llm"
# Data-only tie rules (Box World follow-up): add every suspect of a tie also seen in an
# earlier round, or the suspect with the fewest distinct values in the log.
PERSIST, COARSEST = "persist2", "coarsest"
TIE_BREAKS = (WAIT, LLM, PERSIST, COARSEST)
# How candidate DBNs are ranked: by the abstraction and DBN shares (``reprel.legacy.dynabs.score``),
# by the earlier count of open groups (``evaluate.rank``), or by a penalised likelihood
# (``reprel.legacy.dynabs.likelihood``, the ranking of stochastic logs).
SHARES, GROUPS, LIKELIHOOD = "shares", "groups", "likelihood"
SCORINGS = (SHARES, GROUPS, LIKELIHOOD)
# Which candidate round 0 trains (see Settings.round0).
ROUND0 = ("first", "largest_kept")
# Initialization of each round's learner (see Settings.warm_start).
WARM_STARTS = ("none", "projection", "offline")
# Exploration schedule of each round's learner (see Settings.round_schedule).
ROUND_SCHEDULES = ("domain", "fitted", "steps")
# Whether the exploration schedule restarts with every learner (see Settings.epsilon_schedule).
EPSILON_SCHEDULES = ("restart", "global")
# How edges are added and removed (see Settings.refinement).
EXACT, EPSILON, STOCHASTIC = "exact", "epsilon", "stochastic"
REFINEMENTS = (EXACT, EPSILON, STOCHASTIC)
# The refinements that decide with information quantities (``reprel.legacy.dynabs.epsilon``).
INFORMATION = (EPSILON, STOCHASTIC)


@dataclass(frozen=True)
class Settings:
    """Settings of evaluate, update and the round loop.

    Attributes:
        min_support: Independent pairs of trajectories a conflict, and the evidence for a
            missing edge, must have before anything is done about it.
        tie_break: ``"wait"`` adds nothing for a tie; ``"llm"`` asks the LLM to pick.
        remove_edges: Remove an unsupported edge when the model test still passes without it.
        removal_min_varied: An unsupported edge is removed only if the rows compared two
            values of its parent, the other parents and the action being equal, in at least
            this many groups. 0 asks for nothing beyond the model test.
        full_state: Use the pair-level rule: every pair of rows with different outcomes is
            compared over the full ground state, and an edge is added only for a pair that
            differs in exactly one variable, which is in scope. Needs rows that recorded
            the out-of-scope part. Off: the earlier rule, which compares rows in scope only.
        edge_check: Run the edge check and act on the missing edges it finds.
        k_candidates: Different starting DBNs asked of a generator, per operator.
        generate_temperature: Sampling temperature of the calls that propose DBNs. Above
            zero, so that repeated calls can give different DBNs.
        max_generate_calls: Most calls per operator while fewer than ``k_candidates``
            different DBNs have been given.
        tie_temperature: Sampling temperature of a tie-break call.
        round_limit: Most rounds of one run.
        patience: Rounds in a row that change no edge before the run stops (1: the first).
        round0: Candidate trained in round 0: ``"first"`` in order, or ``"largest_kept"``,
            the one whose DBN keeps the most variables (the first of equal ones; the first
            when none keeps any).
        check_interval: Feed a log in order and decide every this many environment steps;
            ``None`` decides once, on the whole log.
        steps_per_round: Environment steps of the training run of one round.
        in_scope_only: Use only the rows in which the operator's precondition holds.
        joint_search: Rows per outcome searched for tie sets (the value the existing code
            uses for its search of the closest pair).
        scoring: ``"shares"`` ranks candidates by :mod:`reprel.legacy.dynabs.score`; ``"groups"``
            by the earlier count of open groups, then kept variables, then edges;
            ``"likelihood"`` by a penalised (BIC) likelihood of the log
            (:mod:`reprel.legacy.dynabs.likelihood`), the ranking of stochastic logs.
        round_schedule: ``"domain"``: each round's learner uses the domain's schedule.
            ``"fitted"``: the round is first trained with the domain's schedule only to count
            its episodes (same seeds, nothing logged), then the logged learner is trained
            with the fitted schedule for that count (:mod:`reprel.legacy.dynabs.fitted`).
            ``"steps"``: exploration falls linearly with the round's environment steps,
            reaching 0.01 at 80% of ``steps_per_round``, then held; no counting run.
        warm_start: ``"none"``: a fresh learner each round. ``"projection"``: unseen keys
            start from the previous round's Q-row of their projection (when the new kept set
            contains the old one, per operator). ``"offline"``: batch Q-learning over every
            recorded training step of earlier rounds, ``warm_sweeps`` sweeps, before the
            round (:mod:`reprel.legacy.dynabs.warm`).
        warm_sweeps: Sweeps of the offline warm start.
        refinement: ``"exact"``: edges are added for proven pairs and removed when the target
            is a function of the other parents (the rules of the model test and the edge
            check). ``"epsilon"``: the same decisions stated with conditional mutual
            information and the tolerance ``epsilon`` (:mod:`reprel.legacy.dynabs.epsilon`); at
            ``epsilon = 0`` on a deterministic log they are the exact rules.
            ``"stochastic"``: the epsilon rules with Miller-Madow bias-corrected CMI and
            entropies, a removal residual that leaves out what no variable explains, no tie
            rules, and logs whose (state, action) have several outcomes accepted instead of
            stopping the run (:mod:`reprel.legacy.dynabs.epsilon`). Needs ``scoring="likelihood"``.
        epsilon: Tolerance of ``refinement="epsilon"`` and ``"stochastic"``, in nats.
        step_replay: With the offline warm start, replay updates after every online update:
            this many steps drawn uniformly from every step recorded so far (D), keyed under
            the current abstraction, on their own generator (:mod:`reprel.legacy.dynabs.warm`).
            0 (the default): none, as before.
        epsilon_schedule: ``"restart"`` (the default, as before): every learner (each
            iteration and the final training) starts the domain's schedule at its first
            episode. ``"global"``: the schedule continues across learners, counted in
            training episodes since the run began (needs the offline warm start and the
            domain's round schedule).
        refine: Feed each iteration's log to the update (the default). Off: the starting
            DBNs are kept unchanged (a frozen-abstraction control); iterations, rebuilds and
            stopping run as usual, so the run stops at ``patience`` iterations without change.
    """

    min_support: int = 2
    tie_break: str = WAIT
    remove_edges: bool = False
    removal_min_varied: int = 0
    full_state: bool = True
    edge_check: bool = True
    k_candidates: int = 1
    generate_temperature: float = 0.7
    max_generate_calls: int = 6
    tie_temperature: float = 0.0
    round_limit: int = 10
    patience: int = 1
    round0: str = "first"
    check_interval: int | None = None
    steps_per_round: int = 100_000
    in_scope_only: bool = True
    joint_search: int = 300
    scoring: str = SHARES
    round_schedule: str = "domain"
    warm_start: str = "none"
    warm_sweeps: int = 10
    refinement: str = EXACT
    epsilon: float = 0.0
    step_replay: int = 0
    epsilon_schedule: str = "restart"
    refine: bool = True

    # ---- recorded only: tests and summary variables, not used in any decision here ----
    # Rows the independence test needed before it could choose a variable.
    min_test_rows: int = 50
    # Level of the independence test, its permutations and its repeated draws.
    test_level: float = 0.05
    permutations: int = 1000
    draws: int = 5
    # Two G statistics closer than this counted as a tie.
    g_tie: float = 1e-9
    # Rows a value needed in a group to count for the old coverage.
    coverage_min_rows: int = 5
    # Cap of the summary variable that counted other objects, and its on-cell rule.
    count_cap: int = 3
    on_cell: str = "required"
    # Most variables the per-target blame loop added, and the largest group of variables
    # that cannot change alone in the brute-force answer key.
    max_added: int = 3
    max_group: int = 3
    # Share of trajectories held out by the score.
    held_out: float = 0.2

    def __post_init__(self) -> None:
        """Reject values the code cannot act on."""
        if self.tie_break not in TIE_BREAKS:
            raise ValueError(f"tie_break must be one of {TIE_BREAKS}, got {self.tie_break!r}")
        if self.scoring not in SCORINGS:
            raise ValueError(f"scoring must be one of {SCORINGS}, got {self.scoring!r}")
        if self.min_support < 1:
            raise ValueError("min_support must be at least 1")
        if self.round_limit < 1 or self.k_candidates < 1:
            raise ValueError("round_limit and k_candidates must be at least 1")
        if self.patience < 1:
            raise ValueError("patience must be at least 1")
        if self.round_schedule not in ROUND_SCHEDULES:
            raise ValueError(
                f"round_schedule must be one of {ROUND_SCHEDULES}, got {self.round_schedule!r}"
            )
        if self.warm_start not in WARM_STARTS:
            raise ValueError(f"warm_start must be one of {WARM_STARTS}, got {self.warm_start!r}")
        if self.warm_sweeps < 1:
            raise ValueError(f"warm_sweeps must be at least 1, got {self.warm_sweeps}")
        if self.round0 not in ROUND0:
            raise ValueError(f"round0 must be one of {ROUND0}, got {self.round0!r}")
        if self.check_interval is not None and self.check_interval < 1:
            raise ValueError("check_interval must be positive or None")
        if self.refinement not in REFINEMENTS:
            raise ValueError(f"refinement must be one of {REFINEMENTS}, got {self.refinement!r}")
        if self.epsilon < 0:
            raise ValueError(f"epsilon must be at least 0, got {self.epsilon}")
        if self.step_replay < 0:
            raise ValueError(f"step_replay must be at least 0, got {self.step_replay}")
        if self.epsilon_schedule not in EPSILON_SCHEDULES:
            raise ValueError(f"epsilon_schedule must be one of {EPSILON_SCHEDULES}, "
                             f"got {self.epsilon_schedule!r}")  # fmt: skip
        if (self.step_replay or self.epsilon_schedule == "global") and self.warm_start != "offline":
            raise ValueError("step_replay and a global epsilon schedule need warm_start='offline'")
        if self.epsilon_schedule == "global" and self.round_schedule != "domain":
            raise ValueError("a global epsilon schedule needs round_schedule='domain'")
        if self.refinement in INFORMATION and not self.full_state:
            raise ValueError(
                f"refinement={self.refinement!r} compares rows over the full ground state"
            )
        if self.refinement in INFORMATION and self.min_support != 1:
            # The tolerance takes the place of a support count (stage 1); under the
            # stochastic refinement the bias correction does, not a count of trajectory pairs.
            raise ValueError(f"refinement={self.refinement!r} acts on one pair (min_support=1)")
        if self.refinement == STOCHASTIC and self.scoring != LIKELIHOOD:
            # Conflicts, which the other rankings count, are everywhere in a stochastic log.
            raise ValueError("refinement='stochastic' ranks by scoring='likelihood'")


# The settings of the frozen loop of the earlier experiments (gate 0): support two, a check
# every 1,000 steps, waiting on ties, no removal, no edge check, and rows compared over the
# variables in scope only (the earlier loop did not look at the rest of the ground state).
FROZEN = Settings(
    min_support=2,
    tie_break=WAIT,
    remove_edges=False,
    edge_check=False,
    check_interval=1000,
    full_state=False,
    scoring=GROUPS,
)
