import numpy as np
import pytest

from reprel.abstraction import make_abstraction
from reprel.agents import AgentPool, ConstantSchedule, QLearningAgent, RandomAgent
from reprel.core.atoms import Atom
from reprel.core.domain import Transition
from reprel.core.state import State
from reprel.domains.taxi import TaxiConfig, TaxiDomain
from reprel.domains.taxi_planning import make_taxi_planner
from reprel.execution import (
    EpisodeResult,
    ExecutorConfig,
    ExplorationCollector,
    FlatExecutor,
    RePReLExecutor,
    evaluate,
    train,
)
from reprel.logging.transitions import TransitionLogger, read_transitions
from reprel.planning.operators import Goal, OperatorInstance
from reprel.planning.planner import Planner, PlanningFailure


def make_executor(n: int = 1, layout: str = "five", **cfg: object) -> RePReLExecutor:
    dom = TaxiDomain(TaxiConfig(num_passengers=n, layout=layout, max_steps=200))
    return RePReLExecutor(
        domain=dom,
        planner=make_taxi_planner(terminal_reward=10.0),
        abstraction=make_abstraction("dfoci", spec="taxi", signature=dom.predicates),
        pool=AgentPool(lambda: QLearningAgent(dom.n_actions, alpha=0.1, gamma=0.95)),
        config=ExecutorConfig(**cfg),  # type: ignore[arg-type]
    )


def test_random_episode_terminates_at_max_steps_and_counts_steps() -> None:
    ex = make_executor()
    ex.pool = AgentPool(lambda: RandomAgent(ex.domain.n_actions))
    res = ex.run_episode(np.random.default_rng(0), epsilon=1.0, learn=False)
    assert isinstance(res, EpisodeResult)
    assert res.env_steps <= 200
    assert res.success or res.env_steps == 200


def test_operator_step_budget_triggers_replanning() -> None:
    ex = make_executor(max_operator_steps=5, replan_on_timeout=True, max_replans=3)
    ex.pool = AgentPool(lambda: RandomAgent(ex.domain.n_actions))
    res = ex.run_episode(np.random.default_rng(0), epsilon=1.0, learn=False)
    assert res.subtask_failures >= 1
    assert res.replans == min(res.subtask_failures, 3)
    assert res.env_steps <= 5 * (3 + 1) + 5  # stops after the last allowed replan's budget


def test_already_satisfied_operators_are_skipped() -> None:
    ex = make_executor(n=2)
    rng = np.random.default_rng(3)
    s = ex.domain.reset(rng)
    s = s.with_atoms(add=[Atom.parse("delivered(p1)")])
    ex.pool = AgentPool(lambda: RandomAgent(ex.domain.n_actions))
    res = ex.run_episode(rng, epsilon=1.0, learn=False, initial_state=s)
    assert [op for op in res.operators_run] == ["pickup(p2)", "drop(p2)"] or res.env_steps == 200


def test_learning_only_updates_the_active_operator_agent() -> None:
    ex = make_executor(max_operator_steps=3, replan_on_timeout=False)
    rng = np.random.default_rng(0)
    ex.run_episode(rng, epsilon=1.0, learn=True)
    # only pickup ran (3 random steps, no replanning) -> only the pickup agent has keys
    assert ex.pool.get("pickup").n_keys > 0
    assert ex.pool.get("drop").n_keys == 0


def test_reprel_learns_one_passenger_taxi_quickly() -> None:
    ex = make_executor()
    rng = np.random.default_rng(0)
    history = train(
        ex,
        rng,
        total_steps=15_000,
        eval_every=5_000,
        eval_episodes=20,
        eval_epsilon=0.0,
        schedule=ConstantSchedule(0.2),
    )
    final = history[-1]
    assert final.env_steps >= 15_000
    assert final.eval.success_rate >= 0.9
    assert final.eval.return_mean > 20.0


def test_transfer_to_more_passengers_without_reset_keeps_success() -> None:
    ex = make_executor()
    rng = np.random.default_rng(1)
    train(
        ex,
        rng,
        total_steps=30_000,
        eval_every=30_000,
        eval_episodes=10,
        eval_epsilon=0.0,
        schedule=ConstantSchedule(0.2),
    )
    bigger = TaxiDomain(TaxiConfig(num_passengers=3, layout="five", max_steps=300))
    transferred = RePReLExecutor(bigger, ex.planner, ex.abstraction, ex.pool, ex.config)
    fresh = RePReLExecutor(
        bigger,
        ex.planner,
        ex.abstraction,
        AgentPool(lambda: QLearningAgent(bigger.n_actions, alpha=0.1, gamma=0.95)),
        ex.config,
    )
    with_transfer = evaluate(transferred, np.random.default_rng(2), episodes=10, epsilon=0.0)
    without = evaluate(fresh, np.random.default_rng(2), episodes=10, epsilon=0.0)
    assert with_transfer.success_rate >= 0.8
    assert with_transfer.success_rate > without.success_rate
    assert with_transfer.return_mean > without.return_mean


def test_executor_logs_full_ground_transitions(tmp_path: object) -> None:
    ex = make_executor()
    ex.pool = AgentPool(lambda: RandomAgent(ex.domain.n_actions))
    path = f"{tmp_path}/t.parquet"
    with TransitionLogger(path, run_id="x", seed=0) as logger:
        res = ex.run_episode(np.random.default_rng(0), epsilon=1.0, learn=False, logger=logger)
    rows = read_transitions(path)
    assert len(rows) == res.env_steps
    assert rows[0].operator == "pickup" and rows[0].args == ("p1",)
    assert any(a.pred == "wall" for a in rows[0].state.atoms)


def test_exploration_collector_writes_per_operator_data(tmp_path: object) -> None:
    dom = TaxiDomain(TaxiConfig(num_passengers=2, layout="five", max_steps=100))
    collector = ExplorationCollector(dom, make_taxi_planner(), max_operator_steps=20)
    path = f"{tmp_path}/explore.parquet"
    stats = collector.collect(np.random.default_rng(0), episodes=5, path=path)
    rows = read_transitions(path)
    assert stats["transitions"] == len(rows) > 0
    assert {r.operator for r in rows} <= {"pickup", "drop"}
    assert stats["episodes"] == 5


def test_flat_executor_runs_and_learns_a_little() -> None:
    dom = TaxiDomain(TaxiConfig(num_passengers=1, layout="five", max_steps=100))
    flat = FlatExecutor(dom, QLearningAgent(dom.n_actions, alpha=0.1, gamma=0.95))
    rng = np.random.default_rng(0)
    before = evaluate(flat, np.random.default_rng(9), episodes=10, epsilon=0.0)
    history = train(
        flat,
        rng,
        total_steps=40_000,
        eval_every=40_000,
        eval_episodes=10,
        eval_epsilon=0.0,
        schedule=ConstantSchedule(0.3),
    )
    assert history[-1].eval.return_mean > before.return_mean
    assert history[-1].eval.success_rate > 0.5


def test_evaluate_reports_steps_to_success_only_for_successes() -> None:
    ex = make_executor()
    ex.pool = AgentPool(lambda: RandomAgent(ex.domain.n_actions))
    res = evaluate(ex, np.random.default_rng(0), episodes=5, epsilon=1.0)
    assert 0.0 <= res.success_rate <= 1.0
    if res.success_rate == 0.0:
        assert np.isnan(res.mean_steps_to_success)
    else:
        assert res.mean_steps_to_success <= 200
    with pytest.raises(ValueError):
        evaluate(ex, np.random.default_rng(0), episodes=0, epsilon=0.0)


# ------------------------------------------------------------------ review findings
class DoneOnPickup(TaxiDomain):
    """Environment that ends the episode as soon as a passenger boards."""

    def step(self, state: State, action: str, rng: np.random.Generator) -> Transition:
        tr = super().step(state, action, rng)
        if len(tr.next_state.atoms_with("in")) > 0:
            return type(tr)(tr.next_state, tr.reward, True, tr.info)
        return tr


class AlwaysPickup(RandomAgent):
    def act(self, key, rng, epsilon):  # type: ignore[no-untyped-def]
        return 4  # "pickup"


def test_episode_stops_when_env_is_done_even_if_operators_remain() -> None:
    dom = DoneOnPickup(TaxiConfig(num_passengers=2, layout="five", max_steps=500))
    ex = RePReLExecutor(
        dom,
        make_taxi_planner(),
        make_abstraction("none"),
        AgentPool(lambda: AlwaysPickup(dom.n_actions)),
    )
    rng = np.random.default_rng(0)
    s = ex.domain.reset(rng)
    (p1_at,) = [a for a in s.atoms_with("at") if a.args[0] == "p1"]
    (taxi_at,) = [a for a in s.atoms_with("at") if a.args[0] == "taxi"]
    s = s.with_atoms(add=[Atom("at", ("taxi", p1_at.args[1]))], remove=[taxi_at])
    res = ex.run_episode(rng, epsilon=0.0, learn=False, initial_state=s)
    assert res.env_steps == 1
    assert res.operators_run == ("pickup(p1)",)


class FailingPlanner(Planner):
    def plan(self, state: State, goal: Goal) -> list[OperatorInstance]:
        raise PlanningFailure("nope")


def test_planning_failure_is_counted_and_train_does_not_spin_forever() -> None:
    dom = TaxiDomain(TaxiConfig(num_passengers=1, layout="five"))
    ex = RePReLExecutor(
        dom,
        FailingPlanner(),
        make_abstraction("none"),
        AgentPool(lambda: RandomAgent(dom.n_actions)),
    )
    res = ex.run_episode(np.random.default_rng(0), epsilon=1.0, learn=False)
    assert res.planning_failures == 1 and res.env_steps == 0
    with pytest.raises(RuntimeError, match="zero"):
        train(
            ex,
            np.random.default_rng(0),
            total_steps=100,
            eval_every=100,
            eval_episodes=1,
            eval_epsilon=0.0,
            schedule=ConstantSchedule(0.1),
        )


def test_evaluation_does_not_advance_training_episode_ids() -> None:
    ex = make_executor()
    ex.pool = AgentPool(lambda: RandomAgent(ex.domain.n_actions))
    before = ex.episode_counter
    evaluate(ex, np.random.default_rng(0), episodes=3, epsilon=1.0)
    assert ex.episode_counter == before
    ex.run_episode(np.random.default_rng(0), epsilon=1.0, learn=True)
    assert ex.episode_counter == before + 1


def test_train_is_deterministic_for_a_seed() -> None:
    def run() -> list[tuple[int, float]]:
        ex = make_executor()
        history = train(
            ex,
            np.random.default_rng(42),
            total_steps=3_000,
            eval_every=1_000,
            eval_episodes=3,
            eval_epsilon=0.0,
            schedule=ConstantSchedule(0.3),
        )
        return [(p.env_steps, p.eval.return_mean) for p in history]

    assert run() == run()
    assert len(run()) >= 3


# ------------------------------------------------------------------ failure on precondition break
# The tests below cover the executor option ``fail_on_precondition_break``: a step after
# which the active operator has not completed and its precondition no longer holds ends the
# subtask as failed, with a penalty, and the executor asks the planner again. They use the
# made-up Grabber domain, where one ``grab`` takes the lowest-numbered item under the hand.
class _AlwaysGrab:
    """Agent that always presses ``grab`` and records what the executor tells it."""

    # AgentPool sums this attribute to report table sizes; this agent has no table
    n_keys = 0

    def __init__(self) -> None:
        """Start with an empty record of updates."""
        # one (reward, terminal) pair per learning update received from the executor
        self.updates: list[tuple[float, bool]] = []

    def act(self, key: object, rng: np.random.Generator, epsilon: float) -> int:
        """Choose ``grab`` whatever the state key, the generator and epsilon are."""
        return 2  # index of "grab" in Grabber.actions

    def update(
        self, key: object, action: int, reward: float, next_key: object, *, terminal: bool
    ) -> None:
        """Learn nothing; only keep the reward and the terminal flag that were passed."""
        self.updates.append((reward, terminal))


def _grabber_case(
    fixed_plan: bool, **cfg: object
) -> tuple[RePReLExecutor, State, _AlwaysGrab]:
    """Hand, i1 and i2 all on x3. With ``fixed_plan`` the planner always asks for get(i2),
    so the first ``grab`` takes i1: the wrong item."""
    from tests.synthetic_domains import Grabber, GrabberPlanner

    class _SecondOnly(GrabberPlanner):
        """Planner that ignores the state and always plans to fetch and store i2."""

        def plan(self, state: State, goal: Goal) -> list[OperatorInstance]:
            """Return the same two-operator plan for every state."""
            return [self.get.instantiate(("i2",)), self.put.instantiate(("i2",))]

    # episodes are cut off after 40 steps
    dom = Grabber(n_items=2, max_steps=40)
    # the start state described in the docstring, with the objects of a regular state
    start = State(
        frozenset(Atom.parse(t) for t in ("at(m1,x4)", "at(hand,x3)", "at(i1,x3)", "at(i2,x3)")),
        dom.reset(np.random.default_rng(0)).objects,
    )
    agent = _AlwaysGrab()
    planner = _SecondOnly(terminal_reward=10.0) if fixed_plan else GrabberPlanner(10.0)
    # the pool hands the same recording agent to every operator; the full state is the key
    # and ``cfg`` holds the executor options under test
    ex = RePReLExecutor(
        domain=dom,
        planner=planner,
        abstraction=make_abstraction("none"),
        pool=AgentPool(lambda: agent),  # type: ignore[arg-type,return-value]
        config=ExecutorConfig(**cfg),  # type: ignore[arg-type]
    )
    return ex, start, agent


def test_without_the_option_a_wrong_grab_does_not_end_the_subtask() -> None:
    """Default behaviour is unchanged: taking the wrong item is an ordinary step."""
    ex, start, agent = _grabber_case(fixed_plan=True)
    res = ex.run_episode(np.random.default_rng(0), epsilon=0.0, learn=True, initial_state=start)
    # first update: the environment reward (-1 step, +5 grab) and a non-terminal step
    assert agent.updates[0] == (4.0, False)
    # no failure is counted; get(i2) stays active to the step limit, since i1 is held and
    # every further grab is illegal
    assert res.subtask_failures == 0 and res.env_steps == 40


def test_wrong_grab_fails_the_subtask_with_env_reward_plus_negative_terminal() -> None:
    """With the option on, the wrong grab ends get(i2) as failed and the learner is told."""
    ex, start, agent = _grabber_case(fixed_plan=True, fail_on_precondition_break=True)
    res = ex.run_episode(np.random.default_rng(0), epsilon=0.0, learn=True, initial_state=start)
    assert agent.updates[0] == (4.0 - 10.0, True)  # env +4 for the grab, failure -10, terminal
    assert res.subtask_failures >= 1


def test_repeated_failures_are_bounded_by_max_replans() -> None:
    """A plan that keeps failing cannot loop for ever: the episode ends at ``max_replans``."""
    ex, start, _ = _grabber_case(fixed_plan=True, fail_on_precondition_break=True, max_replans=3)
    res = ex.run_episode(np.random.default_rng(0), epsilon=0.0, learn=True, initial_state=start)
    # every replan asks for get(i2) again while i1 is held, so each step fails at once
    # one step before the first failure-triggered replan and one after each of the three
    # replans: 4 steps and 4 failures
    assert (res.env_steps, res.subtask_failures, res.replans) == (4, 4, 3)
    # +4 for the grab that took i1, then three illegal grabs at -3 each; the failure
    # penalty goes to the learner only
    assert res.env_return == pytest.approx(4.0 - 3.0 * 3)  # environment return is unchanged


def test_failure_with_no_replans_left_ends_the_episode() -> None:
    """With ``max_replans=0`` the first failure ends the episode after a single step."""
    ex, start, _ = _grabber_case(fixed_plan=True, fail_on_precondition_break=True, max_replans=0)
    res = ex.run_episode(np.random.default_rng(0), epsilon=0.0, learn=True, initial_state=start)
    assert (res.env_steps, res.subtask_failures, res.replans) == (1, 1, 0)


def test_after_a_failure_the_real_planner_continues_until_the_step_limit() -> None:
    """With the real planner the same start produces no failure at all.

    The planner asks for i1 first, so the grab that takes i1 is the right one. The option
    does not penalise steps that merely make no progress.
    """
    ex, start, _ = _grabber_case(fixed_plan=False, fail_on_precondition_break=True)
    res = ex.run_episode(np.random.default_rng(0), epsilon=0.0, learn=True, initial_state=start)
    # get(i1) succeeds on the first grab; put(i1) never completes for an agent that only grabs
    assert res.env_steps == 40 and res.subtask_failures == 0
