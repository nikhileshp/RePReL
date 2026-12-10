import numpy as np
import pytest

from reprel.core.atoms import Atom, Literal
from reprel.core.domain import make_domain
from reprel.core.state import State
from reprel.domains.taxi import TaxiConfig, TaxiDomain
from reprel.domains.taxi_layouts import EIGHT, LAYOUTS, parse_layout


def A(text: str) -> Atom:
    return Atom.parse(text)


# ---------------------------------------------------------------- layouts
def test_parse_layout_cells_depots_and_walls() -> None:
    grid = parse_layout("wwwww\nwR Gw\nw w w\nwwwww\n")
    assert grid.height == 2 and grid.width == 3
    assert grid.free_cells == {(0, 0), (0, 1), (0, 2), (1, 0), (1, 2)}
    assert grid.depots == {"R": (0, 0), "G": (0, 2)}
    assert grid.is_blocked((1, 1))
    assert grid.is_blocked((-1, 0))
    assert grid.is_blocked((0, 3))


def test_eight_layout_matches_paper_dimensions() -> None:
    grid = LAYOUTS["eight"]
    assert (grid.height, grid.width) == (8, 8)
    assert set(grid.depots) == {"R", "G", "B", "Y"}
    assert grid.depots["R"] == (0, 0) and grid.depots["G"] == (0, 7)
    assert grid.depots["Y"] == (7, 0) and grid.depots["B"] == (7, 5)


# ---------------------------------------------------------------- instances
def reset(num_passengers: int = 1, seed: int = 0, **kw: object) -> tuple[TaxiDomain, State]:
    dom = TaxiDomain(TaxiConfig(num_passengers=num_passengers, **kw))  # type: ignore[arg-type]
    return dom, dom.reset(np.random.default_rng(seed))


def test_reset_creates_passengers_with_distinct_pickup_and_destination() -> None:
    dom, s = reset(num_passengers=3)
    assert s.objects_of_type("passenger") == ("p1", "p2", "p3")
    depots = {f"l_{r}_{c}" for r, c in dom.grid.depots.values()}
    for p in ("p1", "p2", "p3"):
        (at,) = [a for a in s.atoms_with("at") if a.args[0] == p]
        (dest,) = s.atoms_with("dest") & {a for a in s.atoms if a.args[0] == p}
        assert at.args[1] in depots and dest.args[1] in depots
        assert at.args[1] != dest.args[1]
        assert not s.holds(A(f"delivered({p})"))
        assert not s.holds(A(f"in({p},taxi)"))


def test_reset_places_taxi_on_a_free_non_depot_cell() -> None:
    dom, s = reset()
    (taxi_at,) = [a for a in s.atoms_with("at") if a.args[0] == "taxi"]
    r, c = (int(x) for x in taxi_at.args[1].split("_")[1:])
    assert (r, c) in dom.grid.free_cells
    assert (r, c) not in dom.grid.depots.values()


def test_reset_is_deterministic_per_seed() -> None:
    _, a = reset(num_passengers=2, seed=42)
    _, b = reset(num_passengers=2, seed=42)
    _, c = reset(num_passengers=2, seed=43)
    assert a == b
    assert a != c


def test_wall_atoms_match_layout() -> None:
    dom, s = reset()
    # top-left corner of the eight layout: north and west blocked, east/south open
    assert s.holds(A("wall(l_0_0,north)")) and s.holds(A("wall(l_0_0,west)"))
    assert not s.holds(A("wall(l_0_0,east)")) and not s.holds(A("wall(l_0_0,south)"))
    # column 3, rows 0-2 is an internal wall column in 'eight': l_0_2 cannot go east
    assert s.holds(A("wall(l_0_2,east)"))
    assert not s.holds(A("wall(l_3_2,east)"))
    assert "l_0_3" not in {o.name for o in s.objects}


def test_goal_and_success() -> None:
    dom, s = reset(num_passengers=2)
    expected = {Literal.parse("delivered(p1)"), Literal.parse("delivered(p2)")}
    assert dom.goal(s) == frozenset(expected)
    assert not dom.is_success(s)
    done = s.with_atoms(add=[A("delivered(p1)"), A("delivered(p2)")])
    assert dom.is_success(done)


# ---------------------------------------------------------------- dynamics helpers
def place(dom: TaxiDomain, s: State, taxi: str, p1_at: str | None, p1_dest: str) -> State:
    atoms = {a for a in s.atoms if a.pred == "wall"}
    atoms.add(A(f"at(taxi,{taxi})"))
    atoms.add(A(f"dest(p1,{p1_dest})"))
    if p1_at is not None:
        atoms.add(A(f"at(p1,{p1_at})"))
    return State(frozenset(atoms), s.objects)


def test_move_changes_taxi_location_with_step_cost() -> None:
    dom, s0 = reset()
    s = place(dom, s0, "l_2_2", "l_0_0", "l_7_0")
    rng = np.random.default_rng(0)
    t = dom.step(s, "north", rng)
    assert t.next_state.holds(A("at(taxi,l_1_2)")) and not t.next_state.holds(A("at(taxi,l_2_2)"))
    assert t.reward == pytest.approx(-0.1)
    assert not t.done
    assert s.holds(A("at(taxi,l_2_2)"))  # input not mutated


def test_blocked_move_keeps_position_without_extra_penalty() -> None:
    dom, s0 = reset()
    s = place(dom, s0, "l_0_0", "l_7_0", "l_0_7")
    t = dom.step(s, "north", np.random.default_rng(0))
    assert t.next_state == s
    assert t.reward == pytest.approx(-0.1)


def test_pickup_at_passenger_location_boards_passenger() -> None:
    dom, s0 = reset()
    s = place(dom, s0, "l_0_0", "l_0_0", "l_7_0")
    t = dom.step(s, "pickup", np.random.default_rng(0))
    assert t.next_state.holds(A("in(p1,taxi)"))
    assert not t.next_state.holds(A("at(p1,l_0_0)"))
    assert t.reward == pytest.approx(9.9)


def test_pickup_away_from_passenger_is_penalised() -> None:
    dom, s0 = reset()
    s = place(dom, s0, "l_0_1", "l_0_0", "l_7_0")
    t = dom.step(s, "pickup", np.random.default_rng(0))
    assert t.next_state == s
    assert t.reward == pytest.approx(-1.1)


def test_pickup_while_carrying_is_penalised() -> None:
    dom, s0 = reset(num_passengers=2)
    s = place(dom, s0, "l_0_0", None, "l_7_0").with_atoms(
        add=[A("in(p1,taxi)"), A("at(p2,l_0_0)"), A("dest(p2,l_7_5)")]
    )
    t = dom.step(s, "pickup", np.random.default_rng(0))
    assert t.next_state == s
    assert t.reward == pytest.approx(-1.1)


def test_pickup_with_shared_depot_boards_lowest_index_passenger() -> None:
    dom, s0 = reset(num_passengers=2)
    s = place(dom, s0, "l_0_0", "l_0_0", "l_7_0").with_atoms(
        add=[A("at(p2,l_0_0)"), A("dest(p2,l_7_5)")]
    )
    t = dom.step(s, "pickup", np.random.default_rng(0))
    assert t.next_state.holds(A("in(p1,taxi)"))
    assert t.next_state.holds(A("at(p2,l_0_0)"))
    assert not t.next_state.holds(A("in(p2,taxi)"))


def test_pickup_skips_delivered_passenger_at_same_cell() -> None:
    dom, s0 = reset(num_passengers=2)
    s = place(dom, s0, "l_7_0", "l_7_0", "l_7_0").with_atoms(
        add=[A("delivered(p1)"), A("at(p2,l_7_0)"), A("dest(p2,l_0_0)")]
    )
    t = dom.step(s, "pickup", np.random.default_rng(0))
    assert t.next_state.holds(A("in(p2,taxi)"))
    assert not t.next_state.holds(A("in(p1,taxi)"))


def test_dropoff_at_destination_delivers_and_ends_episode() -> None:
    dom, s0 = reset()
    s = place(dom, s0, "l_7_0", None, "l_7_0").with_atoms(add=[A("in(p1,taxi)")])
    t = dom.step(s, "dropoff", np.random.default_rng(0))
    assert t.next_state.holds(A("delivered(p1)"))
    assert t.next_state.holds(A("at(p1,l_7_0)"))
    assert not t.next_state.holds(A("in(p1,taxi)"))
    assert t.reward == pytest.approx(19.9)
    assert t.done and dom.is_success(t.next_state)


def test_dropoff_elsewhere_or_empty_is_penalised() -> None:
    dom, s0 = reset()
    carrying = place(dom, s0, "l_3_3", None, "l_7_0").with_atoms(add=[A("in(p1,taxi)")])
    t = dom.step(carrying, "dropoff", np.random.default_rng(0))
    assert t.next_state == carrying and t.reward == pytest.approx(-1.1)
    empty = place(dom, s0, "l_7_0", "l_0_0", "l_7_0")
    t2 = dom.step(empty, "dropoff", np.random.default_rng(0))
    assert t2.next_state == empty and t2.reward == pytest.approx(-1.1)


def test_episode_not_done_until_all_passengers_delivered() -> None:
    dom, s0 = reset(num_passengers=2)
    s = place(dom, s0, "l_7_0", None, "l_7_0").with_atoms(
        add=[A("in(p1,taxi)"), A("at(p2,l_0_0)"), A("dest(p2,l_7_5)")]
    )
    t = dom.step(s, "dropoff", np.random.default_rng(0))
    assert t.next_state.holds(A("delivered(p1)"))
    assert not t.done


def test_registered_with_config_kwargs() -> None:
    dom = make_domain("taxi", num_passengers=2, max_steps=50, layout="five")
    assert isinstance(dom, TaxiDomain)
    assert dom.cfg.num_passengers == 2 and dom.max_steps == 50
    assert (dom.grid.height, dom.grid.width) == (5, 5)
    assert dom.actions == ("north", "south", "west", "east", "pickup", "dropoff")


def test_rewards_are_configurable() -> None:
    dom, s0 = reset(step_reward=-1.0, pickup_reward=0.0, illegal_reward=-5.0)
    s = place(dom, s0, "l_0_0", "l_0_0", "l_7_0")
    assert dom.step(s, "pickup", np.random.default_rng(0)).reward == pytest.approx(-1.0)
    assert dom.step(s, "dropoff", np.random.default_rng(0)).reward == pytest.approx(-6.0)


def test_random_rollout_preserves_state_invariants() -> None:
    dom = TaxiDomain(TaxiConfig(num_passengers=3))
    rng = np.random.default_rng(5)
    s = dom.reset(rng)
    free = {f"l_{r}_{c}" for r, c in dom.grid.free_cells}
    for _ in range(500):
        s = dom.step(s, dom.actions[int(rng.integers(dom.n_actions))], rng).next_state
        taxi_at = [a for a in s.atoms_with("at") if a.args[0] == "taxi"]
        assert len(taxi_at) == 1 and taxi_at[0].args[1] in free
        assert len(s.atoms_with("in")) <= 1
        for p in s.objects_of_type("passenger"):
            located = [a for a in s.atoms_with("at") if a.args[0] == p]
            aboard = s.holds(A(f"in({p},taxi)"))
            assert len(located) + int(aboard) == 1


def test_grid_is_hashable() -> None:
    assert hash(LAYOUTS["eight"]) == hash(parse_layout(EIGHT))


def test_config_rejects_non_positive_passenger_count() -> None:
    with pytest.raises(ValueError):
        TaxiConfig(num_passengers=0)


# ------------------------------------------------------------------ distinct pickup depots
# ``distinct_pickups`` is an optional start-state rule: no two passengers wait at the same
# depot. It is off by default, and the default placement must stay exactly as it was.
def _reset_atoms(dom: TaxiDomain, seed: int, count: int) -> list[list[str]]:
    """The first ``count`` start states for ``seed``, each as sorted atom texts, walls left out."""
    # one generator for all resets, so the states are consecutive draws from one stream
    rng = np.random.default_rng(seed)
    return [sorted(str(a) for a in dom.reset(rng).atoms if a.pred != "wall") for _ in range(count)]


def test_default_resets_are_those_of_the_reference_commit() -> None:
    """With the option off, ``reset`` draws exactly the start states it drew before.

    The expected states were stored at the reference commit, before the option was added,
    so earlier results remain reproducible seed for seed.
    """
    import json
    from pathlib import Path

    golden = json.loads((Path(__file__).parent / "data" / "golden_resets.json").read_text())
    # each key is "<number of passengers>:<seed>"; its value is the first 20 start states
    for key, expected in golden.items():
        n, seed = (int(x) for x in key.split(":"))
        assert _reset_atoms(TaxiDomain(num_passengers=n), seed, 20) == expected


# From one passenger up to four, the number of depots.
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_distinct_pickups_never_share_a_depot_and_differ_from_the_destination(n: int) -> None:
    """With the option on, every passenger waits at a depot of its own, not its destination."""
    dom = TaxiDomain(num_passengers=n, distinct_pickups=True)
    rng = np.random.default_rng(n)
    # 1000 start states per passenger count
    for _ in range(1000):
        s = dom.reset(rng)
        # where each passenger waits and where it wants to go
        pick = {a.args[0]: a.args[1] for a in s.atoms_with("at") if a.args[0] != "taxi"}
        dest = {a.args[0]: a.args[1] for a in s.atoms_with("dest")}
        # n passengers occupy n different depots
        assert len(set(pick.values())) == n
        # nobody starts at its own destination (that would be a delivered passenger)
        assert all(pick[p] != dest[p] for p in pick)


def test_distinct_pickups_with_more_passengers_than_depots_is_an_error() -> None:
    """Five passengers cannot wait at four depots without sharing; the error gives both numbers."""
    with pytest.raises(ValueError, match=r"5.*4"):
        TaxiDomain(num_passengers=5, distinct_pickups=True)
    TaxiDomain(num_passengers=5)  # allowed when depots may be shared


# ------------------------------------------------------------------ slipping moves
# ``slip_prob`` is Dietterich's (2000) stochastic Taxi: a move goes to a perpendicular
# direction with that probability (half each side). Off by default, and then the step must
# draw nothing from the generator, so earlier runs keep their random streams.
def _open_cell(dom: TaxiDomain, s: State) -> str:
    """A free cell with no wall on any side, so every direction really moves the taxi."""
    walled = {a.args[0] for a in s.atoms_with("wall")}
    return sorted(f"l_{r}_{c}" for r, c in dom.grid.free_cells if f"l_{r}_{c}" not in walled)[0]


def _taxi_cell(s: State) -> str:
    (at,) = [a for a in s.atoms_with("at") if a.args[0] == "taxi"]
    return at.args[1]


def test_default_move_draws_no_random_numbers() -> None:
    dom, s0 = reset()
    s = place(dom, s0, _open_cell(dom, s0), "l_0_0", "l_7_0")
    rng = np.random.default_rng(3)
    before = rng.bit_generator.state
    for action in ("north", "south", "west", "east"):
        dom.step(s, action, rng)
    assert rng.bit_generator.state == before


def test_slip_frequencies_follow_slip_prob() -> None:
    dom, s0 = reset(slip_prob=0.2)
    cell = _open_cell(dom, s0)
    s = place(dom, s0, cell, "l_0_0", "l_7_0")
    r, c = (int(x) for x in cell.split("_")[1:])
    north, west, east = f"l_{r - 1}_{c}", f"l_{r}_{c - 1}", f"l_{r}_{c + 1}"
    rng = np.random.default_rng(0)
    n = 20000
    ends = [_taxi_cell(dom.step(s, "north", rng).next_state) for _ in range(n)]
    assert set(ends) == {north, west, east}  # never backwards, never stays
    assert ends.count(north) / n == pytest.approx(0.8, abs=0.015)
    assert ends.count(west) / n == pytest.approx(0.1, abs=0.01)
    assert ends.count(east) / n == pytest.approx(0.1, abs=0.01)


def test_slip_into_wall_keeps_position_with_step_cost() -> None:
    dom, s0 = reset(slip_prob=1.0)
    # l_0_0 has walls north and west: "south" always slips east or west, and west is a wall.
    s = place(dom, s0, "l_0_0", "l_7_0", "l_0_7")
    rng = np.random.default_rng(0)
    outcomes = {_taxi_cell(dom.step(s, "south", rng).next_state) for _ in range(200)}
    assert outcomes == {"l_0_0", "l_0_1"}
    t = dom.step(s, "south", np.random.default_rng(0))
    assert t.reward == pytest.approx(-0.1)


def test_pickup_and_dropoff_never_slip() -> None:
    dom, s0 = reset(slip_prob=1.0)
    s = place(dom, s0, "l_0_0", "l_0_0", "l_7_0")
    t = dom.step(s, "pickup", np.random.default_rng(0))
    assert t.next_state.holds(A("in(p1,taxi)")) and _taxi_cell(t.next_state) == "l_0_0"


def test_slipping_rollout_preserves_state_invariants() -> None:
    dom = TaxiDomain(TaxiConfig(num_passengers=3, slip_prob=0.2))
    rng = np.random.default_rng(7)
    s = dom.reset(rng)
    free = {f"l_{r}_{c}" for r, c in dom.grid.free_cells}
    for _ in range(500):
        s = dom.step(s, dom.actions[int(rng.integers(dom.n_actions))], rng).next_state
        taxi_at = [a for a in s.atoms_with("at") if a.args[0] == "taxi"]
        assert len(taxi_at) == 1 and taxi_at[0].args[1] in free
        assert {a.pred for a in s.atoms} <= set(dom.predicates)


def test_slip_prob_from_config_kwargs_and_validated() -> None:
    assert make_domain("taxi", slip_prob=0.2).cfg.slip_prob == pytest.approx(0.2)
    with pytest.raises(ValueError):
        TaxiConfig(slip_prob=1.5)
    with pytest.raises(ValueError):
        TaxiConfig(slip_prob=-0.1)


# ------------------------------------------------------------------ fickle passengers
# ``fickle_prob`` is Dietterich's (2000) Fickle Taxi: on the taxi's first move off the pickup
# cell with the passenger aboard, the passenger changes destination with that probability.
# ``dest-fixed(p)`` records that this chance has been used, so the step stays Markov.
def _boarded(dom: TaxiDomain, s0: State, cell: str, dest: str) -> State:
    """p1 has just boarded on ``cell`` (taxi there) and wants to go to ``dest``."""
    s = place(dom, s0, cell, cell, dest)
    return dom.step(s, "pickup", np.random.default_rng(0)).next_state


def _dest(s: State, p: str = "p1") -> str:
    (d,) = [a.args[1] for a in s.atoms_with("dest") if a.args[0] == p]
    return d


def test_default_domain_declares_no_fickle_predicate_and_draws_nothing() -> None:
    dom, s0 = reset()
    assert "dest-fixed" not in dom.predicates and not dom.fickle
    s = _boarded(dom, s0, "l_0_0", "l_7_0")
    rng = np.random.default_rng(3)
    before = rng.bit_generator.state
    t = dom.step(s, "east", rng)
    assert rng.bit_generator.state == before
    assert not t.next_state.atoms_with("dest-fixed")


def test_fickle_domain_declares_the_predicate_on_the_instance_only() -> None:
    dom, _ = reset(fickle_prob=0.3)
    assert dom.predicates["dest-fixed"] == ("passenger",)
    assert "dest-fixed" not in TaxiDomain.predicates


def test_first_move_away_fixes_the_destination_and_may_change_it() -> None:
    dom, s0 = reset(fickle_prob=1.0)
    s = _boarded(dom, s0, "l_0_0", "l_7_0")
    assert not s.holds(A("dest-fixed(p1)"))
    t = dom.step(s, "east", np.random.default_rng(0))
    assert t.next_state.holds(A("dest-fixed(p1)"))
    depots = {f"l_{r}_{c}" for r, c in dom.grid.depots.values()}
    assert _dest(t.next_state) in depots - {"l_7_0"}  # always a different depot
    assert t.reward == pytest.approx(-0.1)  # changing its mind costs nothing extra


def test_blocked_move_on_the_pickup_cell_is_not_moving_away() -> None:
    dom, s0 = reset(fickle_prob=1.0)
    s = _boarded(dom, s0, "l_0_0", "l_7_0")  # l_0_0: walls north and west
    t = dom.step(s, "north", np.random.default_rng(0))
    assert t.next_state == s


def test_passenger_changes_its_mind_at_most_once() -> None:
    dom, s0 = reset(fickle_prob=1.0)
    s = dom.step(_boarded(dom, s0, "l_0_0", "l_7_0"), "east", np.random.default_rng(0))
    changed = s.next_state
    rng = np.random.default_rng(1)
    for action in ("west", "east", "west", "south"):  # back over the pickup cell and on
        changed = dom.step(changed, action, rng).next_state
        assert _dest(changed) == _dest(s.next_state)


def test_change_of_mind_frequency_follows_fickle_prob() -> None:
    dom, s0 = reset(fickle_prob=0.3)
    s = _boarded(dom, s0, "l_0_0", "l_7_0")
    rng = np.random.default_rng(0)
    n = 20000
    dests = [_dest(dom.step(s, "east", rng).next_state) for _ in range(n)]
    assert dests.count("l_7_0") / n == pytest.approx(0.7, abs=0.015)
    others = sorted({d for d in dests if d != "l_7_0"})
    assert len(others) == 3
    for d in others:  # uniform over the three other depots
        assert dests.count(d) / n == pytest.approx(0.1, abs=0.01)


def test_moves_without_a_rider_never_fix_anything() -> None:
    dom, s0 = reset(fickle_prob=1.0)
    s = place(dom, s0, "l_0_0", "l_7_0", "l_0_7")
    t = dom.step(s, "east", np.random.default_rng(0))
    assert not t.next_state.atoms_with("dest-fixed")
    assert _dest(t.next_state) == "l_0_7"


def test_fickle_taxi_rollout_delivers_and_keeps_invariants() -> None:
    # Dietterich's Fickle Taxi: slips and changes of mind together.
    dom = TaxiDomain(TaxiConfig(num_passengers=3, slip_prob=0.2, fickle_prob=0.3))
    rng = np.random.default_rng(11)
    s = dom.reset(rng)
    for _ in range(3000):
        t = dom.step(s, dom.actions[int(rng.integers(dom.n_actions))], rng)
        s = t.next_state
        assert {a.pred for a in s.atoms} <= set(dom.predicates)
        for p in s.objects_of_type("passenger"):
            assert len([a for a in s.atoms_with("dest") if a.args[0] == p]) == 1
            if s.holds(A(f"delivered({p})")):
                assert s.holds(A(f"dest-fixed({p})"))
        if t.done:
            s = dom.reset(rng)


def test_fickle_prob_from_config_kwargs_and_validated() -> None:
    assert make_domain("taxi", fickle_prob=0.3).cfg.fickle_prob == pytest.approx(0.3)
    with pytest.raises(ValueError):
        TaxiConfig(fickle_prob=1.5)
    with pytest.raises(ValueError):
        TaxiConfig(fickle_prob=-0.1)
