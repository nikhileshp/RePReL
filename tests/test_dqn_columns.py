"""dqn.encode_columns: tuple keys with column names, locations relative to the agent."""

import numpy as np

from reprel.agents.dqn import COORD_SCALE, DQNAgent, encode, encode_columns

NAMES = ["at(P,Location)", "at(agent,Location)", "direction(axe_1,Dir)",
         "at(Sticks,Location)", "p_offset"]


def key(agent: str, target: str, sticks: tuple[str, ...] = ("l_0_0",)) -> tuple:
    return ("pick", ((target,),), ((agent,),), (("north",),),
            tuple((s,) for s in sticks), (1, -2))


def vec(k: tuple, vocab: dict[str, int]) -> np.ndarray:
    return encode_columns(k, 256, vocab, NAMES)


def test_same_offset_same_input_apart_from_agent_cell() -> None:
    vocab: dict[str, int] = {}
    a = vec(key("l_2_2", "l_3_4", ("l_1_1",)), vocab)
    b = vec(key("l_5_5", "l_6_7", ("l_4_4",)), vocab)
    agent = {vocab["agent|cx"], vocab["agent|cy"]}
    rest = [i for i in range(256) if i not in agent]
    assert np.array_equal(a[rest], b[rest])  # hammer at (+1, +2), sticks at (-1, -1) in both
    assert a[vocab["agent|cx"]] == 3 / COORD_SCALE and b[vocab["agent|cx"]] == 6 / COORD_SCALE


def test_offsets_and_no_absolute_location_tokens() -> None:
    vocab: dict[str, int] = {}
    x = vec(key("l_2_2", "l_3_4"), vocab)
    assert x[vocab["1|()|0|dx"]] == 1 / COORD_SCALE
    assert x[vocab["1|()|0|dy"]] == 2 / COORD_SCALE
    assert not any("l_" in t for t in vocab)
    # columns without a location keep the old tokens
    assert x[vocab["3|('north',)"]] == 1.0 and x[vocab["5|on"]] == 1.0


def test_name_free_column_ranked_by_distance() -> None:
    vocab: dict[str, int] = {}
    x = vec(key("l_0_0", "l_7_7", ("l_5_5", "l_0_1", "l_2_0")), vocab)
    assert x[vocab["4|n3"]] == 1.0
    assert (x[vocab["4|()|0|dx"]], x[vocab["4|()|0|dy"]]) == (0.0, 1 / COORD_SCALE)
    assert x[vocab["4|()|1|dx"]] == 2 / COORD_SCALE
    assert x[vocab["4|()|2|dx"]] == 5 / COORD_SCALE


def test_without_agent_column_falls_back() -> None:
    names = [n for n in NAMES if n != "at(agent,Location)"]
    k = ("pick", ((("l_3_4",),)), (("north",),), (("l_0_0",),), (1, -2))
    v1: dict[str, int] = {}
    v2: dict[str, int] = {}
    assert np.array_equal(encode_columns(k, 128, v1, names),
                          encode(k, 128, vocab=v2, relative=True))


def test_agent_without_columns_unchanged() -> None:
    k = key("l_2_2", "l_3_4")
    plain = DQNAgent(5, dim=128, vocab=True, relative=True, seed=0)
    named = DQNAgent(5, dim=128, vocab=True, relative=True, seed=0, columns={"pick": NAMES})
    assert np.array_equal(plain._x(k), encode(k, 128, vocab={}, relative=True))
    assert not np.array_equal(plain._x(k), named._x(k))
