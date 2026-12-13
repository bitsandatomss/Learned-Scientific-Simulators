import numpy as np

from lss.ca import ElementaryCA, LifeLikeCA


def test_rule_90_is_neighbor_xor():
    ca = ElementaryCA(90)
    rng = np.random.default_rng(0)
    state = ca.sample_states(4, 63, rng, density=0.5)
    expected = np.roll(state, 1, axis=-1) ^ np.roll(state, -1, axis=-1)
    np.testing.assert_array_equal(ca.step(state), expected)


def test_elementary_truth_table_matches_rule_bits():
    ca = ElementaryCA(30)
    expected = np.array([(30 >> i) & 1 for i in range(8)], dtype=np.uint8)
    np.testing.assert_array_equal(ca.table, expected)
    state = np.array([[0, 0, 1, 1, 1, 0, 0]], dtype=np.uint8)
    assert ca.step(state).shape == state.shape


def test_life_blinker_period_two():
    ca = LifeLikeCA("B3/S23")
    state = np.zeros((9, 9), dtype=np.uint8)
    state[3:6, 4] = 1
    one = ca.step(state)
    two = ca.step(one)
    np.testing.assert_array_equal(two, state)
    assert one.sum() == 3


def test_life_glider_translates_after_four_steps():
    ca = LifeLikeCA("B3/S23")
    state = np.zeros((20, 20), dtype=np.uint8)
    state[8, 9] = 1
    state[9, 10] = 1
    state[10, 8:11] = 1
    cur = state.copy()
    for _ in range(4):
        cur = ca.step(cur)
    expected = np.roll(np.roll(state, 1, axis=0), 1, axis=1)
    np.testing.assert_array_equal(cur, expected)
