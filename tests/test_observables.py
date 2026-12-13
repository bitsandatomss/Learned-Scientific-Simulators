import numpy as np

from lss.ca import ElementaryCA, LifeLikeCA
from lss.observables import block_entropy_1d, macro_trajectory, macro_names


def test_entropy_bounds_and_constant_state():
    constant = np.zeros(128, dtype=np.uint8)
    assert block_entropy_1d(constant, 2) == 0.0
    rng = np.random.default_rng(0)
    noisy = rng.integers(0, 2, size=4096).astype(np.uint8)
    value = block_entropy_1d(noisy, 2)
    assert 0.9 < value <= 1.0


def test_macro_trajectory_shapes_1d_and_2d():
    eca = ElementaryCA(30)
    rng = np.random.default_rng(1)
    traj_1d = eca.run(eca.sample_states(3, 31, rng), 5)
    macro_1d = macro_trajectory(traj_1d, ndim=1)
    assert macro_1d.shape == (3, 6, len(macro_names(1)))

    life = LifeLikeCA("B3/S23")
    traj_2d = life.run(life.sample_states(2, 12, rng), 4)
    macro_2d = macro_trajectory(traj_2d, ndim=2)
    assert macro_2d.shape == (2, 5, len(macro_names(2)))
