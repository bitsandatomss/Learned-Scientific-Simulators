from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import ndimage

from lss.ca.base import CellularAutomaton


def _binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p))


def _entropy_from_codes(codes: np.ndarray, alphabet: int, normalizer: float = 1.0) -> float:
    counts = np.bincount(codes.astype(np.int64).ravel(), minlength=alphabet)
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-(p * np.log2(p)).sum() / normalizer)


def block_entropy_1d(state: np.ndarray, block: int = 2) -> float:
    x = np.asarray(state, dtype=np.uint8)
    length = (x.shape[-1] // block) * block
    if length == 0:
        return 0.0
    trimmed = x[..., :length].reshape(x.shape[:-1] + (length // block, block))
    weights = 1 << np.arange(block, dtype=np.int64)
    codes = (trimmed.astype(np.int64) * weights).sum(axis=-1)
    return _entropy_from_codes(codes, 1 << block, normalizer=float(block))


def spatial_correlation_1d(state: np.ndarray, lag: int = 1) -> float:
    x = np.asarray(state, dtype=np.float64)
    if x.shape[-1] <= lag:
        return 0.0
    a = x[..., :-lag].ravel()
    b = x[..., lag:].ravel()
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    if denom <= 0.0:
        return 0.0
    return float((a * b).sum() / denom)


def domain_wall_density(state: np.ndarray) -> float:
    x = np.asarray(state, dtype=np.uint8)
    return float((x != np.roll(x, 1, axis=-1)).mean())


def local_entropy_2d(state: np.ndarray, radius: int = 1) -> float:
    x = np.asarray(state, dtype=np.uint8)
    offsets = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)]
    code = np.zeros_like(x, dtype=np.int64)
    for i, (dy, dx) in enumerate(offsets):
        code |= (np.roll(np.roll(x, dy, axis=-2), dx, axis=-1).astype(np.int64) << i)
    return _entropy_from_codes(code, 1 << len(offsets), normalizer=float(len(offsets)))


def component_features_2d(state: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(state, dtype=np.uint8)
    structure = np.ones((3, 3), dtype=np.uint8)
    labels, n = ndimage.label(x, structure=structure)
    area = float(x.size)
    if n == 0:
        return 0.0, 0.0, 0.0
    sizes = np.bincount(labels.ravel())[1:]
    return float(n / area), float(sizes.max() / area), float(sizes.mean() / area)


def activity(prev: np.ndarray, cur: np.ndarray) -> float:
    return float((np.asarray(prev) != np.asarray(cur)).mean())


MACRO_NAMES_1D = [
    "density",
    "entropy2",
    "entropy4",
    "corr1",
    "corr2",
    "domain_walls",
    "activity",
]

MACRO_NAMES_2D = [
    "density",
    "entropy3x3",
    "components",
    "largest_component",
    "mean_component",
    "activity",
]


def macro_state_1d(state: np.ndarray) -> np.ndarray:
    x = np.asarray(state, dtype=np.uint8)
    return np.array(
        [
            float(x.mean()),
            block_entropy_1d(x, 2),
            block_entropy_1d(x, 4),
            spatial_correlation_1d(x, 1),
            spatial_correlation_1d(x, 2),
            domain_wall_density(x),
        ],
        dtype=np.float32,
    )


def macro_state_2d(state: np.ndarray) -> np.ndarray:
    x = np.asarray(state, dtype=np.uint8)
    comp, largest, mean_comp = component_features_2d(x)
    return np.array(
        [
            float(x.mean()),
            local_entropy_2d(x, 1),
            comp,
            largest,
            mean_comp,
        ],
        dtype=np.float32,
    )


def macro_names(ndim: int) -> list[str]:
    return list(MACRO_NAMES_1D if ndim == 1 else MACRO_NAMES_2D)


def _macro_one_state(state: np.ndarray) -> np.ndarray:
    if state.ndim == 1:
        return macro_state_1d(state)
    if state.ndim == 2:
        return macro_state_2d(state)
    raise ValueError(f"unsupported state shape: {state.shape}")


def macro_trajectory(states: np.ndarray, ndim: int | None = None) -> np.ndarray:
    """Compute macro features for a trajectory.

    Parameters
    ----------
    states:
        Either ``(T, *grid)`` or ``(B, T, *grid)``.
    ndim:
        1 or 2. Required to disambiguate a 3-D input.

    Returns
    -------
    np.ndarray
        ``(T, F)`` or ``(B, T, F)``.
    """
    arr = np.asarray(states)
    if ndim is None:
        if arr.ndim == 2:
            ndim = 1
        elif arr.ndim == 4:
            ndim = 2
        else:
            raise ValueError("ndim is required for 3-D trajectories")
    unbatched = arr.ndim == ndim + 1
    if unbatched:
        arr = arr[None]
    if arr.ndim != ndim + 2:
        raise ValueError(f"unsupported trajectory shape: {arr.shape} for ndim={ndim}")

    b, t = arr.shape[0], arr.shape[1]
    feats = []
    prev = arr[:, 0]
    for step in range(t):
        cur = arr[:, step]
        values = []
        for i in range(b):
            values.append(_macro_one_state(cur[i]))
        base = np.stack(values, axis=0)
        act = np.array([0.0 if step == 0 else activity(prev[i], cur[i]) for i in range(b)], dtype=np.float32)
        base = np.concatenate([base, act[:, None]], axis=1)
        feats.append(base)
        prev = cur
    out = np.stack(feats, axis=1)
    return out[0] if unbatched else out


def _damage_distances(
    ca: CellularAutomaton,
    state: np.ndarray,
    steps: int,
    rng: np.random.Generator,
    trials: int,
) -> np.ndarray:
    arr = np.asarray(state, dtype=np.uint8)
    if arr.ndim == ca.ndim:
        arr = arr[None]
    distances = []
    for _ in range(trials):
        pert = arr.copy()
        flat = pert.reshape(pert.shape[0], -1)
        flip_idx = rng.integers(0, flat.shape[1], size=flat.shape[0])
        flat[np.arange(flat.shape[0]), flip_idx] ^= 1
        a = ca.run(arr, steps)
        b = ca.run(pert, steps)
        diff = (a != b).mean(axis=tuple(range(2, a.ndim)))
        distances.append(diff)
    return np.stack(distances, axis=0)


def estimate_damage(distances: np.ndarray) -> dict[str, float]:
    arr = np.asarray(distances, dtype=np.float64)
    mean_d = arr.mean(axis=tuple(range(arr.ndim - 1)))
    growth = np.log(mean_d + 1.0 / (mean_d.shape[0] + 1.0))
    mask = (mean_d > 0.001) & (mean_d < 0.25)
    if mask.sum() >= 3:
        t = np.arange(mean_d.shape[0])[mask]
        log_slope = float(np.polyfit(t, growth[mask], 1)[0])
    else:
        log_slope = 0.0
    linear_mask = (mean_d > 0.01) & (mean_d < 0.5)
    if linear_mask.sum() >= 3:
        t = np.arange(mean_d.shape[0])[linear_mask]
        velocity = float(np.polyfit(t, mean_d[linear_mask], 1)[0])
    else:
        velocity = 0.0
    above = np.flatnonzero(mean_d >= 0.1)
    horizon = int(above[0]) if above.size else int(mean_d.shape[0])
    tail = mean_d[-min(10, mean_d.shape[0]):]
    return {
        "damage_log_slope": max(0.0, log_slope),
        "damage_velocity": max(0.0, velocity),
        "damage_horizon": horizon,
        "damage_saturation": float(tail.mean()),
    }


def period_detection(ca: CellularAutomaton, state: np.ndarray, max_steps: int = 256) -> tuple[int, int]:
    arr = np.asarray(state, dtype=np.uint8)
    if arr.ndim == ca.ndim:
        arr = arr[None]
    periods = []
    transients = []
    for sample in arr:
        seen: dict[bytes, int] = {}
        cur = sample.copy()
        period = 0
        transient = max_steps
        for t in range(max_steps + 1):
            key = cur.tobytes()
            if key in seen:
                transient = seen[key]
                period = t - transient
                break
            seen[key] = t
            cur = ca.step(cur)
        periods.append(period)
        transients.append(transient)
    return int(np.median(periods)), int(np.median(transients))


def classify_regime(damage_saturation: float, damage_horizon: int, entropy: float, period: int) -> str:
    if period > 0 and period <= 8 and damage_saturation < 0.02:
        return "fixed/periodic"
    if damage_saturation < 0.02:
        return "weakly sensitive"
    if damage_saturation >= 0.2 and damage_horizon <= 12 and entropy >= 0.55:
        return "chaotic"
    if damage_saturation >= 0.05:
        return "complex/critical"
    return "weakly sensitive"


def exact_properties(
    ca: CellularAutomaton,
    size: int | Sequence[int] = 128,
    steps: int = 96,
    seed: int = 1234,
    trials: int = 6,
    n_samples: int = 4,
) -> dict[str, float | int | str]:
    rng = np.random.default_rng(seed)
    if isinstance(size, int):
        size = (size,) if ca.ndim == 1 else (size, size)
    state = ca.sample_states(n_samples, size, rng, density=0.5)
    traj = ca.run(state, steps)
    macro = macro_trajectory(traj, ndim=ca.ndim)
    damage = _damage_distances(ca, state, steps, rng, trials)
    damage_stats = estimate_damage(damage)
    period, transient = period_detection(ca, state, max_steps=min(256, steps * 2))
    macro_final = macro[:, -1].mean(axis=0)
    names = macro_names(ca.ndim)
    density_i = names.index("density")
    entropy_name = "entropy4" if ca.ndim == 1 else "entropy3x3"
    entropy_i = names.index(entropy_name)
    activity_i = names.index("activity")
    entropy = float(macro_final[entropy_i])
    result: dict[str, float | int | str] = {
        "system": ca.system_name,
        "rule": ca.rule_id,
        "description": ca.description,
        "ndim": ca.ndim,
        "damage_log_slope": damage_stats["damage_log_slope"],
        "damage_velocity": damage_stats["damage_velocity"],
        "damage_horizon": damage_stats["damage_horizon"],
        "damage_saturation": damage_stats["damage_saturation"],
        "period": period,
        "transient": transient,
        "entropy": entropy,
        "density": float(macro_final[density_i]),
        "activity": float(macro_final[activity_i]),
        "regime": classify_regime(damage_stats["damage_saturation"], damage_stats["damage_horizon"], entropy, period),
    }
    result.update(ca.complexity_features())
    return result
