from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

from lss.ca.base import CellularAutomaton


def _normalise_size(size: int | Sequence[int], ndim: int) -> tuple[int, ...]:
    if isinstance(size, int):
        return (size,) if ndim == 1 else (size, size)
    size = tuple(int(s) for s in size)
    if len(size) != ndim:
        raise ValueError(f"expected {ndim} size dimensions, got {len(size)}")
    return size


@dataclass
class TrajectorySet:
    states: np.ndarray
    system: str
    rule: int | str
    ndim: int
    density: float | tuple[float, float] = 0.5
    seed: int = 0
    metadata: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.states.shape[0])

    @property
    def steps(self) -> int:
        return int(self.states.shape[-1 - self.ndim]) - 1

    def to_torch(self, device: str | torch.device = "cpu") -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(self.states)).float().to(device)

    def subset(self, indices: np.ndarray | Sequence[int]) -> "TrajectorySet":
        return TrajectorySet(
            states=self.states[np.asarray(indices)],
            system=self.system,
            rule=self.rule,
            ndim=self.ndim,
            density=self.density,
            seed=self.seed,
            metadata=dict(self.metadata),
        )


@dataclass
class RuleBank:
    states: np.ndarray
    rules: list[int]
    system: str
    ndim: int
    density: float | tuple[float, float] = 0.5
    seed: int = 0
    metadata: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.rules)

    @property
    def steps(self) -> int:
        return int(self.states.shape[-1 - self.ndim]) - 1

    def index(self, rule: int) -> int:
        return self.rules.index(int(rule))

    def get(self, rule: int) -> TrajectorySet:
        return TrajectorySet(
            states=self.states[self.index(rule)],
            system=self.system,
            rule=int(rule),
            ndim=self.ndim,
            density=self.density,
            seed=self.seed,
            metadata=dict(self.metadata),
        )


def generate_trajectories(
    ca: CellularAutomaton,
    n: int,
    steps: int,
    size: int | Sequence[int],
    seed: int = 0,
    density: float | tuple[float, float] = 0.5,
    kind: str = "bernoulli",
) -> TrajectorySet:
    rng = np.random.default_rng(seed)
    grid = _normalise_size(size, ca.ndim)
    initial = ca.sample_states(n, grid, rng, density=density, kind=kind)
    states = ca.run(initial, steps)
    return TrajectorySet(
        states=states,
        system=ca.system_name,
        rule=ca.rule_id,
        ndim=ca.ndim,
        density=density,
        seed=seed,
        metadata={"size": grid, "steps": steps, "kind": kind},
    )


def generate_rule_bank(
    cas: Sequence[CellularAutomaton],
    n: int,
    steps: int,
    size: int | Sequence[int],
    seed: int = 0,
    density: float | tuple[float, float] = 0.5,
    kind: str = "bernoulli",
) -> RuleBank:
    if not cas:
        raise ValueError("at least one system is required")
    ndim = cas[0].ndim
    grid = _normalise_size(size, ndim)
    rng = np.random.default_rng(seed)
    initial = cas[0].sample_states(n, grid, rng, density=density, kind=kind)
    states = np.stack([ca.run(initial, steps) for ca in cas], axis=0)
    return RuleBank(
        states=states,
        rules=[int(ca.rule_id) for ca in cas],
        system=cas[0].system_name,
        ndim=ndim,
        density=density,
        seed=seed,
        metadata={"size": grid, "steps": steps, "kind": kind},
    )


def sample_window_batch(
    states: np.ndarray,
    ndim: int,
    rollout_k: int,
    batch_size: int,
    rng: np.random.Generator,
    rules: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if states.ndim == ndim + 2:
        n = states.shape[0]
        n_steps = states.shape[-1 - ndim]
        if n_steps <= rollout_k:
            raise ValueError("trajectory is shorter than rollout_k")
        idx = rng.integers(0, n, size=batch_size)
        t0 = rng.integers(0, n_steps - rollout_k, size=batch_size)
        x = states[idx, t0]
        targets = np.stack([states[idx, t0 + j] for j in range(1, rollout_k + 1)], axis=1)
        return x, targets, None
    if states.ndim == ndim + 3:
        n_rules, n = states.shape[0], states.shape[1]
        n_steps = states.shape[-1 - ndim]
        if n_steps <= rollout_k:
            raise ValueError("trajectory is shorter than rollout_k")
        ridx = rng.integers(0, n_rules, size=batch_size)
        idx = rng.integers(0, n, size=batch_size)
        t0 = rng.integers(0, n_steps - rollout_k, size=batch_size)
        x = states[ridx, idx, t0]
        targets = np.stack([states[ridx, idx, t0 + j] for j in range(1, rollout_k + 1)], axis=1)
        if rules is None:
            rule_ids = ridx.astype(np.int64)
        else:
            rule_ids = np.asarray(rules)[ridx].astype(np.int64)
        return x, targets, rule_ids
    raise ValueError(f"unsupported state array shape: {states.shape}")


def full_rollout_batch(states: np.ndarray, start: int = 0) -> tuple[np.ndarray, np.ndarray]:
    x = states[start]
    targets = states[start + 1 :]
    return x, targets
