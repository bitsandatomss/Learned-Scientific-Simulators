from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np


class CellularAutomaton(ABC):
    ndim: int = 1
    system_name: str = "ca"
    num_rules: int = 1

    @abstractmethod
    def step(self, state: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @property
    @abstractmethod
    def rule_id(self) -> int:
        raise NotImplementedError

    @property
    def description(self) -> str:
        return f"{self.system_name}:{self.rule_id}"

    def run(self, state: np.ndarray, steps: int, record: bool = True) -> np.ndarray:
        state = np.asarray(state, dtype=np.uint8)
        unbatched = state.ndim == self.ndim
        if unbatched:
            state = state[None]
        if state.ndim != self.ndim + 1:
            raise ValueError(f"expected {self.ndim} or {self.ndim + 1} dimensions, got {state.ndim}")
        if record:
            out = np.empty((state.shape[0], steps + 1) + state.shape[1:], dtype=np.uint8)
            out[:, 0] = state
            cur = state
            for t in range(steps):
                cur = self.step(cur)
                out[:, t + 1] = cur
            if unbatched:
                return out[0]
            return out
        cur = state
        for _ in range(steps):
            cur = self.step(cur)
        return cur[0] if unbatched else cur

    def _draw_density(
        self,
        n: int,
        rng: np.random.Generator,
        density: float | tuple[float, float],
    ) -> np.ndarray:
        if isinstance(density, (tuple, list)):
            lo, hi = float(density[0]), float(density[1])
            return rng.uniform(lo, hi, size=n)
        return np.full(n, float(density), dtype=np.float64)

    def _bernoulli_states(
        self,
        n: int,
        size: tuple[int, ...],
        rng: np.random.Generator,
        density: float | tuple[float, float],
    ) -> np.ndarray:
        d = self._draw_density(n, rng, density)
        shape = (n,) + size
        probs = d.reshape((n,) + (1,) * len(size))
        return (rng.random(shape) < probs).astype(np.uint8)

    def _seed_states(
        self,
        n: int,
        size: tuple[int, ...],
        rng: np.random.Generator,
        radius: int = 1,
    ) -> np.ndarray:
        out = np.zeros((n,) + size, dtype=np.uint8)
        for i in range(n):
            center = tuple(rng.integers(0, s) for s in size)
            slices = tuple(slice(max(0, c - radius), min(s, c + radius + 1)) for c, s in zip(center, size))
            out[i][slices] = 1
        return out

    def sample_states(
        self,
        n: int,
        size: Sequence[int] | int,
        rng: np.random.Generator,
        density: float | tuple[float, float] = 0.5,
        kind: str = "bernoulli",
    ) -> np.ndarray:
        if isinstance(size, int):
            size = (size,) if self.ndim == 1 else (size, size)
        size = tuple(int(s) for s in size)
        if len(size) != self.ndim:
            raise ValueError(f"expected {self.ndim} size dimensions, got {len(size)}")
        if kind == "bernoulli":
            return self._bernoulli_states(n, size, rng, density)
        if kind in {"seed", "single_seed"}:
            return self._seed_states(n, size, rng)
        raise ValueError(f"unknown initial-condition kind: {kind}")
