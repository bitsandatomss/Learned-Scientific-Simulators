from __future__ import annotations

import numpy as np

from lss.ca.base import CellularAutomaton


LANDMARK_RULES = {
    0: "null",
    30: "chaotic",
    54: "complex",
    90: "nested",
    110: "complex",
    124: "complex",
    137: "complex",
    150: "chaotic",
    184: "traffic",
    193: "complex",
    250: "traffic",
    255: "solid",
}


class ElementaryCA(CellularAutomaton):
    ndim = 1
    system_name = "eca"
    num_rules = 256

    def __init__(self, rule: int):
        rule = int(rule)
        if not 0 <= rule <= 255:
            raise ValueError("elementary CA rule must be in [0, 255]")
        self.rule = rule

    @property
    def rule_id(self) -> int:
        return self.rule

    @property
    def description(self) -> str:
        label = LANDMARK_RULES.get(self.rule)
        return f"ECA rule {self.rule}" + (f" ({label})" if label else "")

    @property
    def table(self) -> np.ndarray:
        return np.array([(self.rule >> i) & 1 for i in range(8)], dtype=np.uint8)

    def step(self, state: np.ndarray) -> np.ndarray:
        x = np.asarray(state, dtype=np.uint8)
        left = np.roll(x, 1, axis=-1)
        right = np.roll(x, -1, axis=-1)
        idx = (left << 2) | (x << 1) | right
        return self.table[idx]

    def sample_states(
        self,
        n: int,
        size: int | tuple[int, ...],
        rng: np.random.Generator,
        density: float | tuple[float, float] = 0.5,
        kind: str = "bernoulli",
    ) -> np.ndarray:
        return super().sample_states(n, size, rng, density=density, kind=kind)

    def lookup_entropy(self) -> float:
        p = float(self.table.mean())
        if p <= 0.0 or p >= 1.0:
            return 0.0
        return float(-p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p))

    def sensitivity(self) -> float:
        table = self.table
        total = 0
        for mask in range(8):
            for bit in range(3):
                total += int(table[mask] != table[mask ^ (1 << bit)])
        return total / (8 * 3)

    def anf(self) -> tuple[int, int, np.ndarray]:
        coeff = self.table.astype(np.uint8).copy()
        for bit in range(3):
            for mask in range(8):
                if mask & (1 << bit):
                    coeff[mask] ^= coeff[mask ^ (1 << bit)]
        degree = 0
        terms = 0
        for mask, c in enumerate(coeff):
            if c:
                terms += 1
                degree = max(degree, int(mask).bit_count())
        return degree, terms, coeff

    def langton_lambda(self) -> float:
        return float(self.table.mean())

    def complexity_features(self) -> dict[str, float]:
        degree, terms, _ = self.anf()
        return {
            "lookup_entropy": self.lookup_entropy(),
            "sensitivity": self.sensitivity(),
            "anf_degree": float(degree),
            "anf_terms": float(terms),
            "langton_lambda": self.langton_lambda(),
        }
