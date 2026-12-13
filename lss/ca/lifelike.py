from __future__ import annotations

import re

import numpy as np

from lss.ca.base import CellularAutomaton


class LifeLikeCA(CellularAutomaton):
    ndim = 2
    system_name = "lifelike"
    num_rules = 1 << 18

    def __init__(self, rule: str = "B3/S23"):
        if not isinstance(rule, str):
            raise TypeError("Life-like rules must be strings such as 'B3/S23'")
        match = re.fullmatch(r"\s*B([0-8]*)/S([0-8]*)\s*", rule.upper())
        if not match:
            raise ValueError(f"invalid Life-like rule: {rule!r}")
        birth_digits = match.group(1)
        survival_digits = match.group(2)
        self.birth = tuple(sorted({int(c) for c in birth_digits}))
        self.survival = tuple(sorted({int(c) for c in survival_digits}))
        self.birth_mask = sum(1 << c for c in self.birth)
        self.survival_mask = sum(1 << c for c in self.survival)

    @classmethod
    def from_id(cls, rule_id: int) -> "LifeLikeCA":
        birth_mask = int(rule_id) & 0x1FF
        survival_mask = (int(rule_id) >> 9) & 0x1FF
        birth = "".join(str(i) for i in range(9) if birth_mask & (1 << i))
        survival = "".join(str(i) for i in range(9) if survival_mask & (1 << i))
        return cls(f"B{birth}/S{survival}")

    @property
    def rule_id(self) -> int:
        return int(self.birth_mask | (self.survival_mask << 9))

    @property
    def description(self) -> str:
        birth = "".join(str(c) for c in self.birth)
        survival = "".join(str(c) for c in self.survival)
        return f"B{birth}/S{survival}"

    def step(self, state: np.ndarray) -> np.ndarray:
        x = np.asarray(state, dtype=np.uint8)
        neighbors = np.zeros_like(x, dtype=np.uint8)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                neighbors += np.roll(np.roll(x, dy, axis=-2), dx, axis=-1)
        born = (x == 0) & np.isin(neighbors, self.birth)
        survives = (x == 1) & np.isin(neighbors, self.survival)
        return (born | survives).astype(np.uint8)

    def _table(self) -> np.ndarray:
        out = np.empty(512, dtype=np.uint8)
        for mask in range(512):
            center = (mask >> 4) & 1
            count = int(mask).bit_count() - center
            if center:
                out[mask] = 1 if count in self.survival else 0
            else:
                out[mask] = 1 if count in self.birth else 0
        return out

    def lookup_entropy(self) -> float:
        p = float(self._table().mean())
        if p <= 0.0 or p >= 1.0:
            return 0.0
        return float(-p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p))

    def sensitivity(self) -> float:
        table = self._table()
        total = 0
        for mask in range(512):
            for bit in range(9):
                total += int(table[mask] != table[mask ^ (1 << bit)])
        return total / (512 * 9)

    def anf(self) -> tuple[int, int, np.ndarray]:
        coeff = self._table().copy()
        for bit in range(9):
            for mask in range(512):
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
        return float(self._table().mean())

    def complexity_features(self) -> dict[str, float]:
        degree, terms, _ = self.anf()
        return {
            "lookup_entropy": self.lookup_entropy(),
            "sensitivity": self.sensitivity(),
            "anf_degree": float(degree),
            "anf_terms": float(terms),
            "langton_lambda": self.langton_lambda(),
        }
