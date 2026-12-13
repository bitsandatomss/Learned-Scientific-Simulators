from __future__ import annotations

from lss.ca.base import CellularAutomaton
from lss.ca.elementary import ElementaryCA, LANDMARK_RULES
from lss.ca.lifelike import LifeLikeCA

__all__ = ["CellularAutomaton", "ElementaryCA", "LifeLikeCA", "LANDMARK_RULES", "make_system"]


def make_system(system: str, rule: int | str | None = None) -> CellularAutomaton:
    key = system.lower()
    if key in {"eca", "elementary", "1d"}:
        return ElementaryCA(30 if rule is None else int(rule))
    if key in {"life", "lifelike", "life-like", "2d"}:
        if rule is None:
            return LifeLikeCA("B3/S23")
        if isinstance(rule, int):
            return LifeLikeCA.from_id(rule)
        return LifeLikeCA(str(rule))
    raise ValueError(f"unknown system: {system!r}")
