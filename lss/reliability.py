"""Selective prediction for independent trajectories of a fixed automaton."""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import beta


def binomial_upper(errors: int, n: int, delta: float) -> float:
    """One-sided Clopper-Pearson limit. Empty selections carry no evidence."""
    if not (0 <= errors <= n and 0 < delta < 1):
        raise ValueError("invalid counts or confidence level")
    return 1.0 if errors == n else float(beta.isf(delta, errors + 1, n - errors))


@dataclass(frozen=True)
class Gate:
    score: str
    threshold: float
    accepted: int
    failures: int
    upper: float

    def select(self, scores):
        return scores[self.score] <= self.threshold


def calibrate(pilot, calibration, failed, risk, delta):
    """Freeze candidates on independent pilot data before inspecting labels."""
    if not (0 < risk < 1 and 0 < delta < 1):
        raise ValueError("risk and delta must lie strictly between zero and one")
    candidates = [("all", 0.0)]
    for name, values in pilot.items():
        if name != "all":
            thresholds = np.unique(np.quantile(values, np.arange(1, 10) / 10))
            candidates.extend((name, float(t)) for t in thresholds)
    gates = []
    for name, threshold in candidates:
        mask = calibration[name] <= threshold
        n = int(mask.sum())
        k = int(failed[mask].sum())
        gates.append(
            Gate(name, threshold, n, k, binomial_upper(k, n, delta / len(candidates)))
        )
    eligible = [gate for gate in gates if gate.accepted and gate.upper <= risk]
    best = max(eligible, key=lambda g: (g.accepted, -g.upper), default=None)
    return best, [asdict(g) for g in gates]


def local_rollout(ca, initial, horizon):
    """Learn radius-one transitions online. Query only boards with unseen keys."""
    table = np.full(8 if ca.ndim == 1 else 18, -1, dtype=np.int8)
    x = initial.astype(np.uint8)
    calls = 0
    history = [x]
    for _ in range(horizon):
        if ca.ndim == 1:
            keys = 4 * np.roll(x, 1, -1) + 2 * x + np.roll(x, -1, -1)
        else:
            neighbors = sum(
                np.roll(x, (i, j), axis=(-2, -1))
                for i in (-1, 0, 1)
                for j in (-1, 0, 1)
                if i or j
            )
            keys = 9 * x + neighbors
        while True:
            unknown = table[keys] < 0
            if not unknown.any():
                break
            index = int(unknown.reshape(len(x), -1).sum(1).argmax())
            labels = ca.step(x[index])
            calls += 1
            previous = table[keys[index]]
            table[keys[index]] = labels
            if np.any((previous >= 0) & (previous != labels)) or np.any(
                table[keys[index]] != labels
            ):
                raise ValueError(
                    "observations contradict the assumed neighborhood model"
                )
        x = table[keys].astype(np.uint8)
        history.append(x)
    return np.stack(history, axis=1), calls, table.tolist()


def losses(pred, truth):
    """Worst spatial error and worst density error over future frames."""
    p = pred[:, 1:].reshape(len(pred), pred.shape[1] - 1, -1)
    y = truth[:, 1:].reshape(p.shape)
    return {
        "cell": (p != y).mean(2).max(1),
        "density": np.abs(p.mean(2, dtype=float) - y.mean(2)).max(1),
    }
