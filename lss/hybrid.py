from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from lss.ca.base import CellularAutomaton
from lss.config import resolve_device
from lss.evaluate import (
    benchmark_exact_step,
    benchmark_surrogate_step,
    prediction_metrics,
)
from lss.models.base import EnsembleSurrogate


@dataclass
class FidelityResult:
    method: str
    oracle_fraction: float
    oracle_calls: int
    cost_seconds: float
    exact_cost_seconds: float
    speedup: float
    metrics: dict[str, float]

    def row(self) -> dict[str, float | str]:
        row: dict[str, float | str] = {
            "method": self.method,
            "oracle_fraction": self.oracle_fraction,
            "oracle_calls": self.oracle_calls,
            "cost_seconds": self.cost_seconds,
            "exact_cost_seconds": self.exact_cost_seconds,
            "speedup": self.speedup,
        }
        row.update(self.metrics)
        return row


def _as_torch(states: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(states[:, 0])).float().unsqueeze(1).to(device)


def _squeeze_prediction(pred: torch.Tensor) -> np.ndarray:
    return pred.squeeze(2).cpu().numpy()


@torch.no_grad()
def surrogate_prediction(
    ensemble: EnsembleSurrogate,
    states: np.ndarray,
    horizon: int,
    rule_ids: np.ndarray | None = None,
    device: str = "auto",
    batch_size: int = 64,
) -> np.ndarray:
    dev = resolve_device(device)
    ensemble.eval()
    outs = []
    for start in range(0, states.shape[0], batch_size):
        chunk = states[start : start + batch_size]
        x0 = _as_torch(chunk, dev)
        rid = None
        if rule_ids is not None:
            rid = torch.from_numpy(np.asarray(rule_ids[start : start + batch_size])).long().to(dev)
        pred = ensemble.rollout(x0, horizon, rid, hard=True)
        outs.append(_squeeze_prediction(pred))
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def risk_scores(
    ensemble: EnsembleSurrogate,
    states: np.ndarray,
    probe_steps: int,
    rule_ids: np.ndarray | None = None,
    device: str = "auto",
    batch_size: int = 64,
) -> np.ndarray:
    dev = resolve_device(device)
    ensemble.eval()
    scores = []
    for start in range(0, states.shape[0], batch_size):
        chunk = states[start : start + batch_size]
        x0 = _as_torch(chunk, dev)
        rid = None
        if rule_ids is not None:
            rid = torch.from_numpy(np.asarray(rule_ids[start : start + batch_size])).long().to(dev)
        probs = torch.stack(
            [m.rollout(x0, probe_steps, rid, hard=False) for m in ensemble.models],
            dim=0,
        )
        variance = probs.var(dim=0, unbiased=False)
        score = variance.flatten(1).mean(dim=1)
        density = probs.mean(dim=tuple(range(2, probs.ndim)))
        density_spread = density.std(dim=0, unbiased=False)
        scores.append((score + density_spread).cpu().numpy())
    return np.concatenate(scores, axis=0)


def routing_suite(
    ensemble: EnsembleSurrogate,
    ca: CellularAutomaton,
    states: np.ndarray,
    fractions: Sequence[float],
    probe_steps: int,
    horizon: int,
    ndim: int,
    rule_ids: np.ndarray | None = None,
    device: str = "auto",
    horizons: Sequence[int] | None = None,
    batch_size: int = 64,
) -> list[FidelityResult]:
    if horizons is None:
        horizons = [1, 4, 8, horizon]
    dev = resolve_device(device)
    n = states.shape[0]
    exact_pred = ca.run(states[:, 0], horizon)
    surrogate_pred = surrogate_prediction(
        ensemble, states, horizon, rule_ids=rule_ids, device=dev, batch_size=batch_size
    )
    risk = risk_scores(
        ensemble, states, probe_steps, rule_ids=rule_ids, device=dev, batch_size=batch_size
    )
    order = np.argsort(-risk)
    bench_rule = None if rule_ids is None else int(np.asarray(rule_ids)[0])
    t_surr = benchmark_surrogate_step(
        ensemble, ndim, size=states.shape[-1], device=dev, rule_id=bench_rule
    )
    t_exact = benchmark_exact_step(ca, size=states.shape[-1])
    exact_cost = n * horizon * t_exact
    results = []
    for fraction in sorted(set(float(f) for f in fractions)):
        k = int(round(fraction * n))
        k = max(0, min(n, k))
        pred = surrogate_pred.copy()
        if k:
            chosen = order[:k]
            pred[chosen] = exact_pred[chosen]
        oracle_calls = k * horizon
        cost = n * probe_steps * t_surr + (n - k) * horizon * t_surr + k * horizon * t_exact
        metrics = prediction_metrics(pred, states, ndim, list(horizons))
        results.append(
            FidelityResult(
                method="trajectory_routing",
                oracle_fraction=k / max(1, n),
                oracle_calls=oracle_calls,
                cost_seconds=cost,
                exact_cost_seconds=exact_cost,
                speedup=exact_cost / max(cost, 1e-12),
                metrics=metrics,
            )
        )
    return results


@torch.no_grad()
def step_oracle_prediction(
    ensemble: EnsembleSurrogate,
    ca: CellularAutomaton,
    states: np.ndarray,
    horizon: int,
    budget_fraction: float,
    ndim: int,
    rule_ids: np.ndarray | None = None,
    device: str = "auto",
) -> tuple[np.ndarray, int]:
    dev = resolve_device(device)
    ensemble.eval()
    n = states.shape[0]
    x = _as_torch(states, dev)
    budget = int(round(float(budget_fraction) * n * horizon))
    used = 0
    outputs = [x.squeeze(1)]
    for _ in range(horizon):
        rid = None
        if rule_ids is not None:
            rid = torch.from_numpy(np.asarray(rule_ids)).long().to(dev)
        probs_all = ensemble.predict_proba_all(x, rid)
        mean_prob = probs_all.mean(dim=0)
        pred = (mean_prob > 0.5).float()
        if budget - used > 0:
            variance = probs_all.var(dim=0, unbiased=False)
            unc = variance.flatten(1).mean(dim=1)
            k = min(n, budget - used)
            idx = torch.topk(unc, k).indices
            arr = x[idx].detach().squeeze(1).cpu().numpy()
            exact = ca.step(arr)
            pred[idx] = torch.from_numpy(np.ascontiguousarray(exact)).float().unsqueeze(1).to(dev)
            used += k
        outputs.append(pred.squeeze(1))
        x = pred
    pred = torch.stack(outputs, dim=1).cpu().numpy()
    return pred, used


def step_oracle_suite(
    ensemble: EnsembleSurrogate,
    ca: CellularAutomaton,
    states: np.ndarray,
    budgets: Sequence[float],
    horizon: int,
    ndim: int,
    rule_ids: np.ndarray | None = None,
    device: str = "auto",
    horizons: Sequence[int] | None = None,
) -> list[FidelityResult]:
    if horizons is None:
        horizons = [1, 4, 8, horizon]
    dev = resolve_device(device)
    n = states.shape[0]
    bench_rule = None if rule_ids is None else int(np.asarray(rule_ids)[0])
    t_surr = benchmark_surrogate_step(ensemble, ndim, size=states.shape[-1], device=dev, rule_id=bench_rule)
    t_exact = benchmark_exact_step(ca, size=states.shape[-1])
    exact_cost = n * horizon * t_exact
    results = []
    for fraction in sorted(set(float(f) for f in budgets)):
        pred, used = step_oracle_prediction(
            ensemble,
            ca,
            states,
            horizon,
            fraction,
            ndim,
            rule_ids=rule_ids,
            device=dev,
        )
        cost = n * horizon * t_surr + used * t_exact
        metrics = prediction_metrics(pred, states, ndim, list(horizons))
        results.append(
            FidelityResult(
                method="step_oracle",
                oracle_fraction=used / max(1, n * horizon),
                oracle_calls=int(used),
                cost_seconds=cost,
                exact_cost_seconds=exact_cost,
                speedup=exact_cost / max(cost, 1e-12),
                metrics=metrics,
            )
        )
    return results


def fidelity_summary(
    ensemble: EnsembleSurrogate,
    ca: CellularAutomaton,
    states: np.ndarray,
    ndim: int,
    horizon: int,
    probe_steps: int = 6,
    routing_fractions: Sequence[float] = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0),
    oracle_budgets: Sequence[float] = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0),
    rule_ids: np.ndarray | None = None,
    device: str = "auto",
) -> list[FidelityResult]:
    dev = resolve_device(device)
    n = states.shape[0]
    exact_pred = ca.run(states[:, 0], horizon)
    exact_metrics = prediction_metrics(exact_pred, states, ndim, [1, 4, 8, horizon])
    t_exact = benchmark_exact_step(ca, size=states.shape[-1])
    exact_cost = n * horizon * t_exact
    results = [
        FidelityResult(
            method="exact",
            oracle_fraction=1.0,
            oracle_calls=n * horizon,
            cost_seconds=exact_cost,
            exact_cost_seconds=exact_cost,
            speedup=1.0,
            metrics=exact_metrics,
        )
    ]
    surrogate_pred = surrogate_prediction(
        ensemble, states, horizon, rule_ids=rule_ids, device=dev
    )
    surrogate_metrics = prediction_metrics(surrogate_pred, states, ndim, [1, 4, 8, horizon])
    bench_rule = None if rule_ids is None else int(np.asarray(rule_ids)[0])
    t_surr = benchmark_surrogate_step(ensemble, ndim, size=states.shape[-1], device=dev, rule_id=bench_rule)
    surrogate_cost = n * horizon * t_surr
    results.append(
        FidelityResult(
            method="surrogate",
            oracle_fraction=0.0,
            oracle_calls=0,
            cost_seconds=surrogate_cost,
            exact_cost_seconds=exact_cost,
            speedup=exact_cost / max(surrogate_cost, 1e-12),
            metrics=surrogate_metrics,
        )
    )
    results.extend(
        routing_suite(
            ensemble,
            ca,
            states,
            routing_fractions,
            probe_steps,
            horizon,
            ndim,
            rule_ids=rule_ids,
            device=dev,
        )
    )
    results.extend(
        step_oracle_suite(
            ensemble,
            ca,
            states,
            oracle_budgets,
            horizon,
            ndim,
            rule_ids=rule_ids,
            device=dev,
        )
    )
    return results
