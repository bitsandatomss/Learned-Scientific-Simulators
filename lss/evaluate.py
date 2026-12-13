from __future__ import annotations

import time
from typing import Sequence

import numpy as np
import torch

from lss.ca.base import CellularAutomaton
from lss.config import resolve_device
from lss.models.base import Surrogate
from lss.observables import macro_names, macro_trajectory
from lss.train import evaluate_rollout


def _grid_axes(ndim: int, start: int = 2) -> tuple[int, ...]:
    return tuple(range(start, start + ndim))


def divergence_time(pred: np.ndarray, true: np.ndarray, threshold: float = 0.05) -> float:
    diff = (pred != true).mean(axis=tuple(range(2, pred.ndim)))
    out = np.full(diff.shape[0], diff.shape[1] - 1, dtype=np.float64)
    for i in range(diff.shape[0]):
        above = np.flatnonzero(diff[i, 1:] > threshold)
        if above.size:
            out[i] = above[0] + 1
    return float(out.mean())


def prediction_metrics(
    pred: np.ndarray,
    true: np.ndarray,
    ndim: int,
    horizons: Sequence[int],
) -> dict[str, float]:
    max_h = min(pred.shape[1], true.shape[1]) - 1
    out: dict[str, float] = {}
    for h in horizons:
        h = min(int(h), max_h)
        cell_acc = float((pred[:, h] == true[:, h]).mean())
        exact = float(np.all(pred[:, h] == true[:, h], axis=tuple(range(1, pred.ndim - 1))).mean())
        out[f"acc_h{h}"] = cell_acc
        out[f"exact_h{h}"] = exact
    out["divergence_1pct"] = divergence_time(pred, true, 0.01)
    out["divergence_5pct"] = divergence_time(pred, true, 0.05)
    out["divergence_10pct"] = divergence_time(pred, true, 0.10)
    truth_macro = macro_trajectory(true, ndim=ndim)
    pred_macro = macro_trajectory(pred, ndim=ndim)
    names = macro_names(ndim)
    diff = np.abs(pred_macro - truth_macro)
    out["macro_mae"] = float(diff.mean())
    out["macro_final_mae"] = float(diff[:, -1].mean())
    for i, name in enumerate(names):
        out[f"macro_{name}_mae"] = float(diff[..., i].mean())
        out[f"macro_{name}_final_mae"] = float(diff[:, -1, i].mean())
    out["valid_rate"] = float(np.isin(pred, (0, 1)).mean())
    return out


def evaluate_model(
    model: Surrogate,
    states: np.ndarray,
    ndim: int,
    horizons: Sequence[int],
    rule_ids: np.ndarray | None = None,
    device: str = "auto",
    batch_size: int = 64,
) -> tuple[dict[str, float], np.ndarray]:
    horizon = min(max(horizons), states.shape[-1 - ndim] - 1)
    pred = evaluate_rollout(
        model,
        states,
        horizon,
        ndim,
        rule_ids=rule_ids,
        device=resolve_device(device),
        batch_size=batch_size,
    )
    return prediction_metrics(pred, states, ndim, horizons), pred


def persistence_metrics(states: np.ndarray, ndim: int, horizons: Sequence[int]) -> dict[str, float]:
    pred = np.repeat(states[:, :1], states.shape[1], axis=1)
    return prediction_metrics(pred, states, ndim, horizons)


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark_surrogate_step(
    model: Surrogate,
    ndim: int,
    size: int = 63,
    batch_size: int = 16,
    repeats: int = 20,
    device: str = "auto",
    rule_id: int | None = None,
) -> float:
    dev = resolve_device(device)
    model.eval()
    shape = (batch_size, 1, size) if ndim == 1 else (batch_size, 1, size, size)
    x = (torch.rand(shape, device=dev) > 0.5).float()
    rid = None if rule_id is None else torch.full((batch_size,), int(rule_id), dtype=torch.long, device=dev)
    with torch.no_grad():
        for _ in range(3):
            model.predict_proba(x, rid)
        _sync(dev)
        start = time.perf_counter()
        for _ in range(repeats):
            model.predict_proba(x, rid)
        _sync(dev)
        elapsed = time.perf_counter() - start
    return elapsed / (repeats * batch_size)


def benchmark_exact_step(
    ca: CellularAutomaton,
    size: int = 63,
    batch_size: int = 16,
    repeats: int = 50,
    seed: int = 0,
) -> float:
    rng = np.random.default_rng(seed)
    grid = (size,) if ca.ndim == 1 else (size, size)
    state = ca.sample_states(batch_size, grid, rng, density=0.5)
    for _ in range(3):
        ca.step(state)
    start = time.perf_counter()
    for _ in range(repeats):
        state = ca.step(state)
    elapsed = time.perf_counter() - start
    return elapsed / (repeats * batch_size)


def cost_report(
    surrogate_time_per_state_step: float,
    exact_time_per_state_step: float,
    n_states: int,
    horizon: int,
    oracle_steps: int = 0,
) -> dict[str, float]:
    exact_cost = n_states * horizon * exact_time_per_state_step
    surrogate_cost = n_states * horizon * surrogate_time_per_state_step
    hybrid_cost = surrogate_cost + oracle_steps * exact_time_per_state_step
    return {
        "exact_seconds": exact_cost,
        "surrogate_seconds": surrogate_cost,
        "hybrid_seconds": hybrid_cost,
        "speedup_surrogate": exact_cost / max(surrogate_cost, 1e-12),
        "speedup_hybrid": exact_cost / max(hybrid_cost, 1e-12),
    }
