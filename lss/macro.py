from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lss.ca import make_system
from lss.config import MacroConfig, resolve_device
from lss.data import generate_trajectories
from lss.observables import macro_names, macro_trajectory
from lss.train import set_seed, write_json


@dataclass
class FeatureScaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, features: np.ndarray) -> "FeatureScaler":
        flat = features.reshape(-1, features.shape[-1])
        mean = flat.mean(axis=0)
        std = flat.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inverse(self, x: np.ndarray) -> np.ndarray:
        return x * self.std + self.mean


class MacroGRU(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, layers: int = 1):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1])


def _windows(sequences: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for seq in sequences:
        for t in range(seq.shape[0] - window):
            xs.append(seq[t : t + window])
            ys.append(seq[t + window])
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)


def train_macro(
    train_sequences: np.ndarray,
    val_sequences: np.ndarray,
    config: MacroConfig,
    n_features: int,
) -> tuple[MacroGRU, FeatureScaler, dict]:
    device = resolve_device(config.device)
    set_seed(config.seed)
    scaler = FeatureScaler.fit(train_sequences)
    x, y = _windows(scaler.transform(train_sequences), config.window)
    vx, vy = _windows(scaler.transform(val_sequences), config.window)
    model = MacroGRU(n_features, hidden=config.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, config.epochs))
    x_t = torch.from_numpy(x).to(device)
    y_t = torch.from_numpy(y).to(device)
    vx_t = torch.from_numpy(vx).to(device)
    vy_t = torch.from_numpy(vy).to(device)
    history = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        perm = torch.randperm(x_t.shape[0], device=device)
        total = 0.0
        for start in range(0, x_t.shape[0], config.batch_size):
            idx = perm[start : start + config.batch_size]
            pred = model(x_t[idx])
            loss = F.mse_loss(pred, y_t[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        scheduler.step()
        if epoch == 1 or epoch % 25 == 0 or epoch == config.epochs:
            model.eval()
            with torch.no_grad():
                val_loss = float(F.mse_loss(model(vx_t), vy_t))
            history.append({"epoch": epoch, "train_mse": total / len(x_t), "val_mse": val_loss})
    return model, scaler, {"history": history, "device": device, "train_windows": int(len(x))}


@torch.no_grad()
def predict_macro(
    model: MacroGRU,
    scaler: FeatureScaler,
    history: np.ndarray,
    horizon: int,
    device: str = "auto",
) -> np.ndarray:
    dev = resolve_device(device)
    model.eval()
    cur = torch.from_numpy(scaler.transform(history).astype(np.float32)).to(dev)
    outs = []
    for _ in range(horizon):
        nxt = model(cur)
        outs.append(nxt)
        cur = torch.cat([cur[:, 1:], nxt[:, None]], dim=1)
    pred = torch.stack(outs, dim=1).cpu().numpy()
    return scaler.inverse(pred)


def macro_forecast_metrics(pred: np.ndarray, true: np.ndarray, names: list[str]) -> dict[str, float]:
    diff = np.abs(pred - true)
    out = {"macro_mae": float(diff.mean()), "macro_final_mae": float(diff[:, -1].mean())}
    for i, name in enumerate(names):
        out[f"macro_{name}_mae"] = float(diff[..., i].mean())
        out[f"macro_{name}_final_mae"] = float(diff[:, -1, i].mean())
    return out


def persistence_forecast(history: np.ndarray, horizon: int) -> np.ndarray:
    last = history[:, -1:]
    return np.repeat(last, horizon, axis=1)


def linear_forecast(history: np.ndarray, horizon: int) -> np.ndarray:
    last = history[:, -1]
    prev = history[:, -2]
    delta = last - prev
    steps = np.arange(1, horizon + 1, dtype=np.float32)[None, :, None]
    return last[:, None, :] + delta[:, None, :] * steps


def run_macro_experiment(config: MacroConfig) -> dict:
    ca = make_system("eca", config.rule)
    train = generate_trajectories(
        ca,
        n=config.train_n,
        steps=config.steps,
        size=config.size,
        seed=config.seed + 101,
        density=(0.25, 0.75),
    )
    val = generate_trajectories(
        ca,
        n=max(8, config.train_n // 4),
        steps=config.steps,
        size=config.size,
        seed=config.seed + 202,
        density=(0.25, 0.75),
    )
    test = generate_trajectories(
        ca,
        n=config.test_n,
        steps=config.steps,
        size=config.size,
        seed=config.seed + 303,
        density=(0.25, 0.75),
    )
    names = macro_names(1)
    train_seq = macro_trajectory(train.states, ndim=1)
    val_seq = macro_trajectory(val.states, ndim=1)
    test_seq = macro_trajectory(test.states, ndim=1)
    horizon = min(config.horizon, test_seq.shape[1] - config.window)
    model, scaler, training = train_macro(train_seq, val_seq, config, len(names))
    history = test_seq[:, : config.window]
    truth = test_seq[:, config.window : config.window + horizon]
    pred = predict_macro(model, scaler, history, horizon, device=config.device)
    results = {
        "config": asdict(config),
        "system": ca.description,
        "features": names,
        "horizon": horizon,
        "gru": macro_forecast_metrics(pred, truth, names),
        "persistence": macro_forecast_metrics(persistence_forecast(history, horizon), truth, names),
        "linear": macro_forecast_metrics(linear_forecast(history, horizon), truth, names),
        "training": training,
        "forecast": {
            "pred": pred.tolist(),
            "true": truth.tolist(),
            "history": history.tolist(),
        },
    }
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "macro_results.json", results)
    np.savez_compressed(
        out_dir / "macro_forecast.npz",
        pred=pred,
        true=truth,
        history=history,
        names=np.array(names),
    )
    return results
