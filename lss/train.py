from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from lss.config import ModelConfig, TrainConfig, resolve_device
from lss.data import sample_window_batch
from lss.models.base import EnsembleSurrogate, Surrogate
from lss.models.conv import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rollout_loss(
    model: Surrogate,
    x0: torch.Tensor,
    targets: torch.Tensor,
    rule_ids: torch.Tensor | None,
    rollout_k: int,
) -> torch.Tensor:
    loss = x0.new_zeros(())
    cur = x0
    for t in range(rollout_k):
        logits = model(cur, rule_ids)
        loss = loss + F.binary_cross_entropy_with_logits(logits, targets[:, t])
        cur = torch.sigmoid(logits)
    return loss / max(1, rollout_k)


def accuracy_at_horizons(pred: np.ndarray, true: np.ndarray, horizons: Sequence[int]) -> dict[int, float]:
    out = {}
    max_h = pred.shape[1] - 1
    for h in horizons:
        h = min(int(h), max_h)
        out[h] = float((pred[:, h] == true[:, h]).mean())
    return out


@torch.no_grad()
def evaluate_rollout(
    model: Surrogate,
    states: np.ndarray,
    horizon: int,
    ndim: int,
    rule_ids: np.ndarray | None = None,
    device: str | torch.device = "cpu",
    batch_size: int = 64,
) -> np.ndarray:
    model.eval()
    predictions = []
    for start in range(0, states.shape[0], batch_size):
        chunk = states[start : start + batch_size]
        x0 = torch.from_numpy(np.ascontiguousarray(chunk[:, 0])).float().unsqueeze(1).to(device)
        rid = None
        if rule_ids is not None:
            rid = torch.from_numpy(np.asarray(rule_ids[start : start + batch_size])).long().to(device)
        pred = model.rollout(x0, horizon, rid, hard=True)
        if ndim == 1:
            pred = pred.squeeze(2)
        else:
            pred = pred.squeeze(2)
        predictions.append(pred.cpu().numpy())
    return np.concatenate(predictions, axis=0)


def train_model(
    model: Surrogate,
    train_states: np.ndarray,
    val_states: np.ndarray,
    config: TrainConfig,
    ndim: int,
    train_rules: Sequence[int] | None = None,
    val_rule_ids: np.ndarray | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    device = resolve_device(config.device)
    model.to(device)
    set_seed(config.seed)
    rng = np.random.default_rng(config.seed + 991)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    total_steps = max(1, config.epochs * config.batches_per_epoch)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    val_horizons = [1, 2, 4, 8, 16, min(32, val_states.shape[-1 - ndim] - 1)]
    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    started = time.perf_counter()
    rules_array = None if train_rules is None else np.asarray(train_rules, dtype=np.int64)

    for epoch in range(1, config.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for _ in range(config.batches_per_epoch):
            x, y, rid = sample_window_batch(
                train_states,
                ndim,
                config.rollout_k,
                config.batch_size,
                rng,
                rules=rules_array,
            )
            x_t = torch.from_numpy(np.ascontiguousarray(x)).float().unsqueeze(1).to(device)
            y_t = torch.from_numpy(np.ascontiguousarray(y)).float().unsqueeze(2).to(device)
            rid_t = None if rid is None else torch.from_numpy(rid).long().to(device)
            loss = rollout_loss(model, x_t, y_t, rid_t, config.rollout_k)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.detach().cpu())
        epoch_loss /= config.batches_per_epoch

        record: dict[str, Any] = {"epoch": epoch, "train_loss": epoch_loss}
        if epoch == 1 or epoch % max(1, config.val_every) == 0 or epoch == config.epochs:
            pred = evaluate_rollout(
                model,
                val_states,
                min(max(val_horizons), val_states.shape[-1 - ndim] - 1),
                ndim,
                rule_ids=val_rule_ids,
                device=device,
                batch_size=config.batch_size,
            )
            accs = accuracy_at_horizons(pred, val_states, val_horizons)
            score = float(np.mean(list(accs.values())))
            record["val_accuracy"] = accs
            record["val_score"] = score
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
        history.append(record)
        if config.log_every and (epoch == 1 or epoch % config.log_every == 0):
            acc_text = record.get("val_accuracy", {})
            print(f"epoch {epoch:4d} loss={epoch_loss:.4f} score={record.get('val_score', float('nan')):.4f} {acc_text}")

    model.load_state_dict(best_state)
    elapsed = time.perf_counter() - started
    summary = {
        "best_score": best_score,
        "best_epoch": best_epoch,
        "elapsed_seconds": elapsed,
        "epochs": config.epochs,
        "device": device,
        "history": history,
        "metadata": extra_metadata or {},
    }
    return summary, best_state


def save_checkpoint(
    path: str | Path,
    model: Surrogate,
    model_config: ModelConfig,
    ndim: int,
    system: str,
    rule: int | str,
    train_config: TrainConfig | None = None,
    num_rules: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "model_config": model_config.to_dict(),
        "ndim": ndim,
        "system": system,
        "rule": rule,
        "num_rules": num_rules,
        "train_config": train_config.to_dict() if train_config else None,
        "metadata": metadata or {},
    }
    torch.save(payload, path)


def load_checkpoint(path: str | Path, device: str = "auto") -> tuple[Surrogate, dict[str, Any]]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    cfg = ModelConfig(**payload["model_config"])
    model = build_model(cfg, payload["ndim"], num_rules=payload.get("num_rules"))
    model.load_state_dict(payload["state_dict"])
    resolved = resolve_device(device)
    model.to(resolved).eval()
    payload["device"] = resolved
    return model, payload


def save_ensemble(
    directory: str | Path,
    models: Sequence[Surrogate],
    model_config: ModelConfig,
    ndim: int,
    system: str,
    rule: int | str,
    train_config: TrainConfig | None = None,
    num_rules: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dicts": [m.state_dict() for m in models],
        "model_config": model_config.to_dict(),
        "ndim": ndim,
        "system": system,
        "rule": rule,
        "num_rules": num_rules,
        "train_config": train_config.to_dict() if train_config else None,
        "metadata": metadata or {},
    }
    torch.save(payload, directory / "ensemble.pt")


def load_ensemble(directory: str | Path, device: str = "auto") -> tuple[EnsembleSurrogate, dict[str, Any]]:
    payload = torch.load(Path(directory) / "ensemble.pt", map_location="cpu", weights_only=False)
    cfg = ModelConfig(**payload["model_config"])
    resolved = resolve_device(device)
    models = []
    for state in payload["state_dicts"]:
        model = build_model(cfg, payload["ndim"], num_rules=payload.get("num_rules"))
        model.load_state_dict(state)
        model.to(resolved).eval()
        models.append(model)
    payload["device"] = resolved
    return EnsembleSurrogate(models).to(resolved).eval(), payload


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
