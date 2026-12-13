from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from lss.ca.base import CellularAutomaton
from lss.config import HybridConfig, ModelConfig, TrainConfig
from lss.data import generate_trajectories
from lss.hybrid import FidelityResult, fidelity_summary
from lss.models.conv import build_model
from lss.train import save_ensemble, set_seed, train_model, write_json


def train_rule_ensemble(
    ca: CellularAutomaton,
    out_dir: str | Path,
    n_models: int = 3,
    train_n: int = 48,
    val_n: int = 12,
    steps: int = 64,
    size: int = 63,
    epochs: int = 80,
    hidden: int = 64,
    depth: int = 3,
    rollout_k: int = 6,
    batches_per_epoch: int = 24,
    batch_size: int = 64,
    device: str = "auto",
    seed: int = 0,
) -> tuple[list, dict]:
    out_dir = Path(out_dir)
    train = generate_trajectories(
        ca, n=train_n, steps=steps, size=size, seed=seed + 401, density=(0.25, 0.75)
    )
    val = generate_trajectories(
        ca, n=val_n, steps=steps, size=size, seed=seed + 402, density=(0.25, 0.75)
    )
    model_config = ModelConfig(arch="conv", hidden=hidden, depth=depth, kernel=5, rule_embedding=0)
    models = []
    summaries = []
    for i in range(n_models):
        train_config = TrainConfig(
            epochs=epochs,
            batch_size=batch_size,
            rollout_k=rollout_k,
            batches_per_epoch=batches_per_epoch,
            device=device,
            seed=seed + i,
            val_every=max(5, epochs // 4),
        )
        set_seed(train_config.seed)
        model = build_model(model_config, ca.ndim, num_rules=None)
        summary, _ = train_model(
            model,
            train.states,
            val.states,
            train_config,
            ca.ndim,
            train_rules=None,
            val_rule_ids=None,
            extra_metadata={"rule": ca.rule_id, "ensemble_index": i},
        )
        models.append(model)
        summaries.append({k: v for k, v in summary.items() if k != "history"} | {"history": summary["history"]})
        print(
            f"ensemble member {i + 1}/{n_models}: score={summary['best_score']:.3f} "
            f"time={summary['elapsed_seconds']:.1f}s"
        )
    save_ensemble(
        out_dir,
        models,
        model_config,
        ca.ndim,
        ca.system_name,
        ca.rule_id,
        TrainConfig(device=device, seed=seed, epochs=epochs, batch_size=batch_size,
                    rollout_k=rollout_k, batches_per_epoch=batches_per_epoch,
                    val_every=max(5, epochs // 4)),
        num_rules=None,
        metadata={"ensemble": n_models, "train_n": train_n, "steps": steps, "size": size},
    )
    write_json(out_dir / "training.json", {"members": summaries, "config": asdict(model_config)})
    return models, {"members": summaries, "config": asdict(model_config)}


def run_fidelity(
    ca: CellularAutomaton,
    ensemble,
    config: HybridConfig,
    out_dir: str | Path,
    rule_index: int | None = None,
) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test = generate_trajectories(
        ca,
        n=config.n_samples,
        steps=config.horizon,
        size=config.size,
        seed=config.seed + 501,
        density=config.density,
    )
    rule_ids = None
    if rule_index is not None:
        rule_ids = np.full(config.n_samples, int(rule_index), dtype=np.int64)
    results: list[FidelityResult] = fidelity_summary(
        ensemble,
        ca,
        test.states,
        ca.ndim,
        config.horizon,
        probe_steps=config.probe_steps,
        routing_fractions=config.fractions,
        oracle_budgets=config.fractions,
        rule_ids=rule_ids,
        device=config.device,
    )
    rows = [r.row() for r in results]
    df = pd.DataFrame(rows)
    df.insert(0, "rule", ca.rule_id)
    df.insert(1, "system", ca.system_name)
    df.to_csv(out_dir / "fidelity.csv", index=False)
    write_json(out_dir / "fidelity_config.json", config.to_dict())
    return df
