from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from lss.ca import ElementaryCA, LifeLikeCA
from lss.config import AtlasConfig
from lss.data import RuleBank, generate_rule_bank, generate_trajectories
from lss.evaluate import (
    benchmark_exact_step,
    benchmark_surrogate_step,
    evaluate_model,
    persistence_metrics,
)
from lss.models.conv import build_model
from lss.observables import exact_properties
from lss.train import save_checkpoint, set_seed, train_model, write_json


def build_systems(config: AtlasConfig):
    if config.system == "eca":
        return [ElementaryCA(int(r)) for r in config.rules]
    if config.system in {"life", "lifelike", "life-like"}:
        return [LifeLikeCA(str(r)) if isinstance(r, str) else LifeLikeCA.from_id(int(r)) for r in config.rules]
    raise ValueError(f"unknown system: {config.system}")


def _flatten_bank(bank: RuleBank) -> tuple[np.ndarray, np.ndarray]:
    flat = bank.states.reshape((-1,) + bank.states.shape[2:])
    rule_ids = np.repeat(np.arange(len(bank.rules)), bank.states.shape[1])
    return flat, rule_ids


def _benchmark_summary(model, ca, config: AtlasConfig, rule_id: int | None = None) -> dict[str, float]:
    size = config.size
    t_surr = benchmark_surrogate_step(model, ca.ndim, size=size, device=config.device, rule_id=rule_id)
    t_exact = benchmark_exact_step(ca, size=size)
    return {
        "surrogate_step_us": t_surr * 1e6,
        "exact_step_us": t_exact * 1e6,
        "step_speedup": t_exact / max(t_surr, 1e-12),
        "params": float(model.n_parameters()),
    }


def run_atlas_general(config: AtlasConfig) -> pd.DataFrame:
    systems = build_systems(config)
    ndim = systems[0].ndim
    train_bank = generate_rule_bank(
        systems,
        n=config.train_n,
        steps=config.steps,
        size=config.size,
        seed=config.seed + 11,
        density=config.train_density,
    )
    val_bank = generate_rule_bank(
        systems,
        n=config.val_n,
        steps=config.steps,
        size=config.size,
        seed=config.seed + 22,
        density=config.train_density,
    )
    test_bank = generate_rule_bank(
        systems,
        n=config.test_n,
        steps=config.steps,
        size=config.size,
        seed=config.seed + 33,
        density=config.test_density,
    )
    ood_size = config.ood_size or (2 * config.size + 1 if ndim == 1 else config.size + 16)
    ood_bank = generate_rule_bank(
        systems,
        n=config.test_n,
        steps=config.steps,
        size=ood_size,
        seed=config.seed + 55,
        density=config.ood_density,
    )
    model_config = config.model
    if model_config.rule_embedding <= 0:
        model_config = replace(model_config, rule_embedding=64)
    config = replace(config, model=model_config)
    set_seed(config.train.seed)
    model = build_model(model_config, ndim, num_rules=len(systems))
    val_flat, val_rule_ids = _flatten_bank(val_bank)
    summary, _ = train_model(
        model,
        train_bank.states,
        val_flat,
        config.train,
        ndim,
        train_rules=None,
        val_rule_ids=val_rule_ids,
        extra_metadata={"mode": "general", "rules": systems and [ca.description for ca in systems]},
    )
    bench = _benchmark_summary(model, systems[0], config, rule_id=0)
    rows = []
    for index, ca in enumerate(systems):
        test = test_bank.get(ca.rule_id)
        metrics, _ = evaluate_model(
            model,
            test.states,
            ndim,
            config.horizons,
            rule_ids=np.full(len(test), index, dtype=np.int64),
            device=config.device,
            batch_size=config.train.batch_size,
        )
        persist = persistence_metrics(test.states, ndim, config.horizons)
        ood = ood_bank.get(ca.rule_id)
        ood_metrics, _ = evaluate_model(
            model,
            ood.states,
            ndim,
            config.horizons,
            rule_ids=np.full(len(ood), index, dtype=np.int64),
            device=config.device,
            batch_size=config.train.batch_size,
        )
        ood_persist = persistence_metrics(ood.states, ndim, config.horizons)
        props = exact_properties(ca, size=config.size, steps=config.steps, seed=config.seed + 44)
        row = dict(props)
        row.update(metrics)
        row.update({f"persist_{k}": v for k, v in persist.items()})
        row.update({f"ood_{k}": v for k, v in ood_metrics.items()})
        row.update({f"ood_persist_{k}": v for k, v in ood_persist.items()})
        row["ood_size"] = ood_size
        row.update(bench)
        row["mode"] = "general"
        row["train_seconds"] = summary["elapsed_seconds"]
        row["best_val_score"] = summary["best_score"]
        row["seed"] = config.seed
        rows.append(row)
    df = pd.DataFrame(rows)
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "atlas.csv", index=False)
    write_json(out_dir / "atlas_config.json", config.to_dict())
    write_json(out_dir / "atlas_training.json", {k: v for k, v in summary.items() if k != "history"} | {"history": summary["history"]})
    if config.save_models:
        save_checkpoint(
            out_dir / "models" / "general.pt",
            model,
            model_config,
            ndim,
            systems[0].system_name,
            -1,
            config.train,
            num_rules=len(systems),
            metadata={"rules": [ca.rule_id for ca in systems], "descriptions": [ca.description for ca in systems]},
        )
    return df


def run_atlas_per_rule(config: AtlasConfig) -> pd.DataFrame:
    systems = build_systems(config)
    if config.model.rule_embedding:
        config = replace(config, model=replace(config.model, rule_embedding=0))
    rows = []
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for index, ca in enumerate(systems):
        started = time.perf_counter()
        train = generate_trajectories(
            ca,
            n=config.train_n,
            steps=config.steps,
            size=config.size,
            seed=config.seed + 1000 + index,
            density=config.train_density,
        )
        val = generate_trajectories(
            ca,
            n=config.val_n,
            steps=config.steps,
            size=config.size,
            seed=config.seed + 2000 + index,
            density=config.train_density,
        )
        test = generate_trajectories(
            ca,
            n=config.test_n,
            steps=config.steps,
            size=config.size,
            seed=config.seed + 3000 + index,
            density=config.test_density,
        )
        ood_size = config.ood_size or (2 * config.size + 1 if ca.ndim == 1 else config.size + 16)
        ood = generate_trajectories(
            ca,
            n=config.test_n,
            steps=config.steps,
            size=ood_size,
            seed=config.seed + 4000 + index,
            density=config.ood_density,
        )
        set_seed(config.train.seed)
        model = build_model(config.model, ca.ndim, num_rules=None)
        summary, _ = train_model(
            model,
            train.states,
            val.states,
            config.train,
            ca.ndim,
            train_rules=None,
            val_rule_ids=None,
            extra_metadata={"mode": "per_rule", "rule": ca.rule_id},
        )
        metrics, _ = evaluate_model(
            model,
            test.states,
            ca.ndim,
            config.horizons,
            rule_ids=None,
            device=config.device,
            batch_size=config.train.batch_size,
        )
        persist = persistence_metrics(test.states, ca.ndim, config.horizons)
        ood_metrics, _ = evaluate_model(
            model,
            ood.states,
            ca.ndim,
            config.horizons,
            rule_ids=None,
            device=config.device,
            batch_size=config.train.batch_size,
        )
        ood_persist = persistence_metrics(ood.states, ca.ndim, config.horizons)
        props = exact_properties(ca, size=config.size, steps=config.steps, seed=config.seed + 44)
        bench = _benchmark_summary(model, ca, config)
        row = dict(props)
        row.update(metrics)
        row.update({f"persist_{k}": v for k, v in persist.items()})
        row.update({f"ood_{k}": v for k, v in ood_metrics.items()})
        row.update({f"ood_persist_{k}": v for k, v in ood_persist.items()})
        row["ood_size"] = ood_size
        row.update(bench)
        row["mode"] = "per_rule"
        row["train_seconds"] = summary["elapsed_seconds"]
        row["wall_seconds"] = time.perf_counter() - started
        row["best_val_score"] = summary["best_score"]
        row["seed"] = config.seed
        rows.append(row)
        if config.save_models:
            save_checkpoint(
                out_dir / "models" / f"rule_{ca.rule_id}.pt",
                model,
                config.model,
                ca.ndim,
                ca.system_name,
                ca.rule_id,
                config.train,
                num_rules=None,
                metadata={"description": ca.description},
            )
        print(
            f"[{index + 1}/{len(systems)}] {ca.description} "
            f"acc@16={row.get('acc_h16', float('nan')):.3f} "
            f"macro={row.get('macro_mae', float('nan')):.3f} "
            f"train={row['train_seconds']:.1f}s"
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "atlas_per_rule.csv", index=False)
    write_json(out_dir / "atlas_config.json", config.to_dict())
    return df


def run_atlas(config: AtlasConfig) -> pd.DataFrame:
    if config.mode == "general":
        return run_atlas_general(config)
    if config.mode in {"per_rule", "per-rule"}:
        return run_atlas_per_rule(config)
    raise ValueError(f"unknown atlas mode: {config.mode}")
