from __future__ import annotations

import base64
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lss.ca import LANDMARK_RULES, make_system


def _horizon_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c.startswith("acc_h")]
    return sorted(cols, key=lambda c: int(c.split("h")[1]))


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_spacetime(states: np.ndarray, path: str | Path, title: str = "") -> Path:
    path = Path(path)
    fig, ax = plt.subplots(figsize=(8, 4))
    if states.ndim == 2:
        ax.imshow(states, cmap="binary", aspect="auto", interpolation="nearest")
        ax.set_xlabel("space")
        ax.set_ylabel("time")
    else:
        frames = [0, states.shape[0] // 4, states.shape[0] // 2, states.shape[0] - 1]
        fig, axes = plt.subplots(1, len(frames), figsize=(12, 3.2))
        for a, t in zip(axes, frames):
            a.imshow(states[t], cmap="binary", interpolation="nearest")
            a.set_title(f"t={t}")
            a.axis("off")
        fig.suptitle(title)
    if states.ndim == 2:
        ax.set_title(title)
    _save(fig, path)
    return path


def plot_rule_examples(out_dir: str | Path, rules: Sequence[int] = (30, 90, 110, 54, 184, 250)) -> list[Path]:
    out_dir = Path(out_dir)
    paths = []
    rng = np.random.default_rng(7)
    for rule in rules:
        ca = make_system("eca", int(rule))
        state = ca.sample_states(1, 127, rng, density=0.5)
        traj = ca.run(state, 96)
        paths.append(
            plot_spacetime(
                traj[0],
                out_dir / f"spacetime_rule_{rule}.png",
                title=f"{ca.description}, random initial condition",
            )
        )
    return paths


def plot_atlas_overview(df: pd.DataFrame, out_dir: str | Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    hcols = _horizon_columns(df)
    if not hcols:
        return paths
    mid_col = "acc_h16" if "acc_h16" in df else hcols[len(hcols) // 2]
    regimes = sorted(df["regime"].dropna().unique()) if "regime" in df else []

    for xcol, name in [
        ("damage_saturation", "damage_saturation_vs_accuracy"),
        ("entropy", "entropy_vs_accuracy"),
        ("sensitivity", "sensitivity_vs_accuracy"),
        ("anf_degree", "anf_degree_vs_accuracy"),
    ]:
        if xcol not in df.columns:
            continue
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for regime in regimes:
            sub = df[df["regime"] == regime]
            ax.scatter(sub[xcol], sub[mid_col], s=16, alpha=0.7, label=regime)
        if "rule" in df.columns:
            for rule in LANDMARK_RULES:
                sub = df[df["rule"] == rule]
                if len(sub):
                    ax.annotate(str(rule), (sub[xcol].iloc[0], sub[mid_col].iloc[0]), fontsize=7, alpha=0.8)
        ax.set_xlabel(xcol.replace("_", " "))
        ax.set_ylabel(f"rollout accuracy at h={mid_col.split('h')[1]}")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=7, loc="best")
        ax.set_title("Predictability atlas")
        paths.append(_save(fig, out_dir / f"{name}.png"))

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for regime in regimes:
        sub = df[df["regime"] == regime]
        means = [sub[c].mean() for c in hcols]
        stds = [sub[c].std() for c in hcols]
        x = [int(c.split("h")[1]) for c in hcols]
        ax.errorbar(x, means, yerr=stds, marker="o", capsize=2, label=regime)
    ax.set_xscale("log")
    ax.set_xlabel("rollout horizon")
    ax.set_ylabel("mean cell accuracy")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=7)
    ax.set_title("Accuracy decay by measured regime")
    paths.append(_save(fig, out_dir / "accuracy_vs_horizon.png"))

    if "macro_mae" in df.columns:
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for regime in regimes:
            sub = df[df["regime"] == regime]
            ax.scatter(sub[mid_col], sub["macro_mae"], s=16, alpha=0.7, label=regime)
        ax.set_xlabel(f"micro rollout accuracy h={mid_col.split('h')[1]}")
        ax.set_ylabel("macro feature MAE")
        ax.legend(fontsize=7)
        ax.set_title("Micro accuracy versus macro fidelity")
        paths.append(_save(fig, out_dir / "micro_vs_macro.png"))

    ood_mid = f"ood_{mid_col}"
    if ood_mid in df.columns:
        fig, ax = plt.subplots(figsize=(5.2, 5.2))
        ax.scatter(df[mid_col], df[ood_mid], s=16, alpha=0.7, label="train distribution")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1)
        ax.set_xlabel(f"in-distribution accuracy h={mid_col.split('h')[1]}")
        ax.set_ylabel(f"OOD grid/density accuracy h={mid_col.split('h')[1]}")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=7)
        ax.set_title("Generalization to larger grids and extreme densities")
        paths.append(_save(fig, out_dir / "generalization_ood.png"))

    if f"persist_{mid_col}" in df.columns:
        fig, ax = plt.subplots(figsize=(5.2, 5.2))
        ax.scatter(df[f"persist_{mid_col}"], df[mid_col], s=16, alpha=0.7, label="surrogate")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="persistence")
        ax.set_xlabel("persistence accuracy")
        ax.set_ylabel("surrogate accuracy")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=7)
        ax.set_title(f"Surrogate versus persistence at h={mid_col.split('h')[1]}")
        paths.append(_save(fig, out_dir / "surrogate_vs_persistence.png"))

    if "divergence_5pct" in df.columns:
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        data = [df[df["regime"] == r]["divergence_5pct"].dropna().values for r in regimes]
        if any(len(d) for d in data):
            ax.boxplot(data, labels=regimes, showfliers=False)
            ax.set_ylabel("steps until 5% cell mismatch")
            ax.set_title("Divergence time by measured regime")
            plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
            paths.append(_save(fig, out_dir / "divergence_by_regime.png"))

    if "rule" in df.columns and mid_col in df.columns:
        top = df.nlargest(12, mid_col)
        bottom = df.nsmallest(12, mid_col)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].barh([str(int(r)) for r in top["rule"]], top[mid_col], color="#2a6f97")
        axes[0].set_title("Most predictable rules")
        axes[0].set_xlabel(f"accuracy h={mid_col.split('h')[1]}")
        axes[1].barh([str(int(r)) for r in bottom["rule"]], bottom[mid_col], color="#c44e52")
        axes[1].set_title("Least predictable rules")
        axes[1].set_xlabel(f"accuracy h={mid_col.split('h')[1]}")
        _save(fig, out_dir / "easiest_hardest_rules.png")

    return paths


def plot_atlas_comparison(
    general: pd.DataFrame,
    per_rule: pd.DataFrame,
    out_dir: str | Path,
    horizon: str = "acc_h16",
) -> Path | None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if "rule" not in general.columns or "rule" not in per_rule.columns:
        return None
    if horizon not in general.columns or horizon not in per_rule.columns:
        hcols = _horizon_columns(general)
        if not hcols or hcols[-1] not in per_rule.columns:
            return None
        horizon = hcols[-1]
    merged = general[["rule", horizon]].merge(
        per_rule[["rule", horizon]], on="rule", suffixes=("_general", "_per_rule")
    )
    if merged.empty:
        return None
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.scatter(
        merged[f"{horizon}_general"],
        merged[f"{horizon}_per_rule"],
        s=34,
        alpha=0.8,
        color="#2a6f97",
    )
    for _, row in merged.iterrows():
        ax.annotate(
            str(int(row["rule"])),
            (row[f"{horizon}_general"], row[f"{horizon}_per_rule"]),
            fontsize=7,
            xytext=(3, 3),
            textcoords="offset points",
        )
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(f"shared conditional model, {horizon.split('_h')[1]} steps")
    ax.set_ylabel(f"dedicated per-rule model, {horizon.split('_h')[1]} steps")
    ax.set_title("Learned dynamics: shared versus dedicated surrogates")
    path = out_dir / "general_vs_per_rule.png"
    _save(fig, path)
    return path


def plot_hybrid(df: pd.DataFrame, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hcols = _horizon_columns(df)
    if not hcols:
        raise ValueError("hybrid results need accuracy columns")
    hcol = "acc_h32" if "acc_h32" in df else hcols[-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for method, sub in df.groupby("method"):
        sub = sub.sort_values("oracle_fraction")
        axes[0].plot(sub["oracle_fraction"], sub[hcol], marker="o", markersize=3, label=method)
        axes[1].plot(sub["cost_seconds"], sub[hcol], marker="o", markersize=3, label=method)
    axes[0].set_xlabel("fraction of exact oracle calls")
    axes[0].set_ylabel(f"cell accuracy at {hcol.split('_h')[1]}")
    axes[0].set_title("Accuracy versus exact-evaluation budget")
    axes[0].legend(fontsize=7)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("estimated seconds")
    axes[1].set_ylabel(f"cell accuracy at {hcol.split('_h')[1]}")
    axes[1].set_title("Accuracy versus cost")
    axes[1].legend(fontsize=7)
    path = out_dir / "fidelity_pareto.png"
    _save(fig, path)
    return path


def plot_macro(results: dict, out_dir: str | Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    forecast = results["forecast"]
    pred = np.asarray(forecast["pred"])
    true = np.asarray(forecast["true"])
    history = np.asarray(forecast["history"])
    names = results["features"]
    paths = []
    for feature in ["density", "entropy2", "entropy4", "activity"]:
        if feature not in names:
            continue
        i = names.index(feature)
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        ax.plot(np.arange(history.shape[1]), history[:, :, i].mean(axis=0), color="0.5", label="history")
        ax.plot(
            np.arange(history.shape[1], history.shape[1] + true.shape[1]),
            true[:, :, i].mean(axis=0),
            label="exact",
            linewidth=2,
        )
        ax.plot(
            np.arange(history.shape[1], history.shape[1] + pred.shape[1]),
            pred[:, :, i].mean(axis=0),
            label="macro GRU",
            linewidth=2,
        )
        ax.set_xlabel("time")
        ax.set_ylabel(feature)
        ax.set_title(f"Macro forecast: {feature}")
        ax.legend(fontsize=7)
        paths.append(_save(fig, out_dir / f"macro_{feature}.png"))
    return paths


def plot_training_curve(history: Sequence[dict], path: str | Path) -> Path:
    path = Path(path)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    losses = [h["train_loss"] for h in history]
    ax.plot(losses)
    ax.set_xlabel("epoch")
    ax.set_ylabel("rollout loss")
    ax.set_title("Training curve")
    _save(fig, path)
    return path


def image_data_uri(path: str | Path) -> str:
    data = Path(path).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")
