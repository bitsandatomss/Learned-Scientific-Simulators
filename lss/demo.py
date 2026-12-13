from __future__ import annotations

from pathlib import Path

from lss.ca import make_system
from lss.config import AtlasConfig, HybridConfig, MacroConfig, ModelConfig, TrainConfig
from lss.experiments.atlas import run_atlas
from lss.experiments.fidelity import run_fidelity, train_rule_ensemble
from lss.macro import run_macro_experiment
from lss.report import build_report


def run_demo(out_dir: str | Path = "results/demo", quick: bool = False) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if quick:
        rules = [0, 22, 30, 54, 90, 110, 184, 250]
        train_n, test_n, steps, epochs, batches = 16, 10, 32, 40, 16
        ensemble_members, ensemble_epochs = 2, 8
    else:
        rules = list(range(256))
        train_n, test_n, steps, epochs, batches = 20, 10, 40, 60, 20
        ensemble_members, ensemble_epochs = 3, 12

    atlas_dir = out_dir / "atlas"
    atlas_config = AtlasConfig(
        system="eca",
        rules=rules,
        mode="general",
        train_n=train_n,
        val_n=8,
        test_n=test_n,
        steps=steps,
        size=63,
        train_density=(0.25, 0.75),
        test_density=(0.25, 0.75),
        seed=7,
        model=ModelConfig(arch="conv", hidden=64, depth=3, kernel=5, rule_embedding=64),
        train=TrainConfig(
            epochs=epochs,
            batch_size=64,
            lr=1e-3,
            rollout_k=6,
            batches_per_epoch=batches,
            device="auto",
            seed=7,
            val_every=max(5, epochs // 4),
        ),
        horizons=(1, 2, 4, 8, 16, 32, steps),
        device="auto",
        out_dir=str(atlas_dir),
        save_models=False,
    )
    print("=== 1/3 predictability atlas ===")
    atlas = run_atlas(atlas_config)
    print(f"atlas rows: {len(atlas)}, mean acc@16: {atlas['acc_h16'].mean():.3f}")

    print("=== 1b/3 dedicated per-rule surrogates ===")
    per_rule_rules = [30, 90, 110] if quick else [30, 54, 90, 110, 184]
    per_rule_dir = out_dir / "atlas_per_rule"
    per_rule_config = AtlasConfig(
        system="eca",
        rules=per_rule_rules,
        mode="per-rule",
        train_n=20,
        val_n=8,
        test_n=10,
        steps=steps,
        size=63,
        train_density=(0.25, 0.75),
        test_density=(0.25, 0.75),
        seed=19,
        model=ModelConfig(arch="conv", hidden=64, depth=3, kernel=5, rule_embedding=0),
        train=TrainConfig(
            epochs=24 if quick else 30,
            batch_size=64,
            lr=1e-3,
            rollout_k=6,
            batches_per_epoch=10,
            device="auto",
            seed=19,
            val_every=12,
            log_every=10,
        ),
        horizons=(1, 2, 4, 8, 16, 32, steps),
        device="auto",
        out_dir=str(per_rule_dir),
        save_models=False,
    )
    per_rule = run_atlas(per_rule_config)
    print(f"per-rule rows: {len(per_rule)}, mean acc@16: {per_rule['acc_h16'].mean():.3f}")

    print("=== 2/3 adaptive fidelity (Game of Life B3/S23) ===")
    ca = make_system("life", "B3/S23")
    ensemble_dir = out_dir / "fidelity" / "models"
    train_rule_ensemble(
        ca,
        ensemble_dir,
        n_models=ensemble_members,
        train_n=16 if quick else 24,
        val_n=6 if quick else 8,
        steps=24 if quick else 32,
        size=24,
        hidden=48,
        depth=2,
        rollout_k=4,
        epochs=ensemble_epochs,
        batches_per_epoch=8 if quick else 10,
        device="auto",
        seed=11,
    )
    from lss.train import load_ensemble

    ensemble, _ = load_ensemble(ensemble_dir, device="auto")
    hybrid_config = HybridConfig(
        fractions=(0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0),
        probe_steps=4,
        horizon=24 if quick else 32,
        n_samples=24,
        seed=13,
        size=24,
        density=(0.25, 0.75),
        device="auto",
    )
    fidelity = run_fidelity(ca, ensemble, hybrid_config, out_dir / "fidelity")
    route = fidelity[fidelity["method"] == "trajectory_routing"].sort_values("oracle_fraction")
    if len(route):
        acc_col = [c for c in route.columns if c.startswith("acc_h")][-1]
        print(f"routing accuracy at full budget ({acc_col}): {route[acc_col].iloc[-1]:.3f}")

    print("=== 3/3 learned effective dynamics (ECA rule 30) ===")
    macro_config = MacroConfig(
        rule=30,
        train_n=48,
        test_n=16,
        steps=64,
        size=63,
        window=8,
        horizon=24,
        epochs=120,
        seed=17,
        device="auto",
        out_dir=str(out_dir / "macro"),
    )
    run_macro_experiment(macro_config)

    report = build_report(
        out_dir,
        atlas_csv=atlas_dir / "atlas.csv",
        atlas_per_rule_csv=per_rule_dir / "atlas_per_rule.csv",
        hybrid_csv=out_dir / "fidelity" / "fidelity.csv",
        macro_json=out_dir / "macro" / "macro_results.json",
        title="Learned Scientific Simulators: a predictability-aware atlas",
    )
    print(f"report: {report}")
    return report
