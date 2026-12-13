import pandas as pd

from lss.ca import ElementaryCA
from lss.config import AtlasConfig, HybridConfig, MacroConfig, ModelConfig, TrainConfig
from lss.experiments.atlas import run_atlas
from lss.experiments.fidelity import run_fidelity
from lss.models.base import EnsembleSurrogate
from lss.models.conv import build_model
from lss.macro import run_macro_experiment


def _models(ndim=1):
    cfg = ModelConfig(hidden=16, depth=1, kernel=5)
    return EnsembleSurrogate([build_model(cfg, ndim), build_model(cfg, ndim)])


def test_hybrid_routing_and_exact_budget(tmp_path):
    ca = ElementaryCA(30)
    ensemble = _models(1)
    cfg = HybridConfig(
        fractions=(0.0, 0.5, 1.0),
        probe_steps=2,
        horizon=8,
        n_samples=4,
        size=15,
        device="cpu",
    )
    results = run_fidelity(ca, ensemble, cfg, tmp_path)
    assert isinstance(results, pd.DataFrame)
    assert {"surrogate", "exact", "trajectory_routing", "step_oracle"}.issubset(set(results["method"]))
    route = results[results["method"] == "trajectory_routing"].sort_values("oracle_fraction")
    assert route["acc_h8"].iloc[-1] == 1.0
    assert (tmp_path / "fidelity.csv").exists()


def test_tiny_atlas_general(tmp_path):
    cfg = AtlasConfig(
        rules=[30, 90],
        mode="general",
        train_n=4,
        val_n=2,
        test_n=2,
        steps=8,
        size=15,
        ood_size=23,
        model=ModelConfig(hidden=16, depth=1, kernel=5, rule_embedding=8),
        train=TrainConfig(
            epochs=1,
            batch_size=4,
            rollout_k=2,
            batches_per_epoch=1,
            device="cpu",
            seed=0,
            val_every=1,
        ),
        horizons=(1, 4, 8),
        device="cpu",
        out_dir=str(tmp_path),
    )
    df = run_atlas(cfg)
    assert len(df) == 2
    assert {"acc_h8", "ood_acc_h8", "persist_acc_h8"}.issubset(df.columns)
    assert (tmp_path / "atlas.csv").exists()


def test_tiny_macro(tmp_path):
    cfg = MacroConfig(
        rule=30,
        train_n=8,
        test_n=3,
        steps=20,
        size=31,
        window=4,
        horizon=6,
        hidden=16,
        epochs=2,
        batch_size=16,
        device="cpu",
        out_dir=str(tmp_path),
    )
    results = run_macro_experiment(cfg)
    assert results["horizon"] == 6
    assert "gru" in results and "persistence" in results
    assert (tmp_path / "macro_results.json").exists()
