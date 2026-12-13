import numpy as np
import torch

from lss.config import ModelConfig, TrainConfig
from lss.models.conv import build_model
from lss.train import load_checkpoint, save_checkpoint, train_model


def test_conv_shapes_1d_and_2d():
    cfg = ModelConfig(hidden=16, depth=2, kernel=5)
    model_1d = build_model(cfg, 1)
    x1 = torch.rand(4, 1, 21) > 0.5
    assert model_1d.predict_proba(x1.float()).shape == (4, 1, 21)
    assert model_1d.rollout(x1.float(), 3).shape == (4, 4, 1, 21)

    model_2d = build_model(cfg, 2)
    x2 = torch.rand(3, 1, 12, 12) > 0.5
    assert model_2d.predict_proba(x2.float()).shape == (3, 1, 12, 12)
    assert model_2d.rollout(x2.float(), 2).shape == (3, 3, 1, 12, 12)


def test_rule_conditioned_model_requires_rule_ids():
    cfg = ModelConfig(hidden=16, depth=2, kernel=5, rule_embedding=8)
    model = build_model(cfg, 1, num_rules=4)
    x = torch.zeros(2, 1, 15)
    try:
        model(x)
    except ValueError:
        pass
    else:
        raise AssertionError("expected missing rule_ids to raise")
    out = model(x, torch.tensor([0, 3]))
    assert out.shape == (2, 1, 15)


def test_tiny_training_and_checkpoint_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    train = rng.integers(0, 2, size=(6, 9, 15)).astype(np.uint8)
    val = rng.integers(0, 2, size=(3, 9, 15)).astype(np.uint8)
    cfg = ModelConfig(hidden=16, depth=1, kernel=5)
    model = build_model(cfg, 1)
    train_cfg = TrainConfig(
        epochs=1,
        batch_size=4,
        rollout_k=2,
        batches_per_epoch=1,
        device="cpu",
        seed=0,
        val_every=1,
    )
    summary, _ = train_model(model, train, val, train_cfg, 1)
    assert summary["epochs"] == 1
    assert len(summary["history"]) == 1
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, cfg, 1, "eca", 30, train_cfg)
    loaded, payload = load_checkpoint(path, device="cpu")
    assert payload["rule"] == 30
    assert loaded.n_parameters() == model.n_parameters()
