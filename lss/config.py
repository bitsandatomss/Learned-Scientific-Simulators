from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import torch


def resolve_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class ModelConfig:
    arch: str = "conv"
    hidden: int = 64
    depth: int = 3
    kernel: int = 5
    rule_embedding: int = 0
    dropout: float = 0.0
    groups: int = 4

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrainConfig:
    epochs: int = 80
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    rollout_k: int = 6
    batches_per_epoch: int = 32
    grad_clip: float = 1.0
    device: str = "auto"
    seed: int = 0
    val_every: int = 10
    log_every: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AtlasConfig:
    system: str = "eca"
    rules: list[int] = field(default_factory=lambda: list(range(256)))
    mode: str = "general"
    train_n: int = 24
    val_n: int = 8
    test_n: int = 12
    steps: int = 48
    size: int = 63
    ood_size: int | None = None
    train_density: tuple[float, float] = (0.25, 0.75)
    test_density: tuple[float, float] = (0.25, 0.75)
    ood_density: tuple[float, float] = (0.1, 0.9)
    seed: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    horizons: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 48)
    device: str = "auto"
    out_dir: str = "results/atlas"
    save_models: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["model"] = self.model.to_dict()
        data["train"] = self.train.to_dict()
        return data


@dataclass
class HybridConfig:
    fractions: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
    probe_steps: int = 6
    horizon: int = 48
    n_samples: int = 24
    seed: int = 0
    size: int = 63
    density: tuple[float, float] = (0.25, 0.75)
    device: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MacroConfig:
    rule: int = 30
    train_n: int = 48
    test_n: int = 16
    steps: int = 64
    size: int = 63
    window: int = 8
    horizon: int = 24
    hidden: int = 64
    epochs: int = 150
    batch_size: int = 64
    lr: float = 1e-3
    seed: int = 0
    device: str = "auto"
    out_dir: str = "results/macro"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
