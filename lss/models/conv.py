from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from lss.config import ModelConfig
from lss.models.base import Surrogate


def _pad_circular(x: torch.Tensor, ndim: int, padding: int) -> torch.Tensor:
    if padding == 0:
        return x
    if ndim == 1:
        return F.pad(x, (padding, padding), mode="circular")
    if ndim == 2:
        return F.pad(x, (padding, padding, padding, padding), mode="circular")
    raise ValueError(f"unsupported ndim: {ndim}")


def _conv(ndim: int, in_ch: int, out_ch: int, kernel: int) -> nn.Module:
    if ndim == 1:
        return nn.Conv1d(in_ch, out_ch, kernel, padding=0, bias=False)
    if ndim == 2:
        return nn.Conv2d(in_ch, out_ch, kernel, padding=0, bias=False)
    raise ValueError(f"unsupported ndim: {ndim}")


class ResidualBlock(nn.Module):
    def __init__(self, ndim: int, hidden: int, kernel: int, groups: int, dropout: float = 0.0):
        super().__init__()
        self.ndim = ndim
        self.padding = kernel // 2
        self.conv1 = _conv(ndim, hidden, hidden, kernel)
        self.conv2 = _conv(ndim, hidden, hidden, kernel)
        self.norm1 = nn.GroupNorm(groups, hidden)
        self.norm2 = nn.GroupNorm(groups, hidden)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = _pad_circular(x, self.ndim, self.padding)
        h = self.conv1(h)
        h = F.gelu(self.norm1(h))
        h = self.dropout(h)
        h = _pad_circular(h, self.ndim, self.padding)
        h = self.conv2(h)
        h = self.norm2(h)
        return F.gelu(x + h)


class ConvSurrogate(Surrogate):
    def __init__(
        self,
        ndim: int,
        config: ModelConfig,
        num_rules: int | None = None,
    ):
        super().__init__()
        self.ndim = ndim
        hidden = int(config.hidden)
        if hidden % config.groups != 0:
            raise ValueError("hidden must be divisible by groups")
        self.padding = config.kernel // 2
        self.input = _conv(ndim, 1, hidden, config.kernel)
        self.blocks = nn.ModuleList(
            [
                ResidualBlock(ndim, hidden, config.kernel, config.groups, config.dropout)
                for _ in range(config.depth)
            ]
        )
        self.output = nn.Conv1d(hidden, 1, 1) if ndim == 1 else nn.Conv2d(hidden, 1, 1)
        self.rule_embedding = (
            nn.Embedding(int(num_rules), hidden) if config.rule_embedding and num_rules else None
        )

    def forward(self, x: torch.Tensor, rule_ids: torch.Tensor | None = None) -> torch.Tensor:
        h = _pad_circular(x, self.ndim, self.padding)
        h = self.input(h)
        if self.rule_embedding is not None:
            if rule_ids is None:
                raise ValueError("rule_ids are required by a rule-conditioned model")
            emb = self.rule_embedding(rule_ids)
            if self.ndim == 1:
                h = h + emb[:, :, None]
            else:
                h = h + emb[:, :, None, None]
        for block in self.blocks:
            h = block(h)
        return self.output(h)


def build_model(config: ModelConfig, ndim: int, num_rules: int | None = None) -> Surrogate:
    if config.arch == "conv":
        return ConvSurrogate(ndim, config, num_rules=num_rules)
    if config.arch == "mlp":
        from lss.models.mlp import PatchMLP

        return PatchMLP(ndim, config, num_rules=num_rules)
    raise ValueError(f"unknown architecture: {config.arch}")
