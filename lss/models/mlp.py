from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from lss.config import ModelConfig
from lss.models.base import Surrogate
from lss.models.conv import _pad_circular


class PatchMLP(Surrogate):
    def __init__(self, ndim: int, config: ModelConfig, num_rules: int | None = None):
        super().__init__()
        self.ndim = ndim
        self.kernel = config.kernel
        self.padding = config.kernel // 2
        in_dim = config.kernel if ndim == 1 else config.kernel * config.kernel
        hidden = int(config.hidden)
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.GELU()]
        for _ in range(max(0, config.depth - 1)):
            layers += [nn.Linear(hidden, hidden), nn.GELU()]
            if config.dropout > 0:
                layers.append(nn.Dropout(config.dropout))
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)
        self.rule_embedding = (
            nn.Embedding(int(num_rules), hidden) if config.rule_embedding and num_rules else None
        )

    def _patch_embed(self, x: torch.Tensor) -> torch.Tensor:
        padded = _pad_circular(x, self.ndim, self.padding)
        if self.ndim == 1:
            patches = padded.unfold(-1, self.kernel, 1)
            return patches.squeeze(1)
        patches = F.unfold(padded, kernel_size=self.kernel, stride=1)
        return patches.permute(0, 2, 1)

    def forward(self, x: torch.Tensor, rule_ids: torch.Tensor | None = None) -> torch.Tensor:
        if self.ndim == 1:
            batch = x.shape[0]
        else:
            batch, _, height, width = x.shape
        h = self._patch_embed(x)
        for i, layer in enumerate(self.net):
            h = layer(h)
            if i == 1 and self.rule_embedding is not None:
                if rule_ids is None:
                    raise ValueError("rule_ids are required by a rule-conditioned model")
                h = h + self.rule_embedding(rule_ids)[:, None, :]
        out = h.squeeze(-1)
        if self.ndim == 1:
            return out[:, None, :]
        return out.reshape(batch, 1, height, width)
