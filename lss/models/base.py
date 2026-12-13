from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class Surrogate(nn.Module):
    ndim: int = 1

    def forward(self, x: torch.Tensor, rule_ids: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError

    def predict_proba(self, x: torch.Tensor, rule_ids: torch.Tensor | None = None) -> torch.Tensor:
        return torch.sigmoid(self.forward(x, rule_ids))

    def rollout(
        self,
        x0: torch.Tensor,
        steps: int,
        rule_ids: torch.Tensor | None = None,
        hard: bool = True,
    ) -> torch.Tensor:
        outputs = [x0]
        cur = x0
        for _ in range(steps):
            prob = self.predict_proba(cur, rule_ids)
            cur = (prob > 0.5).to(prob.dtype) if hard else prob
            outputs.append(cur)
        return torch.stack(outputs, dim=1)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class EnsembleSurrogate(nn.Module):
    def __init__(self, models: Sequence[Surrogate]):
        super().__init__()
        if not models:
            raise ValueError("an ensemble needs at least one model")
        self.models = nn.ModuleList(models)
        self.ndim = models[0].ndim

    def predict_proba_all(self, x: torch.Tensor, rule_ids: torch.Tensor | None = None) -> torch.Tensor:
        return torch.stack([m.predict_proba(x, rule_ids) for m in self.models], dim=0)

    def predict_proba(self, x: torch.Tensor, rule_ids: torch.Tensor | None = None) -> torch.Tensor:
        return self.predict_proba_all(x, rule_ids).mean(dim=0)

    def disagreement(self, x: torch.Tensor, rule_ids: torch.Tensor | None = None) -> torch.Tensor:
        probs = self.predict_proba_all(x, rule_ids)
        return probs.var(dim=0, unbiased=False)

    def rollout(
        self,
        x0: torch.Tensor,
        steps: int,
        rule_ids: torch.Tensor | None = None,
        hard: bool = True,
    ) -> torch.Tensor:
        outputs = [x0]
        cur = x0
        for _ in range(steps):
            prob = self.predict_proba(cur, rule_ids)
            cur = (prob > 0.5).to(prob.dtype) if hard else prob
            outputs.append(cur)
        return torch.stack(outputs, dim=1)

    def rollout_all(
        self,
        x0: torch.Tensor,
        steps: int,
        rule_ids: torch.Tensor | None = None,
        hard: bool = True,
    ) -> torch.Tensor:
        return torch.stack([m.rollout(x0, steps, rule_ids, hard=hard) for m in self.models], dim=0)

    def n_parameters(self) -> int:
        return sum(m.n_parameters() for m in self.models)


class PersistenceSurrogate(Surrogate):
    def __init__(self, ndim: int = 1):
        super().__init__()
        self.ndim = ndim

    def forward(self, x: torch.Tensor, rule_ids: torch.Tensor | None = None) -> torch.Tensor:
        return torch.logit(x.clamp(1e-4, 1 - 1e-4))

    def predict_proba(self, x: torch.Tensor, rule_ids: torch.Tensor | None = None) -> torch.Tensor:
        return x
