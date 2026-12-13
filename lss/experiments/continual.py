"""Predict before querying labels on a stream of changing ECA rules."""

from copy import deepcopy
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from lss.ca import ElementaryCA
from lss.config import ModelConfig
from lss.models.conv import build_model
from lss.train import save_checkpoint, write_json


def update(model, optimizer, x, y, steps):
    model.train()
    for _ in range(steps):
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        optimizer.step()
    model.eval()


def continual(
    out, rng, rules=(30, 90, 110, 30), rounds=12, queries=4, batch=32, horizon=8
):
    if not rules or min(rounds, queries, horizon) < 1 or queries > batch:
        raise ValueError(
            "require rules, positive rounds and horizon, and 1 <= queries <= batch"
        )
    cfg = ModelConfig(arch="mlp", hidden=32, depth=2, kernel=3)
    first = ElementaryCA(rules[0])

    def draw(ca):
        return ca.sample_states(batch, 63, rng, (0.15, 0.85))

    def tensor(x):
        return torch.from_numpy(x).float().unsqueeze(1)

    start = perf_counter()
    model = build_model(cfg, 1)
    warm = draw(first)
    update(
        model,
        torch.optim.Adam(model.parameters(), lr=0.025),
        tensor(warm),
        tensor(first.step(warm)),
        100,
    )
    models = {name: deepcopy(model) for name in ("frozen", "random", "uncertainty")}
    optimizers = {
        name: torch.optim.Adam(m.parameters(), lr=0.012) for name, m in models.items()
    }
    warm_seconds = perf_counter() - start
    rows = []
    for phase, rule in enumerate(rules):
        ca = ElementaryCA(rule)
        for t in range(rounds):
            x = draw(ca)
            inputs = tensor(x)
            random_order = rng.permutation(batch)
            for name, m in models.items():
                start = perf_counter()
                with torch.no_grad():
                    pred = m.rollout(inputs, horizon).squeeze(2).numpy()
                    p = m.predict_proba(inputs)
                    uncertainty = (p * (1 - p)).mean((1, 2)).numpy()
                elapsed = perf_counter() - start
                indices = (
                    random_order[:queries]
                    if name == "random"
                    else np.argsort(-uncertainty)[:queries]
                )
                if name == "frozen":
                    indices = indices[:0]
                if len(indices):
                    start = perf_counter()
                    labels = ca.step(x[indices])
                    update(m, optimizers[name], inputs[indices], tensor(labels), 10)
                    elapsed += perf_counter() - start
                rows.append(
                    dict(
                        phase=phase,
                        rule=rule,
                        round=t,
                        method=name,
                        queried=len(indices),
                        indices=" ".join(map(str, indices)),
                        seconds=elapsed,
                        uncertainty=float(uncertainty.mean()),
                        prediction=pred,
                    )
                )
            truth = ca.run(x, horizon)
            for row in rows[-len(models) :]:
                pred = row.pop("prediction")
                row.update(
                    one_step=(pred[:, 1] == truth[:, 1]).mean(),
                    final=(pred[:, -1] == truth[:, -1]).mean(),
                    exact=(pred[:, -1] == truth[:, -1]).all(1).mean(),
                )
    df = pd.DataFrame(rows)
    df.to_csv(out / "stream.csv", index=False)
    for name, m in models.items():
        save_checkpoint(
            out / "models" / f"{name}.pt",
            m,
            cfg,
            1,
            "eca",
            rules[-1] if name != "frozen" else rules[0],
            None,
            metadata={"schedule": rules, "method": name},
        )
    summary = dict(
        warm_steps=batch,
        warm_seconds=warm_seconds,
        verification_steps=len(rules) * rounds * batch * horizon,
        phases=df.groupby(["phase", "rule", "method"], as_index=False)
        .agg(
            one_step=("one_step", "mean"),
            final=("final", "mean"),
            entry=("final", "first"),
            exit=("final", "last"),
            queries=("queried", "sum"),
            seconds=("seconds", "sum"),
        )
        .to_dict("records"),
    )
    write_json(out / "summary.json", summary)
    return summary
