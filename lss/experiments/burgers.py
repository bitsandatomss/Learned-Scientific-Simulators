"""Periodic viscous Burgers benchmark with a conservative learned field predictor."""

from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from lss.train import write_json


def restrict(x, cells):
    return x.reshape(*x.shape[:-1], cells, -1).mean(-1)


def solve(initial, viscosity, duration=0.2, frames=4):
    """Finite volume Rusanov flux and centered diffusion on a unit ring."""
    u = np.asarray(initial, dtype=float).copy()
    if viscosity <= 0 or duration <= 0 or frames < 1:
        raise ValueError("positive viscosity, duration and frame count required")
    n = u.shape[-1]
    rate = n * max(1.0, np.abs(u).max()) + 2 * viscosity * n * n
    substeps = max(1, int(np.ceil(duration * rate / (0.65 * frames))))
    dt_dx = duration * n / (frames * substeps)
    result = []
    for _ in range(frames):
        for _ in range(substeps):
            right = np.roll(u, -1, -1)
            speed = np.maximum(np.abs(u), np.abs(right))
            flux = 0.25 * (u * u + right * right) - (0.5 * speed + viscosity * n) * (
                right - u
            )
            u -= dt_dx * (flux - np.roll(flux, 1, -1))
        result.append(u.copy())
    return np.stack(result, 1), frames * substeps


def fields(coeff, n):
    modes = np.arange(1, 4)
    phase = 2 * np.pi * modes[:, None] * (np.arange(n) + 0.5) / n
    basis = (
        np.concatenate([np.sin(phase), np.cos(phase)])
        * np.tile(np.sinc(modes / n), 2)[:, None]
    )
    return coeff @ basis


class FieldNet(nn.Module):
    def __init__(self):
        super().__init__()

        def layer(a, b, d):
            return nn.Conv1d(
                a, b, 5, padding=2 * d, dilation=d, padding_mode="circular"
            )

        self.net = nn.Sequential(
            layer(1, 32, 1),
            nn.GELU(),
            layer(32, 32, 2),
            nn.GELU(),
            layer(32, 32, 4),
            nn.GELU(),
            layer(32, 4, 1),
        )

    def forward(self, x):
        change = self.net(x[:, None])
        return x[:, None] + change - change.mean(-1, keepdim=True)


def burgers(
    out, rng, fine=512, train=96, samples=32, epochs=160, viscosity=0.003, fraction=0.25
):
    if (
        fine < 128
        or fine % 64
        or min(train, samples, epochs) < 1
        or not 0 <= fraction <= 1
        or viscosity <= 0
    ):
        raise ValueError(
            "require fine multiple of 64 >=128, positive counts and viscosity, fraction in [0,1]"
        )

    def draw(n):
        coeff = rng.normal(size=(n, 6)) / np.tile([1, 2, 3], 2)
        return coeff / np.abs(coeff).sum(1, keepdims=True)

    start = perf_counter()
    initial = fields(draw(train), fine)
    target, train_steps = solve(initial, viscosity)
    x = torch.tensor(restrict(initial, 64), dtype=torch.float32)
    y = torch.tensor(restrict(target, 64), dtype=torch.float32)
    generation = perf_counter() - start
    start = perf_counter()
    model = FieldNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = (model(x) - y).square().mean()
        loss.backward()
        optimizer.step()
    model.eval()
    fit = perf_counter() - start
    (out / "models").mkdir(exist_ok=True)
    torch.save(model.state_dict(), out / "models" / "field.pt")
    rows = []
    for split, nu in [("iid", viscosity), ("lower_viscosity", viscosity / 4)]:
        coeff = draw(samples)
        initial = fields(coeff, fine)
        coarse = restrict(initial, 64)
        start = perf_counter()
        with torch.no_grad():
            learned = model(torch.tensor(coarse, dtype=torch.float32)).numpy()
        inference = perf_counter() - start
        start = perf_counter()
        baseline, coarse_steps = solve(coarse, nu)
        cheap = perf_counter() - start
        start = perf_counter()
        score = np.sqrt(((learned - baseline) ** 2).mean((1, 2)))
        mask = np.zeros(samples, dtype=bool)
        mask[np.argsort(-score)[: round(samples * fraction)]] = True
        hybrid = learned.copy()
        routed_steps = 0
        if mask.any():
            refined, routed_steps = solve(initial[mask], nu)
            hybrid[mask] = restrict(refined, 64)
        policy = inference + cheap + perf_counter() - start
        start = perf_counter()
        truth, steps = solve(initial, nu)
        truth = restrict(truth, 64)
        elapsed = perf_counter() - start
        check, check_steps = solve(fields(coeff[:4], fine * 2), nu)
        grid_error = np.sqrt(np.mean((restrict(check, 64) - truth[:4]) ** 2))
        for method, pred, seconds, boards in [
            ("persistence", np.broadcast_to(coarse[:, None], truth.shape), None, 0),
            ("coarse", baseline, cheap, 0),
            ("learned", learned, inference, 0),
            ("hybrid", hybrid, policy, int(mask.sum())),
            ("reference", truth, elapsed, samples),
        ]:
            mse = ((pred - truth) ** 2).mean((1, 2))
            rows.append(
                dict(
                    split=split,
                    method=method,
                    viscosity=nu,
                    rmse=np.sqrt(mse.mean()),
                    worst_case_rmse=np.sqrt(mse.max()),
                    mass_drift=np.abs(pred.mean(-1) - coarse.mean(-1)[:, None]).max(),
                    seconds=seconds,
                    fine_solves=boards,
                    fine_updates=fine
                    * boards
                    * (steps if method == "reference" else routed_steps),
                    coarse_updates=coarse_steps * 64 * samples
                    if method in ("coarse", "hybrid")
                    else 0,
                    break_even_batches=(generation + fit) / (elapsed - seconds)
                    if method in ("learned", "hybrid") and seconds < elapsed
                    else None,
                )
            )
        np.savez_compressed(
            out / f"{split}.npz",
            initial=coarse,
            coeff=coeff,
            reference=truth,
            learned=learned,
            coarse=baseline,
            hybrid=hybrid,
            routed=mask,
            disagreement=score,
            grid_rmse=grid_error,
            check_steps=check_steps,
        )
        rows[-1]["grid_rmse"] = grid_error
    pd.DataFrame(rows).to_csv(out / "comparison.csv", index=False)
    summary = dict(
        data_seconds=generation,
        fit_seconds=fit,
        training_updates=train_steps * fine * train,
        results=rows,
    )
    write_json(out / "summary.json", summary)
    return summary
