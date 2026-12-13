"""Calibrate an oracle policy, then independently audit it under shift."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from lss.ca import make_system
from lss.hybrid import risk_scores, surrogate_prediction
from lss.reliability import calibrate, local_rollout, losses
from lss.train import load_ensemble, write_json


def plot_frontier(frame, comparison, args, out):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 4.4), layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    for ax, (split, group) in zip(axes, frame.groupby("split", sort=False)):
        for name, data in group.groupby("score"):
            budget = data.oracle_steps / (args.samples * args.horizon)
            ax.plot(budget, data.failure_rate, label=name.capitalize(), lw=2)
        ax.plot(
            budget,
            data.random_expected,
            "--",
            color="#4b5563",
            label="Random expectation",
        )
        for method, marker in [("policy", "o"), ("local_online", "D")]:
            row = comparison[
                (comparison.split == split) & (comparison.method == method)
            ]
            ax.scatter(
                row.oracle_fraction,
                row.failure_rate,
                marker=marker,
                s=60,
                label=method.replace("_", " ").capitalize(),
                zorder=4,
                clip_on=False,
            )
        ax.set_title(
            {
                "iid": "In distribution",
                "dense": "Dense starts",
                "larger": "Double width",
            }[split]
        )
        ax.set_xlabel("Fraction of exact board steps")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Fraction of trajectories failing")
    axes[2].legend(fontsize=8)
    fig.suptitle(
        f"Worst {args.target} error above {args.tolerance:g} through step {args.horizon}"
    )
    fig.savefig(out / "frontier.png", dpi=160)


def add_audit_parser(sub):
    p = sub.add_parser(
        "audit", help="calibrate a failure limit and test oracle allocation"
    )
    p.add_argument("--checkpoint", required=True, help="single-rule ensemble directory")
    p.add_argument("--out", default="results/audit")
    p.add_argument("--target", choices=["cell", "density"], default="cell")
    p.add_argument("--tolerance", type=float, default=0.2)
    p.add_argument("--risk", type=float, default=0.1)
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--device", default="auto")
    for key, value in dict(
        size=24,
        horizon=16,
        probe=3,
        pilot=128,
        calibration=512,
        samples=256,
        seed=42,
        batch=32,
    ).items():
        p.add_argument("--" + key, type=int, default=value)
    p.set_defaults(func=run_audit)


def run_audit(args):
    if (
        min(
            args.size,
            args.horizon,
            args.probe,
            args.pilot,
            args.calibration,
            args.samples,
            args.batch,
        )
        < 1
    ):
        raise ValueError("sizes and counts must be positive")
    if not 0 <= args.tolerance <= 1 or args.probe > args.horizon:
        raise ValueError("require tolerance in [0,1] and probe <= horizon")
    ensemble, meta = load_ensemble(args.checkpoint, args.device)
    if meta.get("num_rules") or len(ensemble.models) < 2:
        raise ValueError("use a dedicated ensemble with at least two members")
    ca = make_system(meta["system"], meta["rule"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    options = dict(device=meta["device"], batch_size=args.batch)
    h = args.horizon
    streams = iter(np.random.SeedSequence(args.seed).spawn(5))
    records, comparisons, curves = [], [], []
    timings = {}
    tables = {}

    def sample(n, size, density=(0.25, 0.75)):
        return ca.sample_states(n, size, np.random.default_rng(next(streams)), density)

    def scores(x, probe=True):
        disagreement = (
            risk_scores(ensemble, x[:, None], args.probe, **options) if probe else None
        )
        if probe and not np.isfinite(disagreement).all():
            raise ValueError("non-finite ensemble score")
        return dict(
            all=np.zeros(len(x)),
            disagreement=disagreement,
            density=x.reshape(len(x), -1).mean(1),
            sparsity=1 - x.reshape(len(x), -1).mean(1),
        )

    def predict(x):
        return surrogate_prediction(ensemble, x[:, None], h, **options)

    start = perf_counter()
    pilot = scores(sample(args.pilot, args.size))
    x = sample(args.calibration, args.size)
    calibration = scores(x)
    errors = losses(predict(x), ca.run(x, h))
    gate, candidates = calibrate(
        pilot, calibration, errors[args.target] > args.tolerance, args.risk, args.delta
    )
    timings["setup"] = perf_counter() - start
    pd.DataFrame(candidates).to_csv(out / "calibration.csv", index=False)

    for split, size, density in [
        ("iid", args.size, (0.25, 0.75)),
        ("dense", args.size, (0.8, 0.95)),
        ("larger", args.size * 2, (0.25, 0.75)),
    ]:
        n = args.samples
        x = sample(n, size, density)
        start = perf_counter()
        s = scores(x, probe=gate is not None and gate.score == "disagreement")
        keep = gate.select(s) if gate else np.zeros(n, bool)
        routed = np.empty((n, h + 1, *x.shape[1:]), dtype=np.uint8)
        if keep.any():
            routed[keep] = predict(x[keep])
        if (~keep).any():
            routed[~keep] = ca.run(x[~keep], h)
        timings[split + "_policy"] = perf_counter() - start
        if s["disagreement"] is None:
            s = scores(x)
        start = perf_counter()
        local, queries, tables[split] = local_rollout(ca, x, h)
        timings[split + "_local"] = perf_counter() - start
        start = perf_counter()
        truth = ca.run(x, h)
        timings[split + "_exact"] = perf_counter() - start
        if not np.array_equal(local, truth):
            raise RuntimeError("local rule reconstruction failed verification")
        start = perf_counter()
        raw = predict(x)
        timings[split + "_surrogate"] = perf_counter() - start
        if not np.array_equal(raw[keep], routed[keep]):
            raise RuntimeError(
                "batch-dependent predictions invalidate replay, try --batch 1"
            )
        err = losses(raw, truth)
        loss = err[args.target]
        failed = loss > args.tolerance
        records.append(
            pd.DataFrame(
                dict(
                    split=split,
                    sample=np.arange(n),
                    accepted=keep,
                    failed=failed,
                    disagreement=s["disagreement"],
                    initial_density=s["density"],
                    **err,
                )
            )
        )
        for method, calls, residual in [
            ("surrogate", 0, loss),
            ("policy", int((~keep).sum()) * h, loss * keep),
            ("random_expected", int((~keep).sum()) * h, None),
            ("local_online", queries, np.zeros(n)),
            ("exact", n * h, np.zeros(n)),
        ]:
            comparisons.append(
                dict(
                    split=split,
                    method=method,
                    oracle_steps=calls,
                    oracle_fraction=calls / (n * h),
                    mean_loss=residual.mean()
                    if residual is not None
                    else loss.mean() * keep.mean(),
                    failure_rate=(residual > args.tolerance).mean()
                    if residual is not None
                    else failed.mean() * keep.mean(),
                    accepted_risk=failed[keep].mean()
                    if method == "policy" and keep.any()
                    else None,
                    seconds=timings.get(split + "_" + method.removesuffix("_online")),
                )
            )
        for name, score in [
            ("disagreement", s["disagreement"]),
            ("density", s["density"]),
            ("sparsity", s["sparsity"]),
            ("hindsight", loss),
        ]:
            order = np.argsort(-score, kind="stable")
            remaining = failed.sum() - np.r_[0, np.cumsum(failed[order])]
            for k, count in enumerate(remaining):
                curves.append(
                    dict(
                        split=split,
                        score=name,
                        oracle_steps=k * h,
                        failure_rate=count / n,
                        random_expected=failed.mean() * (n - k) / n,
                    )
                )

    df = pd.DataFrame(comparisons)
    df.to_csv(out / "comparison.csv", index=False)
    pd.concat(records).to_csv(out / "trajectories.csv", index=False)
    frontier = pd.DataFrame(curves)
    frontier.to_csv(out / "frontier.csv", index=False)
    plot_frontier(frontier, df, args, out)
    write_json(
        out / "audit.json",
        dict(
            settings={k: v for k, v in vars(args).items() if k != "func"},
            checkpoint_sha256=sha256(
                (Path(args.checkpoint) / "ensemble.pt").read_bytes()
            ).hexdigest(),
            system=ca.description,
            device=meta["device"],
            torch=torch.__version__,
            numpy=np.__version__,
            gate=asdict(gate) if gate else None,
            timings_seconds=timings,
            local_tables=tables,
            calibration_steps=args.calibration * h,
            verification_steps=3 * n * h,
            training_metadata=meta.get("metadata"),
            training_config=meta.get("train_config"),
        ),
    )
    print(gate or "No eligible gate. Routing all cases to exact simulation.")
    print(df.to_string(index=False))
