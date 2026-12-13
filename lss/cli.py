from __future__ import annotations

import argparse
import json
from pathlib import Path


from lss.ca import make_system
from lss.config import AtlasConfig, HybridConfig, MacroConfig, ModelConfig, TrainConfig
from lss.data import generate_trajectories
from lss.demo import run_demo
from lss.evaluate import benchmark_exact_step, benchmark_surrogate_step, evaluate_model, persistence_metrics
from lss.experiments.atlas import run_atlas
from lss.experiments.fidelity import run_fidelity, train_rule_ensemble
from lss.macro import run_macro_experiment
from lss.models.base import EnsembleSurrogate
from lss.models.conv import build_model
from lss.report import build_report
from lss.train import load_checkpoint, load_ensemble, save_checkpoint, set_seed, train_model, write_json


def _rules_from_arg(system: str, text: str | None) -> list:
    if system == "eca":
        if text is None or text.lower() in {"all", "256"}:
            return list(range(256))
        return [int(x) for x in text.split(",") if x.strip()]
    if text is None or text.lower() in {"all", "default"}:
        return ["B3/S23"]
    out = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        out.append(int(token) if token.isdigit() else token)
    return out


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--kernel", type=int, default=5)
    parser.add_argument("--arch", choices=["conv", "mlp"], default="conv")


def _add_train_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--rollout-k", type=int, default=6)
    parser.add_argument("--batches", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")


def cmd_atlas(args: argparse.Namespace) -> None:
    rules = _rules_from_arg(args.system, args.rules)
    model = ModelConfig(
        arch=args.arch,
        hidden=args.hidden,
        depth=args.depth,
        kernel=args.kernel,
        rule_embedding=64 if args.mode == "general" else 0,
    )
    train = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        rollout_k=args.rollout_k,
        batches_per_epoch=args.batches,
        device=args.device,
        seed=args.seed,
        val_every=max(5, args.epochs // 5),
        log_every=args.log_every,
    )
    config = AtlasConfig(
        system=args.system,
        rules=rules,
        mode=args.mode,
        train_n=args.train_n,
        val_n=args.val_n,
        test_n=args.test_n,
        steps=args.steps,
        size=args.size,
        ood_size=args.ood_size,
        train_density=(args.density_min, args.density_max),
        test_density=(args.density_min, args.density_max),
        ood_density=(args.ood_density_min, args.ood_density_max),
        seed=args.seed,
        model=model,
        train=train,
        horizons=tuple(int(x) for x in args.horizons.split(",")),
        device=args.device,
        out_dir=args.out,
        save_models=args.save_models,
    )
    df = run_atlas(config)
    print(f"wrote {Path(args.out) / ('atlas.csv' if args.mode == 'general' else 'atlas_per_rule.csv')} ({len(df)} rows)")


def cmd_train(args: argparse.Namespace) -> None:
    ca = make_system(args.system, args.rule)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.ensemble > 1:
        train_rule_ensemble(
            ca,
            out / "ensemble",
            n_models=args.ensemble,
            train_n=args.train_n,
            val_n=args.val_n,
            steps=args.steps,
            size=args.size,
            epochs=args.epochs,
            hidden=args.hidden,
            depth=args.depth,
            rollout_k=args.rollout_k,
            batches_per_epoch=args.batches,
            batch_size=args.batch_size,
            device=args.device,
            seed=args.seed,
        )
        print(f"wrote ensemble to {out / 'ensemble'}")
        return
    train = generate_trajectories(
        ca, n=args.train_n, steps=args.steps, size=args.size, seed=args.seed + 1, density=(args.density_min, args.density_max)
    )
    val = generate_trajectories(
        ca, n=args.val_n, steps=args.steps, size=args.size, seed=args.seed + 2, density=(args.density_min, args.density_max)
    )
    model_config = ModelConfig(arch=args.arch, hidden=args.hidden, depth=args.depth, kernel=args.kernel)
    set_seed(args.seed)
    model = build_model(model_config, ca.ndim)
    train_config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        rollout_k=args.rollout_k,
        batches_per_epoch=args.batches,
        device=args.device,
        seed=args.seed,
        val_every=max(5, args.epochs // 5),
        log_every=args.log_every,
    )
    summary, _ = train_model(
        model,
        train.states,
        val.states,
        train_config,
        ca.ndim,
        extra_metadata={"rule": ca.rule_id, "description": ca.description},
    )
    save_checkpoint(
        out / "model.pt",
        model,
        model_config,
        ca.ndim,
        ca.system_name,
        ca.rule_id,
        train_config,
        num_rules=None,
        metadata={"description": ca.description, "summary": {k: v for k, v in summary.items() if k != "history"}},
    )
    test = generate_trajectories(
        ca, n=args.test_n, steps=args.steps, size=args.size, seed=args.seed + 3, density=(args.density_min, args.density_max)
    )
    metrics, _ = evaluate_model(model, test.states, ca.ndim, [1, 2, 4, 8, 16, args.steps], device=args.device)
    persist = persistence_metrics(test.states, ca.ndim, [1, 2, 4, 8, 16, args.steps])
    payload = {
        "system": ca.description,
        "rule": ca.rule_id,
        "summary": {k: v for k, v in summary.items() if k != "history"},
        "metrics": metrics,
        "persistence": persist,
        "surrogate_step_us": benchmark_surrogate_step(model, ca.ndim, size=args.size, device=args.device) * 1e6,
        "exact_step_us": benchmark_exact_step(ca, size=args.size) * 1e6,
    }
    write_json(out / "metrics.json", payload)
    print(json.dumps(payload, indent=2))


def cmd_hybrid(args: argparse.Namespace) -> None:
    ca = make_system(args.system, args.rule)
    checkpoint = Path(args.checkpoint)
    if checkpoint.is_dir():
        ensemble, payload = load_ensemble(checkpoint, device=args.device)
    else:
        model, payload = load_checkpoint(checkpoint, device=args.device)
        ensemble = EnsembleSurrogate([model])
    config = HybridConfig(
        fractions=tuple(float(x) for x in args.fractions.split(",")),
        probe_steps=args.probe_steps,
        horizon=args.horizon,
        n_samples=args.samples,
        seed=args.seed,
        size=args.size,
        density=(args.density_min, args.density_max),
        device=args.device,
    )
    df = run_fidelity(ca, ensemble, config, args.out, rule_index=args.rule_index)
    print(df[["method", "oracle_fraction", "speedup", "acc_h32", "macro_mae"]].to_string(index=False) if "acc_h32" in df else df.to_string(index=False))
    print(f"wrote {Path(args.out) / 'fidelity.csv'}")


def cmd_macro(args: argparse.Namespace) -> None:
    config = MacroConfig(
        rule=args.rule,
        train_n=args.train_n,
        test_n=args.test_n,
        steps=args.steps,
        size=args.size,
        window=args.window,
        horizon=args.horizon,
        hidden=args.hidden,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
        out_dir=args.out,
    )
    results = run_macro_experiment(config)
    print(json.dumps({k: results[k] for k in ["gru", "persistence", "linear"]}, indent=2))
    print(f"wrote {Path(args.out) / 'macro_results.json'}")


def cmd_report(args: argparse.Namespace) -> None:
    path = build_report(
        args.out,
        atlas_csv=args.atlas,
        atlas_per_rule_csv=args.atlas_per_rule,
        hybrid_csv=args.hybrid,
        macro_json=args.macro,
        title=args.title,
    )
    print(f"wrote {path}")


def cmd_demo(args: argparse.Namespace) -> None:
    run_demo(args.out, quick=args.quick)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lss",
        description="Predictability-aware learned dynamical surrogates for scientific simulators",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("atlas", help="train surrogates across a rule family and measure predictability")
    p.add_argument("--system", choices=["eca", "life"], default="eca")
    p.add_argument("--mode", choices=["general", "per-rule"], default="general")
    p.add_argument("--rules", default="all", help="'all' or comma-separated rule ids / Life-like strings")
    p.add_argument("--out", default="results/atlas")
    p.add_argument("--train-n", type=int, default=24)
    p.add_argument("--val-n", type=int, default=8)
    p.add_argument("--test-n", type=int, default=12)
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--size", type=int, default=63)
    p.add_argument("--ood-size", type=int, default=None)
    p.add_argument("--density-min", type=float, default=0.25)
    p.add_argument("--density-max", type=float, default=0.75)
    p.add_argument("--ood-density-min", type=float, default=0.1)
    p.add_argument("--ood-density-max", type=float, default=0.9)
    p.add_argument("--horizons", default="1,2,4,8,16,32,48")
    p.add_argument("--save-models", action="store_true")
    p.add_argument("--log-every", type=int, default=10)
    _add_model_args(p)
    _add_train_args(p)
    p.set_defaults(func=cmd_atlas)

    p = sub.add_parser("train", help="train one surrogate or an ensemble for a single system")
    p.add_argument("--system", choices=["eca", "life"], default="eca")
    p.add_argument("--rule", default="30")
    p.add_argument("--out", default="results/train")
    p.add_argument("--train-n", type=int, default=48)
    p.add_argument("--val-n", type=int, default=12)
    p.add_argument("--test-n", type=int, default=16)
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--size", type=int, default=63)
    p.add_argument("--density-min", type=float, default=0.25)
    p.add_argument("--density-max", type=float, default=0.75)
    p.add_argument("--ensemble", type=int, default=1)
    p.add_argument("--log-every", type=int, default=10)
    _add_model_args(p)
    _add_train_args(p)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("hybrid", help="evaluate exact / surrogate / adaptive-fidelity policies")
    p.add_argument("--system", choices=["eca", "life"], default="eca")
    p.add_argument("--rule", default="30")
    p.add_argument("--checkpoint", required=True, help="ensemble directory or single model checkpoint")
    p.add_argument("--out", default="results/hybrid")
    p.add_argument("--rule-index", type=int, default=None, help="embedding index for a general rule-conditioned model")
    p.add_argument("--fractions", default="0.0,0.05,0.1,0.2,0.35,0.5,0.75,1.0")
    p.add_argument("--probe-steps", type=int, default=6)
    p.add_argument("--horizon", type=int, default=40)
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--size", type=int, default=63)
    p.add_argument("--density-min", type=float, default=0.25)
    p.add_argument("--density-max", type=float, default=0.75)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.set_defaults(func=cmd_hybrid)

    from lss.experiments.audit import add_audit_parser
    from lss.experiments.programs import add_programs

    add_audit_parser(sub)
    add_programs(sub)
    p = sub.add_parser("macro", help="learn and evaluate macro-feature dynamics")
    p.add_argument("--rule", type=int, default=30)
    p.add_argument("--out", default="results/macro")
    p.add_argument("--train-n", type=int, default=48)
    p.add_argument("--test-n", type=int, default=16)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--size", type=int, default=63)
    p.add_argument("--window", type=int, default=8)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.set_defaults(func=cmd_macro)

    p = sub.add_parser("report", help="build an HTML report from run artifacts")
    p.add_argument("--out", default="results/report")
    p.add_argument("--atlas", default=None)
    p.add_argument("--atlas-per-rule", default=None)
    p.add_argument("--hybrid", default=None)
    p.add_argument("--macro", default=None)
    p.add_argument("--title", default="Learned Scientific Simulators")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("demo", help="run a small end-to-end atlas, hybrid, and macro experiment")
    p.add_argument("--out", default="results/demo")
    p.add_argument("--quick", action="store_true")
    p.set_defaults(func=cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
