from pathlib import Path

import numpy as np
import torch

from lss.train import set_seed, write_json
from .burgers import burgers
from .continual import continual
from .discovery import discover
from .figures import plot_run


def run_program(args):
    options = vars(args).copy()
    options.pop("func")
    command = options.pop("command")
    out = Path(options.pop("out"))
    out.mkdir(parents=True, exist_ok=True)
    seed = options.pop("seed")
    set_seed(seed)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        experiment = {"discover": discover, "continual": continual, "burgers": burgers}[
            command
        ]
        experiment(out, np.random.default_rng(seed), **options)
        plot_run(command, out)
        write_json(
            out / "config.json",
            dict(
                command=command,
                seed=seed,
                torch=torch.__version__,
                numpy=np.__version__,
                **options,
            ),
        )
    finally:
        torch.set_num_threads(threads)
    print(f"wrote {out / 'summary.json'}")


def add_programs(sub):
    def parser(name, help_text, **defaults):
        p = sub.add_parser(name, help=help_text)
        p.set_defaults(func=run_program)
        p.add_argument("--out", default="results/" + name)
        p.add_argument("--seed", type=int, default=42)
        for key, value in defaults.items():
            p.add_argument("--" + key, type=type(value), default=value)
        return p

    parser(
        "discover",
        "search Life-like rules for verified pattern replication",
        budget=64,
        trials=3,
    )
    p = parser(
        "continual",
        "adapt a neural surrogate on a changing rule stream",
        rounds=12,
        queries=4,
        batch=32,
        horizon=8,
    )
    p.add_argument(
        "--rules",
        type=lambda s: tuple(map(int, s.split(","))),
        default=(30, 90, 110, 30),
    )
    parser(
        "burgers",
        "benchmark learned fields against a viscous Burgers solver",
        fine=512,
        train=96,
        samples=32,
        epochs=160,
        viscosity=0.003,
        fraction=0.25,
    )
