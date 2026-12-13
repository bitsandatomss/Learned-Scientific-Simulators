"""Rebuild the experiment figures from saved measurements."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure


def plot_run(command, out):
    fig = Figure(figsize=(10, 4.5), layout="constrained")
    if command == "discover":
        frame = pd.read_csv(out / "search.csv")
        hits = frame[frame.verified]
        if len(hits):
            row = hits.iloc[0]
            with np.load(out / f"rule_{row.rule_id}.npz") as data:
                history = data["states"]
            axes = fig.subplots(1, 4)
            for ax, t in zip(axes, [0, 6, 12, 36]):
                ax.imshow(
                    history[t, 29:50, 29:50],
                    cmap="Blues",
                    vmin=0,
                    vmax=1,
                    interpolation="nearest",
                )
                ax.set_title(f"Step {t}")
                ax.set_axis_off()
            fig.suptitle(f"{row.rule}   /   Exact replication check, center crop")
        else:
            ax = fig.subplots()
            for name, g in frame.groupby("method"):
                ax.plot(g.groupby("query").two.mean().expanding().max(), label=name)
            ax.set(
                xlabel="Queries",
                ylabel="Best mean step-12 overlap",
                title="No verified replicators",
            )
            ax.legend()
    elif command == "continual":
        frame = pd.read_csv(out / "stream.csv")
        ax = fig.subplots()
        for name, g in frame.groupby("method"):
            ax.plot(np.arange(len(g)), g.final, label=name.capitalize(), lw=2)
        for phase, group in frame.groupby("phase"):
            start = group.index.min() // 3
            ax.axvline(start, color="#8797ab", ls=":", lw=1)
            ax.text(start + 0.25, 1.04, f"Rule {group.rule.iloc[0]}", fontsize=9)
        ax.set(
            xlabel="Stream round",
            ylabel="Final-frame cell accuracy",
            ylim=(0, 1.12),
            title="Forecasts scored before online updates",
        )
        ax.legend(loc="lower left", ncol=3)
    else:
        for ax, split in zip(fig.subplots(1, 2), ["iid", "lower_viscosity"]):
            with np.load(out / f"{split}.npz") as data:
                for key, style in [
                    ("reference", "-"),
                    ("coarse", ":"),
                    ("learned", "--"),
                ]:
                    ax.plot(
                        (np.arange(64) + 0.5) / 64,
                        data[key][0, -1],
                        style,
                        label=key.capitalize(),
                        lw=2,
                    )
            ax.set(
                xlabel="Position",
                ylabel="Velocity",
                title=split.replace("_", " ").capitalize(),
            )
            ax.legend()
        fig.suptitle("Burgers velocity at t = 0.2   /   First held-out field")
    fig.savefig(out / "experiment.png", dpi=150)
