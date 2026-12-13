from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from lss.plots import (
    image_data_uri,
    plot_atlas_comparison,
    plot_atlas_overview,
    plot_hybrid,
    plot_macro,
    plot_rule_examples,
)


def _corr(df: pd.DataFrame, x: str, y: str, method: str = "spearman") -> float:
    if x not in df.columns or y not in df.columns:
        return float("nan")
    sub = df[[x, y]].dropna()
    if len(sub) < 3:
        return float("nan")
    return float(sub.corr(method=method).iloc[0, 1])


def _table(df: pd.DataFrame, columns: list[str], n: int | None = None) -> str:
    cols = [c for c in columns if c in df.columns]
    sub = df[cols].head(n) if n else df[cols]
    return sub.to_html(index=False, classes="table", border=0, float_format=lambda v: f"{v:.4f}")


def _img(path: Path) -> str:
    return f'<img src="{image_data_uri(path)}" alt="{path.stem}"/>'


def _summary_items(df: pd.DataFrame) -> list[tuple[str, str]]:
    hcols = sorted([c for c in df.columns if c.startswith("acc_h")], key=lambda c: int(c.split("h")[1]))
    if not hcols:
        return [("rules", str(len(df)))]
    mid = "acc_h16" if "acc_h16" in df else hcols[len(hcols) // 2]
    items = [
        ("systems", f"{len(df)}"),
        ("mean accuracy at h=16", f"{df[mid].mean():.3f}" if mid in df else "n/a"),
        ("median accuracy at h=16", f"{df[mid].median():.3f}" if mid in df else "n/a"),
        ("surrogate beats persistence", f"{(df[mid] > df.get(f'persist_{mid}', df[mid])).mean():.1%}"),
        ("median step speedup vs exact", f"{df['step_speedup'].median():.2f}x" if "step_speedup" in df else "n/a"),
        ("spearman(sensitivity, accuracy)", f"{_corr(df, 'sensitivity', mid):.3f}"),
        ("spearman(ANF degree, accuracy)", f"{_corr(df, 'anf_degree', mid):.3f}"),
        ("spearman(damage saturation, accuracy)", f"{_corr(df, 'damage_saturation', mid):.3f}"),
        ("spearman(entropy, accuracy)", f"{_corr(df, 'entropy', mid):.3f}"),
    ]
    if f"ood_{mid}" in df:
        items.append(("mean OOD accuracy", f"{df[f'ood_{mid}'].mean():.3f}"))
    if "macro_mae" in df:
        items.append(("mean macro MAE", f"{df['macro_mae'].mean():.3f}"))
    return items


def _hybrid_summary(df: pd.DataFrame) -> list[tuple[str, str]]:
    hcols = sorted([c for c in df.columns if c.startswith("acc_h")], key=lambda c: int(c.split("h")[1]))
    if not hcols:
        return []
    mid = "acc_h32" if "acc_h32" in df else hcols[-1]
    sur = df[df["method"] == "surrogate"]
    exact = df[df["method"] == "exact"]
    route = df[df["method"] == "trajectory_routing"].sort_values("oracle_fraction")
    step = df[df["method"] == "step_oracle"].sort_values("oracle_fraction")
    items = []
    if len(sur):
        items.append(("surrogate-only accuracy", f"{sur[mid].iloc[0]:.3f}"))
        items.append(("surrogate-only speedup", f"{sur['speedup'].iloc[0]:.2f}x"))
    if len(route):
        best = route.iloc[len(route) // 2]
        items.append(
            (
                "routing at ~{}% exact".format(int(round(best["oracle_fraction"] * 100))),
                f"{best[mid]:.3f} accuracy, {best['speedup']:.2f}x",
            )
        )
    if len(step):
        best = step.iloc[len(step) // 2]
        items.append(
            (
                "step-oracle at ~{}% exact".format(int(round(best["oracle_fraction"] * 100))),
                f"{best[mid]:.3f} accuracy, {best['speedup']:.2f}x",
            )
        )
    if len(exact):
        items.append(("exact reference", f"{exact[mid].iloc[0]:.3f} accuracy, 1.00x"))
    return items


def build_report(
    out_dir: str | Path,
    atlas_csv: str | Path | None = None,
    atlas_per_rule_csv: str | Path | None = None,
    hybrid_csv: str | Path | None = None,
    macro_json: str | Path | None = None,
    title: str = "Predictability-Aware Surrogate Science",
) -> Path:
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    sections: list[str] = []

    atlas = None
    if atlas_csv:
        atlas = pd.read_csv(atlas_csv)
    per_rule = None
    if atlas_per_rule_csv:
        per_rule = pd.read_csv(atlas_per_rule_csv)
    hybrid = None
    if hybrid_csv:
        hybrid = pd.read_csv(hybrid_csv)
    macro = None
    if macro_json:
        macro = json.loads(Path(macro_json).read_text(encoding="utf-8"))

    if atlas is not None:
        atlas_plots = plot_atlas_overview(atlas, fig_dir)
        example_plots = plot_rule_examples(fig_dir)
        items = _summary_items(atlas)
        summary_html = "<div class='cards'>" + "".join(
            f"<div class='card'><div class='k'>{k}</div><div class='v'>{v}</div></div>" for k, v in items
        ) + "</div>"
        top_cols = [
            "rule",
            "description",
            "regime",
            "damage_saturation",
            "entropy",
            "sensitivity",
            "anf_degree",
            "acc_h16",
            "ood_acc_h16",
            "persist_acc_h16",
            "macro_mae",
            "divergence_5pct",
            "step_speedup",
        ]
        hcols = sorted([c for c in atlas.columns if c.startswith("acc_h")], key=lambda c: int(c.split("h")[1]))
        if hcols:
            top_cols = [c if c != "acc_h16" else hcols[len(hcols) // 2] for c in top_cols]
        ranked = atlas.sort_values(hcols[len(hcols) // 2], ascending=False) if hcols else atlas
        table_html = _table(ranked, top_cols)
        figs_html = "".join(f"<figure>{_img(p)}<figcaption>{p.stem.replace('_', ' ')}</figcaption></figure>" for p in atlas_plots)
        examples_html = "".join(f"<figure>{_img(p)}<figcaption>{p.stem.replace('_', ' ')}</figcaption></figure>" for p in example_plots[:4])
        comparison_html = ""
        if per_rule is not None:
            comparison_plot = plot_atlas_comparison(atlas, per_rule, fig_dir)
            hcols = sorted([c for c in atlas.columns if c.startswith("acc_h")], key=lambda c: int(c.split("h")[1]))
            hcol = "acc_h16" if "acc_h16" in atlas.columns else (hcols[len(hcols) // 2] if hcols else None)
            if hcol and "rule" in per_rule.columns and hcol in per_rule.columns:
                merged = atlas[["rule", hcol]].merge(
                    per_rule[["rule", hcol]], on="rule", suffixes=("_shared", "_dedicated")
                )
                if len(merged):
                    comparison_html = (
                        "<h3>Shared versus dedicated surrogates</h3>"
                        "<p>The shared rule-conditioned model must represent every rule with one set of weights. "
                        "The dedicated models are trained separately on the same rules. This isolates optimization "
                        "and capacity effects from the intrinsic difficulty of the dynamics. Rules that are chaotic "
                        "can still be learned exactly by a dedicated model, while a shared model may fail on rules "
                        "that are individually simple.</p>"
                        f"<div class='cards'><div class='card'><div class='k'>shared model mean accuracy, h={int(hcol.split('h')[1])}</div>"
                        f"<div class='v'>{merged[f'{hcol}_shared'].mean():.3f}</div></div>"
                        f"<div class='card'><div class='k'>dedicated model mean accuracy, h={int(hcol.split('h')[1])}</div>"
                        f"<div class='v'>{merged[f'{hcol}_dedicated'].mean():.3f}</div></div>"
                        f"<div class='card'><div class='k'>rules compared</div><div class='v'>{len(merged)}</div></div></div>"
                    )
                    if comparison_plot is not None:
                        comparison_html += f"<figure>{_img(comparison_plot)}<figcaption>General versus per-rule accuracy</figcaption></figure>"
                    comparison_html += _table(
                        merged.assign(gap=merged[f"{hcol}_dedicated"] - merged[f"{hcol}_shared"]).sort_values(
                            "gap", ascending=False
                        ),
                        ["rule", f"{hcol}_shared", f"{hcol}_dedicated", "gap"],
                    )
        sections.append(
            "<section><h2>1. Predictability atlas</h2>"
            "<p>Exact cellular automata provide the oracle. Learned local surrogates are trained on trajectories "
            "and rolled forward autonomously. Metrics separate one-step fidelity, long-horizon trajectory fidelity, "
            "macro-feature fidelity, persistence baselines, and measured cost.</p>"
            + summary_html
            + comparison_html
            + "<h3>Figures</h3><div class='grid'>"
            + figs_html
            + "</div><h3>Exact spacetime examples</h3><div class='grid'>"
            + examples_html
            + "</div><h3>Rule table (sorted by rollout accuracy)</h3>"
            + table_html
            + "</section>"
        )

    if hybrid is not None:
        hybrid_plot = plot_hybrid(hybrid, fig_dir)
        items = _hybrid_summary(hybrid)
        cards = "<div class='cards'>" + "".join(
            f"<div class='card'><div class='k'>{k}</div><div class='v'>{v}</div></div>" for k, v in items
        ) + "</div>"
        hybrid_hcols = sorted(
            [c for c in hybrid.columns if c.startswith("acc_h")], key=lambda c: int(c.split("h")[1])
        )
        accuracy_col = "acc_h32" if "acc_h32" in hybrid.columns else (hybrid_hcols[-1] if hybrid_hcols else None)
        cols = [
            "method",
            "oracle_fraction",
            "oracle_calls",
            "cost_seconds",
            "speedup",
            accuracy_col,
            "macro_mae",
            "divergence_5pct",
        ]
        cols = [c for c in cols if c and c in hybrid.columns]
        sections.append(
            "<section><h2>2. Adaptive fidelity</h2>"
            "<p>Trajectory routing sends the most uncertain trajectories to the exact oracle and uses the surrogate "
            "elsewhere. The step-oracle policy requests exact single-step updates on the cells with the largest "
            "ensemble disagreement. Both are compared against exact-only and surrogate-only execution. "
            "Speedup is measured against the exact implementation on this machine; on tiny cellular automata the "
            "exact update is so cheap that a neural surrogate can be slower. The useful signal here is accuracy per "
            "oracle call, not raw wall-clock acceleration.</p>"
            + cards
            + f"<figure>{_img(hybrid_plot)}<figcaption>Accuracy versus oracle budget and estimated cost</figcaption></figure>"
            + _table(hybrid.sort_values(["method", "oracle_fraction"]), cols)
            + "</section>"
        )

    if macro is not None:
        macro_plots = plot_macro(macro, fig_dir)
        rows = []
        for method in ["gru", "persistence", "linear"]:
            if method in macro:
                row = {"method": method, **macro[method]}
                rows.append(row)
        macro_df = pd.DataFrame(rows)
        cols = ["method", "macro_mae", "macro_final_mae"] + [c for c in macro_df.columns if c.startswith("macro_density") or c.startswith("macro_entropy")]
        figs = "".join(f"<figure>{_img(p)}<figcaption>{p.stem.replace('_', ' ')}</figcaption></figure>" for p in macro_plots)
        sections.append(
            "<section><h2>3. Learned effective dynamics</h2>"
            "<p>A GRU predicts future macro features (density, block entropy, spatial correlation, activity) from a "
            "short observed window. This tests whether coarse behaviour remains predictable when exact cell-level "
            "trajectories do not.</p>"
            + _table(macro_df, cols)
            + "<div class='grid'>"
            + figs
            + "</div></section>"
        )

    limitations = (
        "<section><h2>4. Interpretation and limitations</h2>"
        "<ul>"
        "<li>An exact automaton is the reference for the implemented rule. A surrogate can be wrong even when it is confident.</li>"
        "<li>Regime labels are heuristic summaries of damage spreading, entropy, and periodicity; they are not asserted Wolfram classes.</li>"
        "<li>Finite grids and periodic boundaries change observed behaviour. Avoid power-of-two widths for ECA 90, where cancellation can collapse the state.</li>"
        "<li>Step-oracle corrections apply the exact rule to the surrogate's current state. They reduce local error but do not recover the true trajectory after drift.</li>"
        "<li>Cost estimates are hardware- and implementation-dependent. They are useful for relative comparisons within this run.</li>"
        "<li>One-step accuracy is not the objective. Long-horizon and macro fidelity are the relevant measures.</li>"
        "</ul></section>"
    )
    sections.append(limitations)

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{title}</title>
<style>
:root {{ --ink:#1c2430; --muted:#5b6777; --line:#d9dee5; --bg:#f7f9fb; --card:#ffffff; --accent:#2a6f97; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }}
header {{ background:linear-gradient(135deg,#12263a,#2a6f97); color:white; padding:42px 8vw 34px; }}
header h1 {{ margin:0 0 8px; font-size:30px; letter-spacing:-0.02em; }}
header p {{ margin:0; max-width:900px; color:#d8e6ef; }}
main {{ max-width:1180px; margin:0 auto; padding:28px 22px 60px; }}
section {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:24px; margin:20px 0; box-shadow:0 2px 10px rgba(20,35,50,.04); }}
h2 {{ margin-top:0; font-size:21px; }}
h3 {{ margin:26px 0 10px; font-size:16px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:10px; margin:16px 0; }}
.card {{ background:#f3f7fa; border:1px solid #e0e8ee; border-radius:10px; padding:12px; }}
.card .k {{ color:var(--muted); font-size:12px; }}
.card .v {{ font-size:18px; font-weight:650; margin-top:3px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:16px; align-items:start; }}
figure {{ margin:0; background:#fff; border:1px solid var(--line); border-radius:10px; padding:8px; }}
figure img {{ width:100%; height:auto; display:block; border-radius:6px; }}
figcaption {{ color:var(--muted); font-size:12px; padding:6px 2px 0; }}
.table {{ border-collapse:collapse; width:100%; font-size:12px; display:block; overflow-x:auto; white-space:nowrap; }}
.table th {{ position:sticky; top:0; background:#eef3f7; text-align:left; }}
.table th,.table td {{ border-bottom:1px solid var(--line); padding:5px 7px; }}
ul {{ margin:8px 0 0 18px; padding:0; }}
li {{ margin:5px 0; }}
code {{ background:#eef3f7; padding:1px 5px; border-radius:4px; }}
footer {{ color:var(--muted); text-align:center; font-size:12px; padding:20px; }}
</style></head>
<body>
<header><h1>{title}</h1>
<p>Exact simulators as oracles, learned dynamic surrogates as fast proposals, and a predictability-aware decision layer that decides when exact computation is worth buying. This report is generated from the run artifacts in this directory.</p></header>
<main>
{''.join(sections)}
</main>
<footer>Learned Scientific Simulators - generated report</footer>
</body></html>"""
    out_path = out_dir / "report.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path
