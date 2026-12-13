# Learned Scientific Simulators

A compact, reproducible laboratory for predictability-aware surrogate science.

The central question is not "can a neural network imitate a simulator?" but:

> When is a learned surrogate trustworthy enough to replace exact computation, and when should we pay for the oracle?

This repository pairs exact cellular automata with learned local surrogates, measures where those surrogates fail, and tests adaptive-fidelity policies that route uncertain cases to an exact solver. It is deliberately small enough to inspect end to end, but broad enough to expose the scientific issues: rollout error amplification, shared versus dedicated models, out-of-distribution generalization, uncertainty-based routing, and macro-scale predictability.

## Why cellular automata?

Cellular automata are unusually good test instruments for learned dynamics:

- The exact update rule is known and deterministic.
- Trajectories are cheap to generate and easy to visualize.
- The rule family spans fixed, periodic, chaotic, and complex behavior.
- Long-horizon rollout exposes error amplification that one-step metrics hide.
- Exact ground truth is always available, so every claim can be checked.

Elementary cellular automata (ECA) have 256 rules and a known local truth table. Life-like `B/S` rules add a second spatial dimension and rich glider/structure dynamics. They are not substitutes for PDEs, but they isolate the same core difficulty: a local learned operator must remain stable under its own predictions.

## What is implemented

| Area | Implementation |
|---|---|
| Exact oracles | ECA rules 0-255, Life-like `B/S` automata, circular boundaries, batched trajectories |
| Rule analysis | lookup entropy, sensitivity, ANF degree/terms, Langton lambda |
| Dynamics analysis | damage spreading, divergence horizon, period detection, block entropy, correlations, domain walls, 2D components |
| Surrogates | circular-padded residual CNN, patch MLP, rule-conditioned embeddings, persistence baseline |
| Training | rollout loss, validation horizons, checkpointing, seeded ensembles |
| Predictability atlas | shared rule-conditioned model over rule families, dedicated per-rule models, OOD grid/density tests |
| Adaptive fidelity | ensemble disagreement, trajectory routing, step-oracle correction, cost/accuracy Pareto |
| Macro dynamics | GRU over density, entropy, correlation, activity, and component features |
| Reporting | static HTML report with embedded figures, tables, and run artifacts |
| Reliability audit | Calibrated selective prediction, matched random routing, shift tests, online local rule identification |
| Rule discovery | Surrogate-guided search for HighLife replication, exact two-stage checks, history deduplication |
| Continual learning | Neural online adaptation, recurring rules, random and uncertainty queries, frozen control |
| Physics | Viscous Burgers solver, conservative field prediction, selective fine-grid solves and refinement checks |
| CLI | `atlas`, `train`, `hybrid`, `audit`, `macro`, `report`, `demo`, `discover`, `continual`, `burgers` |

The package is flat at the repository root, so `python -m lss ...` works without installation. `pip install -e .` is supported.

## Discovery, online adaptation and physics

See the [experiment guide](EXPERIMENTS.md) for methodology, constraints and outputs. These experiments generate their own data.

```powershell
python -m lss discover
python -m lss continual
python -m lss burgers
```

## How many exact evaluations buy reliable predictions?

Run the [reliability audit](AUDIT.md) on a saved ensemble. It picks a policy using independent calibration data, executes that policy on fresh boards, and checks every result against the simulator. The comparison includes an online learner that sees only the board updates it requests.

```powershell
python -m lss demo --quick --out results/demo_quick
python -m lss audit --checkpoint results/demo_quick/fidelity/models --out results/audit
```

Open `results/audit/frontier.png` for the budget curves and `comparison.csv` for measured times and failure rates. A weak ensemble can trigger full fallback. To study collective behavior separately, rerun with `--target density --tolerance 0.05 --out results/audit_density`.

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
python -m lss demo --quick --out results/demo_quick
```

The quick demo writes `results/demo_quick/report.html`. The full demo is:

```powershell
python -m lss demo --out results/demo
```

It trains a shared atlas over all 256 ECA rules, dedicated models on selected hard rules, a Life-like ensemble, an adaptive-fidelity study, and a macro-dynamics model. A CUDA GPU is strongly recommended.

## Commands

Shared atlas over all ECA rules:

```powershell
python -m lss atlas --system eca --rules all --mode general `
  --train-n 20 --val-n 8 --test-n 10 --steps 40 --size 63 --ood-size 127 `
  --epochs 60 --batches 20 --rollout-k 6 --hidden 64 --depth 3 `
  --horizons 1,2,4,8,16,32,40 --out results/atlas_full --device auto
```

Dedicated models for selected rules:

```powershell
python -m lss atlas --system eca --mode per-rule --rules 30,54,86,90,105,110,184,250 `
  --train-n 20 --val-n 8 --test-n 10 --steps 40 --size 63 --ood-size 127 `
  --epochs 30 --batches 12 --horizons 1,2,4,8,16,32,40 `
  --out results/atlas_per_rule --device auto
```

Train one model or an ensemble:

```powershell
python -m lss train --system eca --rule 30 --out results/rule30 `
  --train-n 48 --val-n 12 --test-n 16 --steps 40 --epochs 40 --device auto

python -m lss train --system life --rule "B3/S23" --out results/life_ensemble `
  --train-n 24 --val-n 8 --test-n 8 --steps 32 --size 24 `
  --epochs 12 --ensemble 3 --hidden 48 --depth 2 --device auto
```

Adaptive fidelity:

```powershell
python -m lss hybrid --system life --rule "B3/S23" `
  --checkpoint results/life_ensemble/ensemble `
  --out results/life_hybrid --horizon 24 --samples 24 --size 24 `
  --fractions 0.0,0.05,0.1,0.2,0.35,0.5,0.75,1.0 --device auto
```

Macro dynamics:

```powershell
python -m lss macro --rule 30 --out results/macro_rule30 `
  --steps 64 --window 8 --horizon 24 --epochs 100 --device auto
```

Build a report from artifacts:

```powershell
python -m lss report --out results/report `
  --atlas results/atlas_full/atlas.csv `
  --atlas-per-rule results/atlas_per_rule/atlas_per_rule.csv `
  --hybrid results/life_hybrid/fidelity.csv `
  --macro results/macro_rule30/macro_results.json `
  --title "Learned Scientific Simulators"
```

## Results from the included runs

These are measurements from this repository, not literature claims. Unless noted, the canonical numbers come from the full end-to-end run:

```powershell
python -m lss demo --out results/demo
```

Canonical artifacts:

- `results/demo/report.html`
- `results/demo/atlas/atlas.csv`
- `results/demo/atlas_per_rule/atlas_per_rule.csv`
- `results/demo/fidelity/fidelity.csv`
- `results/demo/macro/macro_results.json`

The smaller command examples above are for iteration and may use different horizons or sample counts.

### 1. Shared atlas: predictability is not just chaos

The shared rule-conditioned CNN was trained on all 256 ECA rules with width 63, 40 rollout steps, and out-of-distribution evaluation on width 127 and wider density ranges.

| Metric | Value |
|---|---:|
| Mean cell accuracy at horizon 16 | 0.876 |
| Median cell accuracy at horizon 16 | 0.935 |
| Surrogate beats persistence at horizon 16 | 94.5% of rules |
| Mean OOD accuracy at horizon 16 | 0.878 |
| Mean macro-feature MAE | 0.074 |
| Spearman(sensitivity, accuracy) | -0.398 |
| Spearman(damage saturation, accuracy) | -0.192 |
| Spearman(entropy, accuracy) | 0.019 |
| Spearman(ANF degree, accuracy) | -0.029 |

Chaos is correlated with failure, but it does not determine failure. The shared model learns some chaotic rules exactly while failing on rules that are individually simpler:

| Rule | One-step accuracy | Accuracy at h=16 | Interpretation |
|---|---:|---:|---|
| 30 (chaotic) | 1.000 | 1.000 | Exactly identified in this run |
| 45 (chaotic) | 1.000 | 1.000 | Exactly identified |
| 54 (complex) | 0.876 | 0.613 | One-step accuracy overstates rollout usefulness |
| 86 (chaotic) | 0.995 | 0.619 | Near-perfect local prediction, failing rollout |
| 90 (nested) | 0.841 | 0.486 | Linear rule that the shared model does not isolate |
| 110 (complex) | 1.000 | 1.000 | Exactly identified in this run |
| 184 (traffic) | 0.871 | 0.525 | Simple local rule, imperfect shared representation |

The key lesson is that one-step accuracy is a poor proxy for rollout usefulness. Rule 86 is almost perfect locally but drops to 0.619 at horizon 16. Rule 90 drops from 0.841 to 0.486. The shared model is not merely suffering from chaos; it is failing to isolate and represent individual rules.

Run-to-run variability matters. In an earlier full run with a different random initialization, rule 30 failed in the shared model (0.827 one-step, 0.498 at horizon 16) while rules 54 and 110 were exact. The qualitative conclusion is stable: shared conditional training is uneven across rules and runs. Individual rule rankings should not be overinterpreted from a single seed.

### 2. Dedicated models can recover rules the shared model misses

Five rules were trained independently with the same data budget: 30, 54, 90, 110, and 184.

| Model | Mean accuracy at h=16 |
|---|---:|
| One shared conditional model | 0.725 |
| Five dedicated models | 1.000 |

Every dedicated model reached perfect accuracy through 40 steps and perfect OOD accuracy on width 127. This includes rules 54, 90, and 184, which the shared model failed to roll out.

This is an optimization and capacity result, not evidence that chaos is easy. A single shared model must amortize one set of weights across 256 incompatible local rules. A dedicated model can specialize. The tradeoff is severe: the shared model is one model for the entire family, while dedicated models require training and storage per rule.

### 3. Adaptive fidelity on Game of Life

A three-member Life-like `B3/S23` ensemble was trained on 24x24 grids. The surrogate is imperfect, which makes it a useful test of routing. The horizon is 32 steps.

| Policy | Exact oracle fraction | Accuracy at h=32 | Macro MAE |
|---|---:|---:|---:|
| Surrogate only | 0.000 | 0.888 | 0.133 |
| Trajectory routing | 0.042 | 0.893 | 0.126 |
| Trajectory routing | 0.083 | 0.897 | 0.118 |
| Trajectory routing | 0.208 | 0.913 | 0.096 |
| Trajectory routing | 0.333 | 0.935 | 0.074 |
| Trajectory routing | 0.500 | 0.960 | 0.049 |
| Trajectory routing | 0.750 | 0.973 | 0.032 |
| Exact only | 1.000 | 1.000 | 0.000 |

Routing is monotonic: spending more oracle budget buys accuracy and macro fidelity. The risk score is ensemble disagreement over short probe rollouts, so it is available before the exact trajectory is computed.

The step-oracle policy behaves differently. It sends the most uncertain individual cells to the exact rule at each step, applied to the surrogate's current state. At 10-75% of the step budget, cell accuracy stays around 0.880 while macro MAE improves from 0.133 to about 0.026. Local corrections reduce feature drift but do not recover a trajectory that has already diverged. This is an important distinction between correcting cells and correcting trajectories.

The measured wall-clock speedups are below 1x because an exact 32-step, 24x24 Life run costs about 0.020 seconds on this machine while the neural ensemble costs about 0.264 seconds. Cellular automata are simply too cheap for a CNN to beat. The methodological result is the accuracy/oracle-budget Pareto, not raw acceleration. The same routing logic is aimed at simulators where one exact step is expensive.

### 4. Macro dynamics can be easier than micro dynamics

A GRU was trained on rule 30 macro features with an 8-step history and a 24-step forecast horizon.

| Method | Macro MAE | Final-step macro MAE | Density MAE |
|---|---:|---:|---:|
| GRU | 0.063 | 0.069 | 0.051 |
| Persistence | 0.083 | 0.090 | 0.072 |
| Linear extrapolation | 0.855 | 1.600 | 1.138 |

Density, block entropy, and activity remain predictable at the macro level even when exact cell-level rule 30 trajectories are not. This is the practical case for coarse-grained surrogates: they answer different questions.

## Reproducibility across runs

Training is stochastic, and shared conditional models are uneven across rules. Running the full 256-rule atlas twice with different seeds gives:

| Statistic | Value |
|---|---:|
| Mean per-rule accuracy at h=16, seed 7 | 0.864 |
| Mean per-rule accuracy at h=16, seed 0 | 0.887 |
| Mean per-rule std across the two seeds | 0.059 |
| Maximum per-rule absolute difference | 0.508 (rule 195) |
| Rules whose accuracy changes by more than 0.2 | 29 of 256 |
| Rules exact under both seeds | 54 |
| Rules failing under both seeds (<0.5) | 1 |

The sign of the gap is not consistent: some rules improve with the new seed and others decline. This is the strongest argument against interpreting any single seed?s per-rule ranking as a scientific fact. `results/reproducibility/atlas_seed_compare.csv` contains the per-rule comparison, and `results/reproducibility/seed_compare.png` visualizes it.

## Interpretation

1. **Predictability is a property of the model-rule-data triple, not of the rule alone.** A dedicated surrogate learns chaotic rule 30 exactly. In the demo run the shared model also learns it exactly, but the shared model fails on rules 54, 90, and 184 while dedicated models do not. In an earlier run rule 30 failed in the shared model. Chaos matters, but optimization, initialization, and representation matter too.

2. **One-step error is not the objective.** Small local errors can be amplified by the dynamics. Evaluate autonomous rollouts at the horizons you actually care about.

3. **Shared conditional models are not free.** Amortizing across a rule family saves parameters and training runs but introduces interference. Dedicated models are a strong baseline that should be reported.

4. **Uncertainty-based routing is useful when the risk signal is informative.** Life routing produced a clean accuracy/oracle-budget curve. The next step is calibration, not just ranking.

5. **Step-level correction is not trajectory-level repair.** Exact updates on an already-wrong state improve local statistics but cannot restore the lost trajectory.

6. **Macro fidelity can survive micro failure.** Coarse features are a legitimate target when the scientific question is coarse.

## Limitations

- Regime labels are heuristic summaries of damage spreading, entropy, and periodicity. They are not asserted Wolfram classes.
- Finite grids and periodic boundaries change observed behavior. ECA rule 90 on power-of-two widths can collapse through cancellation; the experiments use odd widths.
- OOD tests vary grid size and density, not the rule family or boundary conditions.
- The shared atlas is trained under a fixed compute budget. A larger model or longer training could change which rules succeed.
- Dedicated models are compared on only five rules in the demo, and eight in the larger per-rule artifact. The full per-rule sweep is expensive.
- Shared-model results vary across random initializations. Treat single-seed rule rankings as illustrative.
- Ensemble variance is a useful but uncalibrated risk score. It can be confidently wrong.
- Cost measurements are hardware- and implementation-dependent. They are internally comparable, not universal.
- The Life-like study uses one rule (`B3/S23`) and small grids. It is a policy demonstration, not a benchmark.

## Repository layout

```text
lss/
  ca/                 exact ECA and Life-like automata
  models/             CNN, MLP, ensemble, persistence baselines
  experiments/        atlas and adaptive-fidelity experiments
  observables.py      entropy, damage, periodicity, macro features
  data.py             trajectory banks and window sampling
  train.py            rollout training and checkpointing
  evaluate.py         rollout metrics and cost benchmarks
  hybrid.py           routing and step-oracle policies
  macro.py            macro-feature GRU
  plots.py            figures
  report.py           self-contained HTML report
  demo.py             end-to-end pipeline
  cli.py              command-line interface
tests/                CA, observables, models, experiments
results/              run artifacts (large model files are ignored)
```

## Testing

```powershell
pytest
```

The suite covers ECA rule 90 as neighbor XOR, rule 30 truth tables, Life blinker periodicity, glider translation, entropy bounds, 1D/2D macro shapes, CNN shapes, rule conditioning, checkpoint round-trips, tiny training, hybrid routing, tiny atlas generation, and tiny macro training.

## Research grounding

- W. Gilpin, "Model scale versus domain knowledge in statistical forecasting of chaotic systems," arXiv:2303.08011.
- J. Disselhoff and M. Wand, "Probing the Inductive Bias of Neural Networks through Learning Random Cellular Automata," ICML 2026.
- X. Wang et al., "Learning missing physics from legacy simulators with alternating neural integrators," Nature Communications, 2026, DOI: 10.1038/s41467-026-74002-2.
- N. Kovachki et al., "Neural Operator: Learning Maps Between Function Spaces With Applications to PDEs," JMLR 24(89), 2023.

## Next steps

- Calibrate the risk score and compare ensemble variance with conformal or Bayesian alternatives.
- Train a shared model and dedicated models on the same full rule set to separate interference from optimization.
- Scale to larger Life-like grids and multi-rule Life families.
- Add PDE or fluid simulators where exact steps are expensive enough for surrogate acceleration to matter.
- Replace the direct local CNN with neural operators or latent dynamics for smoother physical fields.
- Study active data collection: use the atlas to decide which rules or regions deserve more simulation.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
