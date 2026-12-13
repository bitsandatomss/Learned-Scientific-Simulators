# Agent instructions

## Repository
Learned Scientific Simulators: predictability-aware surrogate science with exact cellular automata and learned surrogates.

## Key commands (run from repo root)
- Lint/type-ish check: `python -m ruff check lss tests`
- Tests: `python -m pytest -q`
- Quick end-to-end demo: `python -m lss demo --quick --out results/demo_quick`
- Full demo (CUDA recommended, several minutes): `python -m lss demo --out results/demo`
- Shared atlas (example): `python -m lss atlas --system eca --rules all --mode general --train-n 20 --val-n 8 --test-n 10 --steps 40 --size 63 --ood-size 127 --epochs 60 --batches 20 --rollout-k 6 --hidden 64 --depth 3 --horizons 1,2,4,8,16,32,40 --out results/atlas_full --device auto`
- Per-rule atlas: `python -m lss atlas --system eca --mode per-rule --rules 30,54,90,110,184 --train-n 20 --val-n 8 --test-n 10 --steps 40 --size 63 --ood-size 127 --epochs 30 --batches 12 --horizons 1,2,4,8,16,32,40 --out results/atlas_per_rule --device auto`
- Adaptive fidelity: `python -m lss hybrid --system life --rule "B3/S23" --checkpoint results/life_ensemble/ensemble --out results/life_hybrid --horizon 24 --samples 24 --size 24 --device auto`
- Macro dynamics: `python -m lss macro --rule 30 --out results/macro_rule30 --steps 64 --window 8 --horizon 24 --epochs 100 --device auto`
- Report: `python -m lss report --out results/report --atlas results/atlas_full/atlas.csv --atlas-per-rule results/atlas_per_rule/atlas_per_rule.csv --hybrid results/life_hybrid/fidelity.csv --macro results/macro_rule30/macro_results.json`

## Conventions
- Flat `lss/` package; entry point `python -m lss`.
- Avoid code comments unless needed; docstrings are fine.
- Do not commit model checkpoints or large result artifacts (`results/**/*.pt`, `results/**/models/` are ignored).
- Canonical results are in `results/demo/`; reproducibility sweep is in `results/reproducibility/`.
- Report files are large HTML with embedded PNGs; do not diff them by hand.

## Important findings to preserve
- Surrogate speedup on tiny CAs is <1x because exact steps are cheap; the methodological result is accuracy per oracle budget, not wall-clock acceleration.
- One-step accuracy is not rollout usefulness (rule 86: ~0.995 one-step, ~0.619 at h=16 in one run).
- Dedicated per-rule models can learn rules the shared conditional model misses; shared training is run-to-run variable (mean per-rule std across two seeds ~0.059 at h=16).
- Route uncertainty, not just error: Life trajectory routing improves accuracy monotonically with oracle budget; step-oracle local correction improves macro MAE but not already-diverged trajectories.