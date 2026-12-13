# Three experiments beyond the atlas

Run from the repository root. Each command writes its own configuration, summary and figure. Use a new output directory for each run. The commands use a single Torch CPU thread. Default seed is 42.

## Results from the first default runs

Random search found B36/S238 at query 34 of the third trial. Guided search found no passing rules. The extended check pads the seed further and tests for eight copies at step 84, a milestone excluded from acquisition. The candidate passed, but its complete history matched B36/S23. Each successful rule incurs another 168 exact steps for this comparison, recorded in its extended JSON file. There is no evidence of a new replication mechanism or a search advantage here.

In the rule stream, mean eight-step cell accuracy on rule 90 was about 51% frozen and 92% for either adaptive method. On rule 110 it was 50% frozen, 89% random and 88% uncertainty-guided. Both adaptive models returned to about 50% on re-entry to rule 30 and recovered to 100% by phase end. The random baseline is competitive.

| Burgers method | Training viscosity RMSE | Lower viscosity RMSE | Training viscosity test batch seconds |
|---|---:|---:|---:|
| Persistence | 0.12816 | 0.14891 | — |
| Coarse solver | 0.01663 | 0.02555 | 0.015 |
| Neural | 0.00978 | 0.03365 | 0.033 |
| Hybrid, 8 of 32 refined | 0.00730 | 0.02223 | 0.427 |
| Fine reference | 0 by definition | 0 by definition | 1.133 |

Generation plus fitting cost 35.7 seconds. Based on one timing sample, the neural method would need roughly 33 equivalent batches to recover setup cost against the fine reference. The hybrid would need 51. The coarse solver was faster than either. The doubled-grid discrepancy was 0.00127 at training viscosity and 0.00249 at reduced viscosity. These are observations from one model seed, not performance guarantees.

## Searching for replication

```powershell
python -m lss discover --budget 64 --trials 3 --out results/discover
```

The starting pattern is the known [HighLife replicator](https://mail.conwaylife.com/wiki/HighLife). The search asks which rules support the same two-stage behavior. It varies the ten birth and survival bits for counts 4 through 8, keeping the lower counts at Life values. This yields 1,024 distinct rules. The search sees only the ten input bits and the outcomes it purchases.

Each trial shuffles the rule family. Both methods see the same first eight rules. Uniform sampling continues down the shuffled list. The guided method fits a kernel ridge surrogate with exponential Hamming-distance kernel and chooses the remaining candidate with highest predicted score plus 0.25 times posterior standard deviation. Scores weight whole-board Dice overlap at steps 12 and 36 by 0.7 and 0.3. Every query costs 36 exact steps. Equal query budgets do not imply equal wall times.

A verified board must exactly equal two translated copies at step 12 and four at step 36. The diagonal offsets are ±2 and then ±2, ±6. No extra live cells are allowed. Padding exceeds the 36-step causal radius. A moving pattern, stationary oscillator or board full of debris cannot pass by matching a small crop. The test establishes these finite milestones only. It does not show autonomous construction, indefinite reproduction, heredity or evolution.

Inspect `search.csv` for the query sequence, overlap, pass flag and hash of every frame together. Different rules can give the same history. Each successful rule gets a compressed trajectory archive. Export replay is counted separately. Check the trial distribution before claiming a search advantage.

## Learning through rule changes

```powershell
python -m lss continual --rules 30,90,110,30 --rounds 12 --queries 4 --batch 32 --horizon 8
```

A three-cell neural patch model learns from one batch of exact one-step transitions for the first rule. Three copies then see the same stream of independent 63-cell initial states. Only the data generator receives the current rule. Each round forecasts all eight steps before any updates. The frozen copy receives no labels. Random and uncertainty-based selection each buy four whole-board one-step labels. The latter ranks by mean Bernoulli variance. Each adaptive copy takes ten Adam updates on its own observations. Optimizer state persists across rule changes.

The evaluator generates full reference rollouts separately. These labels never enter the optimizer. `stream.csv` includes queried indices, one-step accuracy, final cell accuracy and fraction of exact final boards. Compare entry and exit accuracy within phases, especially when the original rule returns. A return to low accuracy reveals forgetting. An uncertain model can adapt poorly if it becomes confidently wrong. This is a recurring stream of tasks with new initial states each round, not one uninterrupted trajectory. Final weights are saved under `models/`.

## Viscous Burgers equation

```powershell
python -m lss burgers --fine 512 --train 96 --samples 32 --epochs 160 --fraction 0.25
```

The physical model follows ∂u/∂t + ∂(u²/2)/∂x = ν ∂²u/∂x² on a periodic unit interval. This is a local numerical experiment inspired by the field forecasting problems in [PDEBench](https://arxiv.org/abs/2210.07182). It uses its own generated data and protocol.

The finite-volume reference uses a Rusanov convective flux, centered diffusion and explicit Euler steps. Each step is limited by both advective and diffusive rates. Three random Fourier harmonics are integrated over each cell. Coefficients have unit L1 norm so initial speeds are bounded by one. The fine and coarse grids represent the same initial field. The reference is numerical. Compare its restricted fields with a doubled grid on the first four test cases using `grid_rmse`.

A dilated circular CNN maps 64 cell averages directly to four fields at times 0.05, 0.10, 0.15 and 0.20. Removing the spatial mean of each predicted increment preserves mean velocity to floating-point precision. The network is trained at ν = 0.003 by default. At test time the lower-viscosity split uses ν/4 without retraining. The coarse integrator receives the actual viscosity. The network does not.

The hybrid buys fine solves for the largest disagreements between neural and coarse forecasts. It assumes the original fine initial state remains available. The full reference is computed separately for scoring. Compare RMSE across all times and cells, worst trajectory RMSE, mass drift and measured batch times in `comparison.csv`. The break-even estimate divides generation and fit seconds by per-batch savings where positive. It assumes repeated workloads, steady timing and acceptable error. Single measurements are sensitive to load. They exclude file I/O and additional verification. Raising `--fine` to 1024 or 2048 increases the explicit diffusion cost considerably.

Each split archive contains fields, coefficients, routing mask and disagreement. A budget-matched random replacement would leave expected mean squared error equal to the learned MSE times the unrouted fraction. Compare squared RMSE with that value.
