# When should a surrogate defer?

A trajectory fails if **any** future frame through the chosen horizon exceeds the tolerance. The cell loss is the fraction of mismatched sites. The density loss is the absolute difference between live fractions. Two boards can have identical density and disagree everywhere. Choose the endpoint before calibration.

## Reproduce the Life experiment

Use a trusted dedicated ensemble directory produced by `train --ensemble 3` or the demo. The system and rule come from the checkpoint. The example uses the full demo ensemble. New training runs can produce different weights, particularly because the seed now covers weight initialization.

```powershell
python -m lss audit --checkpoint results/demo/fidelity/models --seed 73 --out results/audit_confirm
```

The defaults use 24 × 24 boards, 16 steps, cell tolerance 0.20, maximum conditional failure probability 0.10 and confidence 0.95. These are experiment settings. Choose stricter tolerances when exact structures matter. Set tolerance to zero for exact agreement on the chosen endpoint.

## Life results from the saved demo checkpoint

The exploratory run at seed 42 tested disagreement and live fraction as risk scores. Neither produced an eligible threshold. Dense starts appeared easier, so the revised family includes empty fraction too. Seed 73 used fresh pilot, calibration and evaluation boards with the same frozen ensemble (SHA-256 `98bd7971dfe819a869bb359660169ee0863a1f8a74f9dc7cdbd9553bbb5f7be7`).

The selected rule accepted boards with at least 63.47% live cells (rounded). On calibration it accepted 122 of 512 with zero failures and a simultaneous upper limit of 5.06% (rounded up). The limit applies to new independent draws from the calibration distribution only.

| Test population | Raw failures | Accepted by policy | Policy failures | Expected random failures at same budget | Online learner queries |
|---|---:|---:|---:|---:|---:|
| In distribution | 160/256 | 55 | 0 | 34.375 | 2 |
| Dense starts | 0/256 | 256 | 0 | 0 | 6 |
| Double width | 157/256 | 64 | 0 | 39.25 | 1 |

The policy still made cell errors. Its mean worst-frame mismatch over all in-distribution boards was 1.48%. It spent 3,216 exact board steps against 4,096 for full simulation. Adding 8,192 calibration steps puts this small experiment well above the exact budget. Policy execution took 4.92 s versus 0.17 s for batched exact simulation in this run. The online learner reproduced every frame across the three splits. These observations cover one checkpoint and one evaluation seed after revision.

## Protocol

1. Freeze the trained model. Draw an independent pilot of 128 boards. Each board has its own live probability drawn uniformly from 0.25 to 0.75. Draw cells independently conditional on that probability.
2. Form candidate acceptance thresholds at pilot deciles 1 through 9 for ensemble disagreement, live fraction and empty fraction. Include unconditional acceptance. The disagreement score combines spatial variance and density spread over soft rollouts, including the shared initial frame. The actual forecast feeds back hard decisions.
3. Draw 512 fresh boards and obtain exact trajectories. For each fixed candidate with n accepted boards and k failures, compute a one-sided exact binomial upper bound using tail probability delta divided by the number of candidates. For k below n the bound is the corresponding upper quantile of Beta(k+1, n-k). Use one for empty or all-failed selections.
4. Select the eligible candidate accepting the most calibration boards, breaking ties by the smaller bound. An empty eligible set sends everything to exact execution. Its conditional surrogate risk is undefined.
5. Freeze that choice. Run it on three independent sets of 256 boards each. The first repeats the calibration distribution, the second uses live probabilities from 0.80 to 0.95, and the third doubles each spatial dimension. Compute the exact reference separately after decisions. The audit stops if changing batch composition changes an accepted hard trajectory.

Conditional on the pilot, each fixed candidate has binomial failures given its accepted count under independent, identically distributed boards and a fixed per-board predictor. A union bound covers all candidates, including the selected one, with probability at least 1 − delta over calibration. This concerns population failure probability **among accepted trajectories**. A finite test set can exceed the limit. The claim excludes shifted inputs, correlated samples, changed weights and repeated tuning on calibration or test outcomes. Use fresh draws after revising a policy. Separate runs have separate confidence statements.

The design draws on [selective classification](https://arxiv.org/abs/1705.08500), [Learn then Test](https://arxiv.org/abs/2110.01052) and [uncertainty under dataset shift](https://arxiv.org/abs/1906.02530). The candidate family and CA endpoints are specific to this experiment.

## Read the evidence

- **comparison.csv** reports whole-population failure, mean worst-frame loss, oracle steps and single-run elapsed seconds. The policy also reports conditional risk on accepted boards. Random routing has an analytic expectation. Replacing k of N uniformly sampled trajectories by exact answers leaves an expected fraction (N − k)/N of the original errors. Random routing has no measured time.
- **frontier.png** and **frontier.csv** replay every whole-trajectory budget. Curves route the highest scores first. Hindsight uses realized losses, an unattainable reference for selection before simulation. Points show actual policy and online learner execution. Only the selected policy has a calibration bound.
- **trajectories.csv** records raw surrogate losses and decisions by split and sample. **calibration.csv** exposes every candidate and bound. **audit.json** gives the checkpoint digest, arguments, selected gate, model metadata, timing and learned tables. Recreate the five random streams in pilot, calibration, in-distribution, dense and larger order with NumPy SeedSequence.spawn.
- One oracle step means one board advanced once. Larger boards cost more per step. Policy timing includes necessary probes and routing. Diagnostic probes, offline frontier reconstruction and full verification are separate. Timings are single observations and sensitive to load. The audit reuses trained weights. Training cost must be added separately using the original training logs. Older ensemble checkpoints can contain default training settings. Prefer the original run configuration for those.
- For a deployment with N boards and A accepted, exact work including calibration is (512 + N − A) × 16 board steps at the defaults, before training and independent verification. It takes more than 512 accepted forecasts to repay calibration in oracle steps. This calculation makes no wall-clock speed claim.

## A strong baseline for known local structure

The online learner begins each split with an empty table. It knows the ECA radius-one neighborhood or the Life-like center bit and count symmetry. It never reads the rule number or oracle table. At each step it queries the board with the most unresolved sites, learns all observed transitions, and repeats until every site can advance. Each query resolves at least one new key. Under a fixed deterministic rule in the assumed family, induction from the initial state gives exact trajectories with at most eight ECA or eighteen Life-like board queries across the batch. Unseen entries remain −1. The verifier checks every frame.

This structural advantage depends on full noiseless observations, synchronous updates and known locality. It does not establish comparable performance for hidden state, changing rules or continuous fields. The learner still computes every site and time step. Its low oracle count measures identification efficiency.
