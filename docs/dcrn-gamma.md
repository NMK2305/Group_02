# How sensitive is DCRN to propagation regularization?

**Removing propagation improved all four clustering metrics on every
DBLP seed.** Keep γ = 1,000 for the paper reproduction. Use γ = 0 as
a separately labeled DBLP ablation with both correlation terms active.
The experiment measures the effect of removing propagation in this
implementation. It cannot establish a universal weight across graphs.

## DBLP replication

The primary comparison uses the nine seeds that were held out of the
propagation pilot. Both settings start from the same verified checkpoint
for each seed. Means and population standard deviations are percentages.
The last column subtracts the paper setting from the zero-weight setting
within each pair, in percentage points.

| Metric | γ = 1,000 | γ = 0 | Paired difference |
| --- | ---: | ---: | ---: |
| ACC | 67.09 ± 1.16 | 73.14 ± 0.74 | +6.05 ± 1.61 |
| NMI | 34.75 ± 1.05 | 41.55 ± 0.88 | +6.80 ± 1.35 |
| ARI | 30.20 ± 1.97 | 40.58 ± 1.16 | +10.38 ± 2.78 |
| Macro F1 | 67.36 ± 1.13 | 73.38 ± 0.68 | +6.01 ± 1.54 |

ACC gains ranged from 2.79 to 8.33 points across the
[nine additional seeds](../results/summaries/dcrn_dblp_gamma_validation_excluding_pilot.csv).
Including seed 3, ACC rose from 67.19% to 73.17%
([all ten seeds](../results/summaries/dcrn_dblp_gamma_validation_summary.csv),
[paired endpoints](../results/summaries/dcrn_dblp_gamma_validation.csv)).
These repetitions measure variability across initializations of one graph.
Only seed 3 was used to compare intermediate weights.

## ACM transfer pilot

The DBLP advantage shrank on ACM. On seeds 0, 1 and 2, removing
propagation changed ACC by −0.03, +0.33 and +0.50 points, respectively.
That corresponds to one fewer, ten more and fifteen more matched nodes.
Both weights used the same 30/100 initialization within each seed, the
original 1,870 attributes and a fine-tuning learning rate of 0.00005.

| Metric | γ = 1,000 | γ = 0 | Mean change in points |
| --- | ---: | ---: | ---: |
| ACC | 85.99 | 86.26 | +0.26 |
| NMI | 58.43 | 58.93 | +0.50 |
| ARI | 63.12 | 63.73 | +0.62 |
| Macro F1 | 86.08 | 86.34 | +0.25 |

The [summary](../results/summaries/dcrn_acm_gamma_transfer_pilot_summary.csv)
uses unrounded [paired endpoints](../results/summaries/dcrn_acm_gamma_transfer_pilot.csv).
The three-seed result is exploratory. The evidence supports keeping the
paper weight as the benchmark default and reporting the zero-weight
comparison separately.

## DBLP sensitivity on seed 3

**Accuracy fell as γ increased above 1.** With the same checkpoint and
training budget, γ = 0 and γ = 1 both recovered 217 matched nodes compared
with γ = 1,000. No positive weight beat the zero-weight control on ACC.
The two extremes exactly reproduced all four scores and every shared
loss at all 400 updates from the earlier ablation and integration runs.

| γ | ACC % | NMI % | ARI % | Macro F1 % | Median gradient ratio |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 73.43 | 41.39 | 41.16 | 73.50 | 0 |
| 1 | 73.43 | 41.40 | 41.14 | 73.49 | 0.00048 |
| 10 | 73.26 | 41.12 | 40.79 | 73.26 | 0.00456 |
| 100 | 72.79 | 40.34 | 39.99 | 72.73 | 0.03308 |
| 500 | 70.94 | 38.44 | 36.67 | 70.84 | 0.08478 |
| 1,000 | 68.08 | 35.59 | 32.04 | 67.77 | 0.13306 |

The [endpoint table](../results/summaries/dcrn_dblp_gamma.csv) includes
the offline W&B IDs. The [72 gradient measurements](../results/summaries/dcrn_dblp_gamma_gradients.csv)
show why the size of the scalar loss alone can mislead. At the first
step with γ = 1,000, the weighted propagation loss was 1.105 and the
feature loss was 0.874. Their gradient norms were 3.22 and 23.61.

At γ = 1,000, feature correlation had the largest gradient at all 12 probes.
Propagation reached 6.4% to 19.1% of the norm of the other gradients
combined. It exceeded the weighted KL gradient at the first eight probes,
through update 200. At seven probes its cosine with the sum of the other
gradients was negative.
These observations rule out global gradient dominance at the sampled
steps. They leave open whether individual parameter groups or sustained
changes in the direction of optimization explain the drop.

## What the gradient measurements mean

The [matched ablation](dcrn-ablation.md) identified propagation as the
largest source of the seed-3 accuracy drop. This experiment keeps both
correlation losses and both views active. Only the multiplier γ on the
Jensen–Shannon term changes. The [paper configuration](dcrn.md) still
defaults to 1,000.

For each weight the [probe](../src/dcrn_gradients.py) evaluates every loss
on the same forward pass at updates 1, 5, 10, 25, 50, 100, 150, 200, 250,
300, 350 and 400, just before the optimizer step. It computes gradients
over all trainable parameters, filling unused coordinates with zero.
The gradient table includes raw and weighted L2 norms. The KL multiplier
is 10. Reconstruction and both correlation terms have unit multipliers.

Let $p = \gamma \nabla L_R$ and $b = \nabla (L_{REC} + 10 L_{KL} + L_N + L_F)$.

- **Ratio** is $\lVert p \rVert_2 / \lVert b \rVert_2$. Above one, the propagation gradient is
  larger than the combined gradient of the other terms at that update.
  Summing the vectors before measuring their norm preserves cancellation.
- **Cosine** is $p^\top b / (\lVert p \rVert_2 \lVert b \rVert_2)$. Negative values indicate opposing
  gradients. The cosine is undefined at γ = 0 and the CSV leaves it blank.
- **Total norm** measures $\lVert p+b \rVert_2$. Adam uses running moments to rescale
  coordinates, so these probes cannot tell us how much of the parameter
  update each term caused. The sampled epochs are unevenly spaced.
  Probe counts describe those observations only.

All settings share the seed-specific pretrained model, cluster centers,
readout groups, masked graph, PPR diffusion and noise sequence. Each
trajectory evolves independently after the first update. Only the clean
embedding after update 400 enters the K-means evaluation.

## Reproduce the pilot

Use a fresh directory with the [validated DBLP checkpoints](dblp-validation.md).
Omit `--validated-dblp` to pretrain a new joint checkpoint shared across
all six weights. This creates a separate experiment.

```sh
out=results/dfcn_diagnostics/gamma_replay
uv run --locked python -m scripts.run_dcrn --validated-dblp --seeds 3 \
  --gamma 0 1 10 100 500 1000 --gradient-epochs 1 5 10 25 50 100 150 200 250 300 350 400 \
  --wandb-offline --output "$out"
uv run --locked python -m scripts.analyze_dcrn_gamma --runs "$out" --output "$out/reports"
```

The runner accepts one or more γ values and starts each from the saved
checkpoint. W&B stays offline. The analyzer checks graph and source
fingerprints, matching initial losses, the training schedule, every
weighted total, the complete gradient schedule and the gradient identities.

## Reproduce the paired comparison

The DBLP runs reused the fully probed seed-3 endpoints for γ = 0 and
1,000. A fresh run with the same ten verified initializations uses

```sh
out=results/dfcn_diagnostics/gamma_dblp_pairs
uv run --locked python -m scripts.run_dcrn --validated-dblp \
  --seeds 0 1 2 3 4 5 6 7 8 9 --gamma 0 1000 --wandb-offline --output "$out"
uv run --locked python -m scripts.analyze_dcrn_gamma --study validation \
  --runs "$out" --output "$out/reports"
```

For the ACM pilot use `--dataset acm` in place of `--validated-dblp`,
select `--seeds 0 1 2`, use a new directory and specify
`--study transfer_pilot` for analysis. Use `--study transfer` for ten seeds.

Run `uv run --locked marimo edit notebooks/00_dcrn_gamma.py` on a CUDA
machine or CPU. The [notebook](../notebooks/00_dcrn_gamma.py) opens in
saved mode. Smoke checks the pipeline. Validation runs DBLP seeds 0–9
with γ = 0 and 1,000 and optionally one smaller positive weight. Freeze
the choice before running validation and keep it fixed for ACM transfer.
Use ACC as the primary outcome and retain NMI, ARI and macro F1.

For DBLP, read the nine-seed table excluding development seed 3 first.
The all-seed table includes seed 3 for comparability with the project
protocol. Each row reports the mean, population standard deviation,
paired change from γ = 1,000 in percentage points, dispersion of paired
changes, wins and ties. The notebook keeps reruns separate from the
repository tables and skips completed seed groups on restart.
