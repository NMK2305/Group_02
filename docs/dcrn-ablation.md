# Which parts of DCRN affect DBLP clustering?

**Propagation regularization at γ = 1,000 drove the accuracy drop on
seed 3.** Removing that term alone raised accuracy from 68.08% to 73.43%.
This recovered 217 correctly clustered nodes after Hungarian matching
and put the model 1.26 percentage points above the clean DFCN control.
The control still had higher NMI and ARI.

## Matched results

Each row keeps the inputs and correlation terms fixed. The last column
measures the change in accuracy when propagation is enabled. Differences
use the unrounded [scores and offline run IDs](../results/summaries/dcrn_dblp_ablation.csv).

| Inputs | Correlation losses | ACC without propagation | ACC with propagation | Change in points |
| --- | --- | ---: | ---: | ---: |
| Clean graph | Neither | 72.17% | 64.92% | −7.25 |
| Two views | Neither | 71.63% | 64.41% | −7.22 |
| Two views | Sample | 70.62% | 65.29% | −5.32 |
| Two views | Feature | **73.60%** | 67.32% | −6.29 |
| Two views | Sample and feature | 73.43% | 68.08% | −5.35 |

- **Propagation** lowered all four metrics in all five comparisons.
  With both correlation losses active, adding propagation cost 5.35
  points of ACC, 5.81 of NMI, 9.12 of ARI and 5.72 of macro F1.
- **Feature correlation** improved ACC by 1.97 to 2.91 points in all
  four matched comparisons. With neither of the other losses active, it
  slightly reduced NMI and ARI despite the ACC gain.
- **Sample correlation** reduced ACC by 1.01 points alone and 0.17
  alongside feature correlation. With propagation enabled it improved
  ACC by 0.89 and 0.76 points respectively. The 0.17-point difference
  between the two highest accuracies represents seven nodes.

See the [14 individual comparisons](../results/summaries/dcrn_dblp_ablation_contrasts.csv).
Each difference is the score after adding the indicated component minus
the score before adding it, in percentage points.

## Accounting for the 4.09-point gap

Moving from the clean graph to two views first cost 0.54 points. Adding
both correlation losses then gained 1.80 points. Finally, propagation
cost 5.35 points. Together these changes explain how ACC went from 72.17%
to 68.08%.

The effect of a loss can depend on which other terms are present. As a
second check, the [contribution table](../results/summaries/dcrn_dblp_ablation_contributions.csv)
keeps the view change first and averages each loss's contribution over
all six orders of adding the three losses. This shares interactions equally
among the terms involved. The ACC contributions are −0.54 points for the
views, +0.04 for sample correlation, +2.54 for feature correlation and
−6.13 for propagation. These are different ways of accounting for the same
gap on one seed.

The pilot used seed 3 during backbone development. It cannot establish
how the effects generalize, or whether a smaller positive γ would help.
The next comparison should keep both correlation terms, pair γ = 0 with
γ = 1,000 on the other nine seeds, and report any lower positive weights
as separate experiments. The paper configuration remains available unchanged.

## Design

The [integration pilot](dcrn.md#dblp-integration-pilot) compared clean
single-view DFCN with full two-view DCRN. It changed the graph inputs,
the evaluation embedding and three losses together. To separate these
changes, this diagnostic adds a two-view control trained with reconstruction
and KL alone. It uses every combination of sample correlation (S),
feature correlation (F) and propagation regularization (P) on those same
two views. The paper's single-view Baseline-P provides a separate check
of propagation on the original graph.

All runs start from the same DBLP seed-3 joint checkpoint and use the
same node-specific fusion, PCA-50 features, mixture KL, Adam learning rate
of 0.0001 and 400 full-graph updates. The two-view runs use the same masked
edges, PPR diffusion, feature noise draws and seeded readout partition.
Feature correlation uses the expanded equation 8. Propagation uses a weight
of 1,000. The evaluator recomputes embeddings after update 400 with clean
features, retains the assigned graph operators and fits K-means with 20
starts. No label selects an epoch.

The change from DFCN to the two-view control includes the training and
evaluation effects of the two graph operators and training noise together.
It cannot separate masking from diffusion or noise. Each subsequent
comparison changes one loss while preserving those inputs.

## Reproduction

Prepare DBLP once. Run all ten configurations together in a new directory.
The runner pretrains one model, then reloads the same checkpoint before
every variant. Add `--validated-dblp` to reuse the local pilot checkpoint.

```sh
uv run --locked python -m src.data dblp
out=results/dfcn_diagnostics/dcrn_factorial
uv run --locked python -m scripts.run_dcrn --seeds 3 --output "$out" \
  --wandb-offline --variants Baseline Baseline-P TwoView Baseline-S \
  Baseline-F TwoView-P Baseline-D TwoView-S-P TwoView-F-P Baseline-P-D
uv run --locked python -m scripts.analyze_dcrn_ablation \
  --runs "$out" --output "$out"
```

The [analysis script](../scripts/analyze_dcrn_ablation.py) accepts multiple
run directories. For this study, the original pilot supplied Baseline and
Baseline-P-D, and eight new runs supplied the remaining conditions. The
script checks that the graph, seed, checkpoint, configuration and endpoint
match. It checks initial shared losses within each view setting and
reconstructs every weighted total from the active terms.
The original two records predate source fingerprinting, so their source
digest cells are blank. All eight additional runs share one source digest.
