# Where should DCRN apply propagation regularization?

**Layer-wise propagation provided little additional accuracy once the
correlation losses were applied to separate branches.** It gained 0.016
percentage points on the nine DBLP seeds outside the pilot and lost 0.017
points on ten ACM seeds. Keep A as the paper reproduction. For a simpler
experimental alternative, use F with branch correlations and no propagation.
E remains useful as an ablation. These results describe two graphs and
one training schedule.

The [weight study](dcrn-gamma.md) found that setting γ to zero improved
DBLP accuracy across ten seeds. The seed-3 pilot asks whether moving the penalty
inside the graph autoencoder recovers that loss while retaining γ = 1,000.
Experiment C changes propagation alone relative to A. B measures the result
of removing that penalty. The second trio repeats these comparisons with
correlation losses on each encoder branch.

## Paired validation of E versus F

Both models use the same branch-specific sample and feature correlations.
E applies symmetric propagation at six IGAE layers with γ = 1,000. F sets
γ to zero. The paired difference is **E minus F** in percentage points.
A positive difference favors E. The primary DBLP comparison excludes
development seed 3. All ten seeds count for ACM.

### DBLP

Across the nine additional seeds, E won six ACC comparisons, lost two and
tied one. The net gain was six correctly matched nodes across all nine runs,
less than one per run. The range was −0.197 to +0.123 percentage points.
The table reports mean scores as percentages. The last column gives the
mean and population standard deviation of the within-seed differences.

| Metric | F, off | E, layer-wise | Paired change |
| --- | ---: | ---: | ---: |
| ACC | 74.420 | 74.437 | +0.016 ± 0.097 |
| NMI | 43.218 | 43.253 | +0.035 ± 0.123 |
| ARI | 44.039 | 44.174 | +0.136 ± 0.175 |
| Macro F1 | 74.412 | 74.400 | −0.012 ± 0.099 |

The most consistent change was in ARI, which improved in seven of the
[nine additional seeds](../results/summaries/dcrn_dblp_gamma_branches_layers_validation_excluding_pilot.csv).
Including seed 3, ACC averaged 74.471% for E and 74.449% for F.
See the [ten-seed summary](../results/summaries/dcrn_dblp_gamma_branches_layers_validation_summary.csv),
[paired changes](../results/summaries/dcrn_dblp_gamma_branches_layers_validation_paired.csv)
and [endpoints](../results/summaries/dcrn_dblp_gamma_branches_layers_validation.csv).

**The larger gain came from changing the correlations.** With propagation
disabled in both runs, F improved ACC over the [earlier fused-correlation
control B](../results/summaries/dcrn_dblp_gamma_validation.csv) by
1.276 points on average and won seven of nine pairs. This comparison
matches the checkpoint hashes, graph, seeds and final epoch across two
code revisions. The branch change modifies both the inputs and the weights.
The E versus F comparison isolates the additional effect of propagation
within one revision.

### ACM transfer

With the same branch coefficients and no retuning, E won five ACC
comparisons and lost five. Across ten runs, E correctly matched five
fewer nodes in total. Its mean differences on the other three metrics
were also smaller than 0.03 percentage points in magnitude.

| Metric | F, off | E, layer-wise | Paired change |
| --- | ---: | ---: | ---: |
| ACC | 88.281 | 88.264 | −0.017 ± 0.140 |
| NMI | 63.602 | 63.597 | −0.004 ± 0.284 |
| ARI | 68.733 | 68.703 | −0.029 ± 0.312 |
| Macro F1 | 88.325 | 88.311 | −0.014 ± 0.141 |

Differences use unrounded scores. See the [ACM summary](../results/summaries/dcrn_acm_gamma_branches_layers_transfer_summary.csv),
[paired changes](../results/summaries/dcrn_acm_gamma_branches_layers_transfer_paired.csv)
and [endpoints](../results/summaries/dcrn_acm_gamma_branches_layers_transfer.csv).
The models train on each graph separately. Transfer here tests the frozen
choice of loss settings. The shared ACM learning rate was 0.00005, and
DBLP used 0.0001. We measured variation across seeds, with no formal
equivalence test.

## Seed-3 results

**Layer-wise propagation recovered 5.40 accuracy points relative to the
fused penalty in Experiment A.** Experiment C scored only 0.05 points
above B. That difference represents two matched nodes out of 4,057.
NMI, ARI and macro F1 each fell slightly relative to B.

| Run | Correlations | Propagation | ACC % | NMI % | ARI % | Macro F1 % |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| A | Fused | Fused | 68.08 | 35.59 | 32.04 | 67.77 |
| B | Fused | Off | 73.43 | 41.39 | 41.16 | 73.50 |
| C | Fused | Layer-wise | 73.48 | 41.28 | 41.09 | 73.47 |
| D | Branches | Fused | 70.47 | 38.29 | 35.93 | 70.07 |
| E | Branches | Layer-wise | 74.78 | 42.88 | 43.72 | 74.69 |
| F | Branches | Off | 74.71 | 42.79 | 43.59 | 74.61 |

**E had the highest scores on this seed.** Relative to B, changing to
branch-specific correlations with propagation off (F) gained 52 matched
nodes. Enabling the layer-wise penalty (E) gained three more. The gain
from B to E therefore came mostly from the change in correlation inputs
and weights along this comparison path. Switching from fused to layer-wise
propagation with branch correlations fixed (D to E) gained 4.31 points.

The [endpoint table](../results/summaries/dcrn_dblp_placement.csv) contains
scores as fractions and offline W&B run IDs. The
[72 gradient probes](../results/summaries/dcrn_dblp_placement_gradients.csv)
help interpret the change. At update 1 the weighted propagation gradient
norm was 3.219 in A and 0.076 in C. Across the 12 probes the median ratio
to the combined gradient of the other terms fell from 13.31% to 0.79%.
These are gradients before Adam rescales them.

## Repeat the validation

DBLP used the same verified joint checkpoints as the earlier weight study.
ACM used raw attributes and a fresh joint checkpoint per seed. Both
conditions reload that checkpoint and use the same view operators, noise
sequence, readout groups and optimizer schedule. For validation we record
the layer divergence in both runs so the first forward pass can be compared
directly. It contributes zero to F. The seed-3 replay reproduced all active
losses and all scores from the E and F pilot runs exactly.

For separate replications, open [the notebook](../notebooks/00_dcrn_gamma.py) and select **validation**
for ten DBLP seeds or **transfer** for ten ACM seeds. Select **layers**
with **fused** correlations for C versus B, or with **branches** for E
versus F. Leave the extra weight at **controls only**. The zero-weight
runs then log the layer divergence with a zero multiplier. Check the DBLP
summary excluding seed 3 before inspecting the full ten-seed mean.

To use the saved DBLP checkpoints directly, run the following from the
repository root. For ACM, set a new output directory, replace
`--validated-dblp` with `--dataset acm` and use `--study transfer`.

```sh
out=results/dfcn_diagnostics/ef_dblp_replay
uv run --locked python -m scripts.run_dcrn --validated-dblp --seeds 0 1 2 3 4 5 6 7 8 9 \
  --correlation-mode branches --propagation-mode layers --gamma 0 1000 \
  --output "$out" --wandb-offline
uv run --locked python -m scripts.analyze_dcrn_gamma --study validation \
  --correlation-mode branches --propagation-mode layers --runs "$out" --output "$out/reports"
```

## How the objectives differ

- **Fused propagation** follows Equation 10 of the [paper](../paper/DCRN.pdf).
  The trainer compares the mean fused embedding with one propagation of
  that embedding over the original row-normalized graph with self-loops.
- **Layer-wise propagation** uses the three IGAE encoder depths and the
  three IGAE decoder depths. Each encoder view propagates its layer output
  one additional step with its own operator, masked or diffused. Average
  the two original outputs and, separately, the two propagated outputs.
  Compare those averages using row-wise softmax and symmetric Jensen–Shannon
  divergence. Each decoder depth uses the original symmetrically normalized
  graph. Sum all six divergences and multiply by γ once.
- **Fused correlations** use the two fused view embeddings.
  **Branch correlations** use the two AE embeddings and the two IGAE
  embeddings separately. For DBLP and ACM the sample coefficients are
  0.01 for AE and 10 for IGAE. The feature coefficients are 0.5 each.
  Both settings keep the expanded Equation 8 diagonal coefficient and the
  same readout partition. Switching to branches changes both the inputs and
  the loss coefficients, so this comparison cannot separate those effects.

The [authors' model](https://github.com/yueliu1999/DCRN/blob/189f6f3/DCRN.py#L276-L283)
and [losses](https://github.com/yueliu1999/DCRN/blob/189f6f3/utils.py#L348-L364)
informed layer placement. The release repeats the propagated distribution
in both KL terms. Our [loss](../src/losses/dicr.py) uses both distributions
symmetrically. The [branch coefficients](https://github.com/yueliu1999/DCRN/blob/189f6f3/utils.py#L428-L433)
come from the same release. All experiments retain our own DFCN backbone,
decoding, initialization, graph construction and final evaluation.

Moving the penalty changes its scale, its inputs and the graph operators.
Equality of γ alone does not imply equal gradient magnitudes. Compare C
against both A and B before attributing any gain to layer-wise smoothing.

## Reproduce all six runs

Use the [verified DBLP seed-3 checkpoint](dblp-validation.md) and a fresh
output directory. The paper defaults remain fused for both switches.
Each DBLP training run uses PCA-50, node-specific fusion, mixture KL, the same
noise sequence and 400 full-graph Adam updates. K-means uses 20 starts
on the clean two-view embedding after the last update. The zero-weight
controls record the raw fused divergence for diagnostics.

```sh
out=results/dfcn_diagnostics/dcrn_placement_replay
run_placement() {
  uv run --locked python -m scripts.run_dcrn --validated-dblp --seeds 3 \
    --correlation-mode "$2" --propagation-mode "$3" --gamma "$4" \
    --gradient-epochs 1 5 10 25 50 100 150 200 250 300 350 400 \
    --wandb-offline --output "$out/$1"
}
run_placement A fused    fused  1000
run_placement B fused    fused  0
run_placement C fused    layers 1000
run_placement D branches fused  1000
run_placement E branches layers 1000
run_placement F branches fused  0
uv run --locked python -m scripts.analyze_dcrn_placement --runs "$out" --output "$out/reports"
```

The [analyzer](../scripts/analyze_dcrn_placement.py) checks all six
configurations, the shared checkpoint and source fingerprint, every
weighted objective and the [gradient probes](dcrn-gamma.md#what-the-gradient-measurements-mean).
Before update 1, it also requires each shared loss and raw gradient norm
to agree exactly for matching placements.
