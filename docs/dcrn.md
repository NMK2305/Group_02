# Two-view DCRN

The [training loop](../src/train_dcrn.py) follows Algorithm 1 of
[Liu et al., AAAI 2022](../paper/DCRN.pdf). It uses the team's
[DFCN encoders, fusion and decoders](backbone.md#interface-for-dcrn).
The view design, seeded group readout and ablation switches build on the
team's [DCRN branch](https://github.com/eiwik1402/clustering/tree/0321a0f).
The [authors' release](https://github.com/yueliu1999/DCRN/tree/189f6f3)
served as a reference for comparison. Training uses our own code and
locally pretrained weights.

## DBLP integration pilot

The [paired results](../results/summaries/dcrn_dblp_pilot.csv) use CPU
seed 3 and the same verified node-fusion checkpoint from the
[backbone study](dblp-validation.md). Both models used PCA-50, mixture KL
and 400 fine-tuning epochs. DCRN used the expanded feature loss. Scores
below are percentages from the final update.

| Model | ACC | NMI | ARI | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| DFCN control | 72.17 | 42.31 | 43.31 | 71.74 |
| Full DCRN | 68.08 | 35.59 | 32.04 | 67.77 |

DCRN scored 4.09 percentage points lower on ACC for this seed. The
[matched ablation study](dcrn-ablation.md) separates the change in views
from the three additional losses. Removing propagation regularization
while keeping both correlation losses raised ACC to 73.43%. Seed 3 also
informed the backbone design. The [propagation study](dcrn-gamma.md)
repeats the comparison on nine additional seeds.

## From the original graph to cluster assignments

1. **Pretrain and initialize** (Algorithm 1, steps 1–2). Train the AE and
   IGAE separately for 30 epochs, then jointly reconstruct attributes and
   structure for 100 epochs. Fit K-means with 20 starts to the clean fused
   embedding. Save the network and centers before any KL updates. Each
   variant reloads this exact initialization.
2. **Build the views** ([equations 1–3](../src/augmentations.py)). Rank
   existing undirected edges by cosine similarity of their endpoints in
   the pretrained embedding. Remove the lowest 10% once, rounding to the
   nearest edge count. Use symmetric normalization after adding self-loops.
   For the second view, solve the personalized PageRank system on the
   original symmetric graph. Multiply the two copies of the features by
   independent Gaussian noise with mean 1 and standard deviation 0.1 each
   epoch. Preserve the original node order in both views.
3. **Encode and combine** ([equation 9](../src/models/dcrn.py)). One DFCN
   encodes both views with shared parameters. Keep the two fused embeddings
   for correlation losses. Their mean is the clustering embedding. Average
   each branch across views for triplet KL and decode the clustering
   embedding on the original symmetric graph.
4. **Optimize** ([equations 4–12](../src/losses/dicr.py)). Adam updates
   all model parameters including the centers for 400 full-graph steps.
   Refresh the detached target from the fused assignments each step.
   The total objective is

   $$
   L = L_N + L_F + 1000 L_R + L_{REC} + 10 L_{KL}.
   $$

5. **Evaluate** (Algorithm 1, step 12). Recompute the average embedding
   after the final parameter update, using clean attributes and both fixed
   graph operators. Run K-means on the raw embedding with the seed and 20
   starts. The class count comes from dataset metadata. Ground truth enters
   only when scoring the final predictions.

### Interpretations and controls

- **Correlation.** The compact and expanded forms of equations 5 and 8
  have different coefficients. The default uses the expanded sums. The
  diagonal squared errors are divided by N for sample correlation and by
  d² for feature correlation. Off-diagonal errors are averaged over all
  distinct pairs. Use `--feature-weighting balanced` to divide the feature
  diagonal by d, as in the teammate's version. The implementation computes
  the squared norm of the cross-view cosine matrix from two smaller Gram
  matrices. Tests compare the value and gradients to an explicit matrix.
- **Readout.** Figure 3 averages groups of nodes without specifying their
  membership. A shared seeded permutation splits nodes into K nearly equal
  groups for both views and every epoch. K defaults to the cluster count.
  Set `--readout-k` for sensitivity tests.
- **Propagation.** Equation 10 uses the original row-normalized adjacency
  with self-loops. Apply softmax over each node's coordinates before
  computing Jensen-Shannon divergence. The trainer applies correlation
  losses to the fused views and propagation to their mean. It does not
  use the release's dataset-specific branch weights by default.
  The [placement study](dcrn-placement.md) tests the independent switches
  `--propagation-mode layers` and `--correlation-mode branches`.
- **Backbone.** The runner uses the [revised architecture](revised-dblp.md)
  with node-specific fusion by default. Choose `--fusion scalar` for the
  shared-weight control. DBLP uses centered PCA-50 with full SVD. Other
  graphs use loader features. Joint reconstruction retains the IGAE
  encoder and decoder sigmoid inner products and a structure weight of 0.1.
  The default `--kl-mode mixture` follows DFCN's triplet assignment mixture.
  Use `--kl-mode branches` to match the revised single-view pilot.
- **Schedule.** Pretraining uses a learning rate of 0.001. Fine-tuning uses
  0.001 for AMAP, 0.0001 for DBLP, 0.00005 for ACM and 0.00001 for CITE,
  PUBMED and CORAFULL. PPR teleport probability is 0.1 for PUBMED and 0.2
  elsewhere. Wiki uses the DBLP learning rate as a transfer setting.

## Reproduce a paired run

Prepare the data once and give each invocation a separate output directory.

```sh
uv run --locked python -m src.data dblp
uv run --locked python -m scripts.run_dcrn --dataset dblp --seeds 3 \
  --variants Baseline Baseline-P-D --wandb-offline \
  --output results/dfcn_diagnostics/dcrn_pair
```

Use `--validated-dblp` to reuse the verified local joint checkpoints from
[DBLP validation](dblp-validation.md). The runner checks the seed, graph,
checkpoint digest and training settings before loading. It starts at the
joint checkpoint even if 40- or 100-epoch scores already exist. Leave the
flag off to train from scratch. Use `--smoke` for one epoch per stage or
`--epochs` to change only the last stage.

| Variant | Graph inputs | Additional terms | Comparison |
| --- | --- | --- | --- |
| Baseline | Clean | None | DFCN control |
| Baseline-P | Clean | Propagation | Table 4 |
| Baseline-S | Masked and diffused | Sample | Figure 5 |
| Baseline-F | Masked and diffused | Feature | Figure 5 |
| Baseline-D | Masked and diffused | Sample and feature | Table 4, also called Baseline-F-S in Figure 5 |
| Baseline-P-D | Masked and diffused | Sample, feature and propagation | Full DCRN |
| TwoView | Masked and diffused | None | Effect of changing views alone |
| TwoView-P | Masked and diffused | Propagation | Propagation with fixed views |
| TwoView-S-P | Masked and diffused | Sample and propagation | Full model without feature correlation |
| TwoView-F-P | Masked and diffused | Feature and propagation | Full model without sample correlation |

For the custom edge ablation, keep the same seed, checkpoint, noise and
`--edge-drop` while switching `--edge-mode similarity` to `--edge-mode random`.
A zero drop rate preserves all edges in the first graph.

The runner saves each variant's configuration, checkpoint SHA-256, loss
history and scores in a per-seed JSON file. The total loss includes weights.
Individual terms are unweighted. The combined `scores.csv` stores fractions.
Offline W&B logging is optional. No run is published automatically.

The default device is CPU. `--device cuda` selects CUDA. Exact PPR stores
a dense N × N matrix and needs temporary space for the solve. At about
20,000 nodes each float32 matrix takes about 1.5 GiB. Check available
memory before running PUBMED or CORAFULL. The sample loss uses all nodes
and global attention operates in blocks.
