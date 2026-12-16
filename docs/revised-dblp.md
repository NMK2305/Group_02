# Revised DBLP backbone

This is a single-view DFCN experiment for the DCRN project. It keeps the
`encode → decode` interface used for shared graph views. It trains from
scratch with the project’s own layers, without importing an external model
or checkpoint. Calling `DFCN` or `train_dfcn` without the preset preserves
the earlier architecture and training defaults.

## DBLP pilot

On CPU seed 3, the revised backbone with symmetric graph normalization and
branch-wise KL reached **72.47% raw ACC** after 40 fine-tuning epochs.
That is 0.69 percentage points ahead of J4 on raw embeddings. J4 retained
the higher L2 score. Keep J4 as a control for a multi-seed comparison.

| Configuration | Raw ACC | NMI | ARI | Macro F1 | L2 ACC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original schedule A | 31.33 | 2.32 | 1.95 | 26.66 | 41.43 |
| Original J4 | 71.78 | 40.65 | 37.59 | 72.14 | 77.59 |
| Row, shared scalar, mixture KL | 66.45 | 35.69 | 28.02 | 67.33 | 71.43 |
| Row, shared scalar, branch KL | 66.60 | 36.11 | 28.07 | 67.49 | 72.22 |
| Row, node weights, mixture KL | 65.98 | 35.15 | 27.25 | 66.92 | 71.33 |
| Row, node weights, branch KL | 66.18 | 35.40 | 27.43 | 67.04 | 72.37 |
| Symmetric, node weights, mixture KL | 71.97 | 40.24 | 38.06 | 72.32 | 75.75 |
| Symmetric, node weights, branch KL | 72.47 | 40.92 | 38.73 | 72.79 | 75.87 |

All scores are percentages. Only the last column uses L2-normalized vectors.
The [12 observations](../results/summaries/dfcn_revised_dblp.csv) include
the clean joint checkpoints and store scores as fractions.

- With node weights, switching the entire run from row to symmetric
  normalization raised clean joint ACC from 61.10% to 71.97%. I added this
  comparison after seeing the row-normalized results, so it is exploratory.
- Under row normalization, node-specific weights slightly reduced raw ACC.
  The [ten-seed follow-up](dblp-validation.md) compares both fusion rules
  under symmetric normalization.
- The two previous schedules reuse the same seed 3 raw checkpoint from
  [the backbone diagnostics](backbone.md#fine-tuning-diagnostics). A keeps
  the original centers and refreshes every epoch. J4 reinitializes centers
  on unit vectors and refreshes every 25 epochs. Both use batches of 256,
  giving 16 updates per epoch versus one for the revised model.

The numbers compare fixed training epochs on a single seed. They do not
establish a general improvement or reproduce the two-view DCRN benchmark.

## Run the comparison

Prepare DBLP once with `uv run --locked python -m src.data dblp`. From the
repository root, run the two CPU experiments with the same fixed seed.

```sh
uv run --locked python -m scripts.diagnose_revised_dblp --seeds 3 --epochs 40
uv run --locked python -m scripts.diagnose_revised_dblp --seeds 3 --epochs 40 --normalization symmetric --fusion node
```

The [runner](../scripts/diagnose_revised_dblp.py) fits a centered, unwhitened
50-component PCA on the raw DBLP features, using full SVD in float64.
Training uses float32. The same seed gives both fusion variants identical
initial encoder parameters and AE shuffles. Each variant trains independently.
The two KL trials within each variant start from the same saved checkpoint
and cluster centers. The script evaluates a fresh forward pass after the
last update and uses labels only for scoring.

The runner writes checkpoints, JSON loss histories and a CSV under
`results/dfcn_diagnostics/revised_dblp/<normalization>-epoch<epochs>/`.
Use a different `--output` directory to keep multiple runs of the same
configuration. The runner accepts several seeds and `--device cuda`.
The preset uses 100 fine-tuning epochs unless overridden. The comparison
above uses 40 for consistency with the earlier short DBLP investigation.

## What changed

| Component | Original DFCN pilot | Revised DBLP preset |
| --- | --- | --- |
| Input | 334 raw attributes | 50 principal components |
| AE encoder | 334 → 256 → 128 → 20, ReLU | 50 → 128 → 256 → 512 → 20, LeakyReLU with slope 0.2 |
| Graph encoder | 334 → 128 → 64 → 20, ReLU between layers | 50 → 128 → 256 → 20, tanh before aggregation in hidden layers |
| Graph decoder | Linear output | Tanh before aggregation at each layer, including output |
| Fusion | Scalar attribute weight and complementary graph weight | Independent attribute and graph weights per node and latent dimension |
| Graph training | Symmetric normalization and 256-node induced subgraphs | Row normalization with self-loops and full graph |
| Reconstruction | Sum of raw inner products, graph terms divided by 2N | Sum of two sigmoid similarities, elementwise MSE |
| Guidance | Summed KL to the average assignment | Mean of three KL divergences, averaged over nodes |
| Learning rates | 0.0001 throughout | 0.001 for pretraining, 0.0001 for fine-tuning |

The AE and graph branches each train for 30 epochs. Only the independent
AE splits its inputs into batches of 256. Joint reconstruction uses 100
full-graph updates. K-means initializes centers on raw fused vectors with
20 starts. Both KL variants use the same frozen target from the fused
assignment, refreshed each epoch, and a loss weight of 10.

Node-specific fusion learns two 4,057 × 20 tables in DBLP node order.
Both start at 0.5 and can vary independently. This adds 162,279 parameters
over the single mixing coefficient. Reuse a checkpoint only with the same
node order and feature transform. A subgraph call must pass its original
row IDs as `node_ids`. The trainer handles this automatically. Both graph
attention and the sigmoid adjacency loss operate in row blocks and
recompute intermediate values during backpropagation. Computation still
scales quadratically with the number of nodes.

## Use the revised model from Python

This example selects the symmetric graph used by the strongest raw result
in the pilot. Omit the normalization override to use the row-based preset.

```python
from dataclasses import replace

import torch
from sklearn.decomposition import PCA

from src.data import load_dataset
from src.evaluate import evaluate_embeddings
from src.train import revised_dblp, train_dfcn

torch.set_num_threads(1)
graph = load_dataset("dblp", offline=True)
features = PCA(50, svd_solver="full").fit_transform(
    graph.features.toarray().astype("float64")
)
config, model_kwargs = revised_dblp(len(features))
config = replace(config, finetune_epochs=40, normalization="symmetric")
fit = train_dfcn(
    features,
    graph.adjacency,
    graph.spec.classes,
    seed=3,
    config=config,
    model_kwargs=model_kwargs,
)
print(evaluate_embeddings(fit.embedding, graph.labels, graph.spec.classes, seed=3))
```

For a shared-scalar control, pass `node_fusion=False` to `revised_dblp`.
For KL to the average assignment, set `kl_mode="mixture"` with
`dataclasses.replace`. For checkpoint replay use `load_pretrained` and
`graph_tensors(features, graph.adjacency, normalization=config.normalization)`.
The saved checkpoint contains the joint model before KL fine-tuning.
