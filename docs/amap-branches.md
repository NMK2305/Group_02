# Where AMAP accuracy drops in DFCN

**For graph PCA inputs on AMAP, read the joint checkpoint before the
fusion layer propagates the branch mixture.** On ten fresh seeds this
raised raw K-means accuracy from 54.18% to 75.70% at the same weights.
The AE output alone reached 75.85%. For an inference path that only needs
the AE, the graph encoder can be skipped after joint training. The result
does not establish that training the AE alone would work as well.

## Original runs, seeds 0–9

The [preprocessing experiment](backbone-preprocessing.md) found that
two-hop PCA inputs achieved 72.76% ACC before training, 49.83% at the joint
checkpoint and 43.13% after KL fine-tuning. We traced this decline through
the two encoders and three successive operations inside fusion.

| Representation | Independent raw | Joint raw | Independent L2 | Joint L2 |
| --- | ---: | ---: | ---: | ---: |
| Attribute encoder (AE) | 74.90 | 76.76 | 74.19 | 73.21 |
| Graph encoder (IGAE) | 64.32 | 55.45 | 71.85 | 63.19 |
| Weighted mixture | 75.10 | **77.41** | 74.54 | 72.97 |
| After local propagation | 69.13 | 69.19 | 75.78 | 74.36 |
| Full fusion with global attention | 69.13 | **49.83** | 75.78 | 50.30 |

The raw AE result improved by 1.85 points during joint training. IGAE
fell by 8.87 points, yet the mixture improved by 2.31 points. At the joint
checkpoint mean vector lengths were 9.52 for AE and 0.54 for IGAE.
The mean learned AE weight was 0.526. Nearly equal coefficients therefore
gave the two branches very different scales in the mixture.

Local propagation reduced raw ACC by 8.23 points relative to the mixture,
then the global residual reduced it by another 19.35. Both raw declines
occurred on all ten seeds. L2 normalization changed the local effect to a
1.40-point gain, but the global residual still cost 24.07 points. The
residual coefficient started at zero and averaged −0.226 after joint
training. This is a comparison of representations at fixed weights.
Training without attention would be a separate experiment.

Two controls test the contribution of the graph branch at the joint
checkpoint. Propagating AE alone gave 70.23% raw and 74.69% L2. Normalizing
both branches before mixing and propagating gave 49.41% raw and 74.27% L2.
Neither control includes global attention.

**Plain PCA behaves differently.** On the same ten seeds without input
smoothing, raw AE, IGAE and mixture ACC reached 49.53%, 55.63% and 49.15%.
Local propagation raised L2 ACC from 48.99% to 70.70%, then full fusion
reduced it to 56.48%. The recommendation depends on the input transform.

See the [original observations](../results/summaries/dfcn_amap_branches.csv)
and [summary](../results/summaries/dfcn_amap_branches_summary.csv).

## Fresh validation, seeds 10–19

After inspecting the original runs, we fixed the candidate as the raw
mixture with two-hop graph PCA at the joint boundary. We then pretrained
ten new models on AMAP with the same schedule. These seeds check training
variability on the same graph. They do not measure transfer to new graphs.

| Raw representation | ACC ± SD | NMI | ARI | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Graph PCA input | 72.77 ± 0.21 | 64.97 | 54.26 | 68.60 |
| AE | 75.85 ± 3.38 | 65.62 | 55.21 | 75.09 |
| IGAE | 55.07 ± 3.64 | 49.41 | 30.32 | 54.51 |
| Weighted mixture | **75.70 ± 3.50** | 65.51 | 55.13 | 74.92 |
| Local propagation | 60.46 ± 5.94 | 50.90 | 35.97 | 55.38 |
| Full fusion | 54.18 ± 5.14 | 43.59 | 30.13 | 49.72 |

The mixture beat full fusion in 10/10 pairs, gaining 21.52 points on
average with gains from 11.02 to 30.63. It beat direct input clustering
in 8/10 pairs, averaging +2.94 points. Against AE alone it won once,
tied twice and lost seven times, averaging −0.15 points. There is little
evidence that the mixture adds value over AE alone for this input.

The largest raw decline shifted to local propagation (−15.24 points).
Global attention then cost another 6.27 points on average. After L2
normalization the local representation reached 75.10% and the full
output 56.32%. Global attention reduced L2 ACC on all 20 graph PCA seeds
across both cohorts. The standard DFCN forward pass remains unchanged.

See the [fresh observations](../results/summaries/dfcn_amap_fresh.csv)
and [summary](../results/summaries/dfcn_amap_fresh_summary.csv).

## Measurement and replay

The [diagnostic runner](../scripts/diagnose_amap_branches.py) uses all
7,650 nodes and eight clusters. For seeds 0–9 it repeats the 30 independent
epochs for both PCA inputs and checks every epoch loss against the source
record. The independent output is read before any joint updates. The
untrained fusion has weights α = 0.5 and β = 0. At the second boundary
the runner loads the saved checkpoint after 100 joint epochs. It verifies
the checkpoint SHA-256 and reproduces the input scores, fused vector norm
statistics and both fused evaluations. New seeds use the same two stages
from scratch and stop before KL fine-tuning.

For the weighted mixture M = α AE + (1 − α) IGAE, local propagation gives
L = S M using the symmetrically normalized graph with self-loops. Full
fusion gives L + β softmax(L Lᵀ) L. Each component gets its own K-means
fit with the training seed and 20 starts. L2 scores normalize the rows
immediately before K-means. Labels enter scoring only. All summary scores
are percentages with population SD. Changes use unrounded paired scores.

Run from the project root. The first command after the environment setup
is needed only if the original preprocessing checkpoints are missing.

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked python -m scripts.diagnose_preprocessing --datasets amap
uv run --locked python -m scripts.diagnose_amap_branches
uv run --locked python -m scripts.diagnose_amap_branches --fresh
```

Use `--summarize-only` to rebuild the CSVs from the local diagnostic JSON
and checkpoints. The fresh run writes to its own subdirectory.

## Use the intermediate output

```python
from pathlib import Path
import torch
from src.data import graph_pca_features, load_dataset
from src.evaluate import evaluate_embeddings
from src.train import graph_tensors, load_pretrained

torch.set_num_threads(1)
seed = 10
graph = load_dataset("amap", offline=True)
features = graph_pca_features(graph.features, graph.adjacency, hops=2, seed=seed)
x, adj = graph_tensors(features, graph.adjacency)
folder = Path("results/dfcn_diagnostics/amap_branches/fresh") / f"seed-{seed}"
model = load_pretrained(folder / "graph_pca.pt")
with torch.no_grad():
    z = model.encode(x, adj, fusion_stage="mixed").z.numpy()
scores = evaluate_embeddings(z, graph.labels, graph.spec.classes, seed, n_init=20)
```

Use `fusion_stage="local"` to include local propagation, or omit the
argument for full fusion. Both early outputs skip global attention. To
evaluate only the AE at these weights, use `model.ae.encoder(x)` inside
the same no-gradient block.
