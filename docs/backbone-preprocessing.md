# Graph-aware inputs for DFCN

**Use 20-component PCA with L2 normalization on ACM.** It raised J4
accuracy from 65.79% to 88.57%, with gains on all ten seeds. Adding
two steps of neighbor averaging changed mean accuracy by only +0.03
points. Keep raw inputs for the DBLP backbone. On AMAP the graph PCA
features themselves clustered substantially better than the learned
fusion. Leave the shared training defaults unchanged.

## Final J4 accuracy with different inputs

| Graph | Original input | PCA | Graph PCA | PCA gain vs original (pp) | Graph PCA gain vs PCA (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DBLP | 71.24 ± 5.00 | 64.52 ± 4.30 | 64.32 ± 3.54 | −6.72 | −0.20 |
| ACM | 65.79 ± 8.92 | 88.57 ± 1.31 | 88.60 ± 1.04 | +22.78 | +0.03 |
| AMAP | 40.94 ± 2.62 | 48.64 ± 7.17 | 43.13 ± 7.02 | +7.71 | −5.51 |

Plain PCA beat original inputs on 2/10 DBLP seeds, 10/10 ACM seeds and
9/10 AMAP seeds. With the secondary L2 readout on AMAP it improved ACC
from 46.91% to 60.04% on average and won on all ten seeds. Graph PCA beat
plain PCA on raw output for 5/10, 4/10 and 4/10 seeds respectively.
The large ACM gain relative to the original input does not establish
a benefit from averaging neighbors. The zero-hop run already captured
almost all of it.

The [summary](../results/summaries/dfcn_preprocessing_summary.csv) gives
ACC, NMI, ARI, macro F1 and paired ACC changes. The
[410 observations](../results/summaries/dfcn_preprocessing.csv) come from
70 new fits scored five ways and 30 saved controls scored twice.
We checked all checkpoint digests and verified the controls against their
recorded J4 configurations and scores. Direct graph PCA reproduced the
previous input-only scores for every DBLP and ACM seed.

## Where the signal changed

The following table follows the two-hop PCA variant through training.
All three stages use the same graph and seeds. The input column is a
direct K-means control. The joint and final columns use raw fused output.

| Graph | Graph PCA input | Joint pretraining | After J4 | Final minus input (pp) |
| --- | ---: | ---: | ---: | ---: |
| DBLP | 71.60 | 60.70 | 64.32 | −7.28 |
| ACM | 88.72 | 87.30 | 88.60 | −0.12 |
| AMAP | 72.76 | 49.83 | 43.13 | −29.63 |

- **DBLP.** The graph PCA input beat plain PCA by 27.32 points before
  training. Its advantage fell to 7.37 points at the joint checkpoint
  and disappeared during fine-tuning. Smoothing the original features
  without PCA reached only 38.84 ± 2.29%, below J4 for every seed.
- **ACM.** Plain PCA input scored 73.55% before training. J4 added
  15.01 points. Graph PCA started much higher, and adding J4 changed
  little. Their final outputs also scored similarly on NMI (63.96% vs
  63.88%), ARI (69.46% vs 69.45%) and macro F1 (88.52% vs 88.53%).
- **AMAP.** The graph PCA input beat its trained output on all ten
  seeds. Most of the decline occurred before KL fine-tuning. L2
  normalization of the final fused vectors recovered some accuracy
  (50.20%), still 22.56 points below the direct input. The [branch investigation](amap-branches.md)
  found that the learned mixture retained 77.41% before local propagation
  and global attention. On ten new seeds it reached 75.70% compared with
  54.18% for full fusion.

## What the comparison isolates

The [earlier readout experiment](backbone-results.md) used graph PCA after
training, alongside the pretrained AE vectors. Here, both encoders see the
transformed features from their first update. Both decoders also reconstruct
in the new feature space. The clustering output remains the original
20-dimensional DFCN fusion, with no extra block appended at evaluation.

For a raw feature matrix X, let U normalize each nonzero row to unit L2
length and let P = D⁻¹(A + I). We apply P twice using sparse matrix products.
PCA centers the transformed columns and retains 20 components using seeded
ARPACK. These transformations use all nodes in the graph, with no labels.

| Input | Features used throughout training | Purpose |
| --- | --- | --- |
| `original` | X | Prior J4 reference at the original input width |
| `pca` | U(PCA(U(X))) | Match width, normalization and projection without neighbor averaging |
| `graph_pca` | U(PCA(P² U(X))) | Measure the effect of two averaging steps before projection |
| `smooth` | P² X | Exploratory DBLP check at the original width without normalization or PCA |

The clean comparison for the effect of smoothing before PCA is
`graph_pca` against `pca`. The two models share the same initial parameter
values and minibatch order per seed. Comparing either with `original`
also changes the input width, feature scaling and reconstruction targets.
All new fits start from scratch. Each has a separate pretraining checkpoint.
The original controls are the unregularized J4 rows from the
[consistency study](../results/summaries/dfcn_consistency.csv).

We fixed both PCA variants before scoring. After seeing the first five
DBLP results, we added `smooth` to check whether retaining all 334 features
would help. This extra check shares the original model dimensions. It
cannot isolate compression from normalization because it removes both.

## Schedule and scoring

The [runner](../scripts/diagnose_preprocessing.py) uses the
[existing plan](../configs/dfcn_diagnostics.json) for independent pretraining
(30 epochs), joint reconstruction (100 epochs) and batches of 256. Both
encoders still use the original graph where required by DFCN. Training uses
the same symmetric normalization as the other J4 runs. The preprocessing
walk uses row normalization on the full graph before batching.

J4 fits centers on normalized fused rows, uses ordinary Student-t
assignments and refreshes targets every 25 epochs. The KL weight is 10,
AE consistency is disabled and the final endpoint is fixed at epoch 100.
Learning rates are 0.0001 on DBLP, 0.00005 on ACM and 0.001 on AMAP.

After training we score the input directly, the fused vectors at the end
of joint pretraining and the final fused vectors. The primary endpoint
uses raw fused vectors. A secondary readout L2-normalizes each fused row.
In the CSV, `input,raw` means K-means directly on the transformed features.
The PCA transforms already include L2 normalization. Each evaluation uses
20 K-means starts with the training seed and the registry class count.
Scores are percentages with population SD across seeds 0–9. Paired
differences use the unrounded scores.

## Reproduce

Run from the project root with local data. The full run trains 70 models.
To check one seed first, append `--datasets dblp --seeds 0`.

```sh
uv run --locked python -m src.data dblp acm amap --offline
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked python -m scripts.diagnose_preprocessing \
  --output results/dfcn_diagnostics/preprocessing-repeat
```

Use `--variants pca graph_pca` to exclude the extra DBLP check. Each
checkpoint and its JSON record are saved together under the dataset and
seed in the output directory. The JSON includes losses, architecture,
schedule, observation scores and checkpoint digest. Add `--summarize-only`
to validate those records and regenerate the CSVs without fitting again.
The runner uses one CPU thread per process. The default DFCN inputs and
training options are unchanged.

To create inputs directly for either encoder, use the
[preprocessing helper](../src/data/preprocessing.py) before `train_dfcn`. The ACM example uses zero hops. Set `hops=2` to
include the graph walk.

```python
from src.data import graph_pca_features, load_dataset
from src.train import train_dfcn
from scripts.diagnose_preprocessing import schedule

graph = load_dataset("acm", offline=True)
seed = 0
x = graph_pca_features(graph.features, graph.adjacency, hops=0, seed=seed)
fit = train_dfcn(x, graph.adjacency, graph.spec.classes, seed=seed, config=schedule("acm"))
```
