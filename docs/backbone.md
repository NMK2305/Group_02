# DFCN backbone and training

The implementation follows the equations and Algorithm 1 of
[Deep Fusion Clustering Network](https://arxiv.org/pdf/2012.09600) (DFCN).
The [DCRN paper](../paper/DCRN.pdf) uses this backbone in its two-view model.
The single-view DFCN result and a DCRN run are separate experiments.

## Train and reuse a model

Run from the repository root. The example fits DFCN on DBLP, saving the
initialization needed for the two-view experiments before DFCN fine-tuning.
Use a separate path for each data version, preprocessing choice, model and seed.

```python
from pathlib import Path
from src.data import load_dataset
from src.evaluate import evaluate_embeddings
from src.train import TrainConfig, load_pretrained, train_dfcn

graph = load_dataset("dblp")
seed = 0
cfg = TrainConfig(lr=1e-4, batch_size=256)
path = Path("checkpoints") / f"dblp-{graph.spec.sha256[:12]}-raw-b256-{seed}.pt"
result = train_dfcn(
    graph.features, graph.adjacency, graph.spec.classes,
    seed=seed, config=cfg, pretrained_path=path,
)
scores = evaluate_embeddings(
    result.embedding, graph.labels, graph.spec.classes, seed, n_init=cfg.n_init
)
print(scores)
backbone = load_pretrained(path)
```

The training API takes features and raw adjacency in loader order. It computes
symmetric normalization with self-loops once. Labels enter only at scoring.
The returned model is in evaluation mode, and the embedding is a CPU NumPy
array from a fresh full-graph forward pass after the last update.

| Stage | Default | Operation |
| --- | ---: | --- |
| Independent pretraining | 30 epochs | Separate Adam optimizers for the attribute autoencoder (AE) and improved graph autoencoder (IGAE). Each uses its own decoder. |
| Joint pretraining | 100 epochs | Decode the fused representation through both decoders and optimize reconstruction. |
| Initialization | 20 K-means initializations | Fit centers on the fused embedding with the supplied seed. Save the optional checkpoint here. |
| DFCN fine-tuning | 200 epochs | Train both encoders, fusion, decoders and centers together with reconstruction and triplet KL divergence. |

Set `finetune_epochs=0` to prepare an initialization only. The checkpoint
contains the model dimensions, parameter state, seed, training configuration
and pretraining history. It does not contain training examples, optimizer
moments or fine-tuned weights. Use `load_pretrained` to start each variant
from the same initialization. Match the seed, data, preprocessing and model
settings before reusing a checkpoint. The DCRN paper's 400-epoch training
stage belongs in the two-view training loop.

## Interface for DCRN

Call `encode` on one network twice to share parameters. Its three tensors
`z_ae`, `z_igae` and `z` are all shaped `[nodes, latent_dim]`. Each view must
use the same node order. Pass the prepared adjacency for each view directly.
The encoder applies no additional graph normalization.

```python
from src.models import Embeddings

# x1, x2, a_masked, a_diffused and a_decode come from the view builder.
backbone.train()
first = backbone.encode(x1, a_masked)
second = backbone.encode(x2, a_diffused)
z = (first.z + second.z) / 2
combined = Embeddings(
    (first.z_ae + second.z_ae) / 2,
    (first.z_igae + second.z_igae) / 2,
    z,
)
output = backbone.decode(combined, a_decode)
```

Averaging the two fused embeddings follows DCRN equation 9. Averaging the
branch embeddings for this example is an integration choice. Keep the original
views available for correlation losses. The view builder, DICR loss and
decoder graph selection belong to the DCRN implementation.

## Equations and implementation choices

- **Architecture.** Hidden widths default to (256, 128) for the AE and
  (128, 64) for IGAE with a shared latent width of 20. Set `model_kwargs`
  with `ae_hidden`, `graph_hidden`, `latent_dim` and `block_size` to override
  them. Both networks have mirrored decoders, ReLU hidden layers and linear
  outputs. These widths and activations are implementation choices.
- **Graph reconstruction (DFCN equations 1–5).** The graph decoder targets
  normalized adjacency times X. We interpret the unspecified multi-level inner
  product as the sum of the graph embedding and reconstructed attribute Gram
  matrices. With H formed by concatenating these representations, this is
  H Hᵀ. The loss expands the squared error with Hᵀ H when that is smaller.
  Accessing `output.adj_hat` explicitly builds the dense node-by-node matrix.
- **Fusion (equations 6–9).** A learned scalar initialized to 0.5 mixes both
  encoders. Propagation yields local features. Unscaled row-softmax attention
  over all local features supplies a global residual with initial weight zero.
  Splitting query rows into blocks of 1,024 keeps the same keys and values.
  Backward recomputes attention weights to limit memory.
- **Clustering (equations 10–13).** Student-t assignments use one degree of
  freedom and shared centers. Squared fused assignments are divided by cluster
  mass, normalized per node and detached. `target_interval` defaults to one
  epoch. The KL term compares this fixed target with the arithmetic mean of
  the three assignment distributions.
- **Loss scales.** The default uses AE mean squared error, graph squared
  errors divided by 2N and summed KL. The graph adjacency coefficient is 0.1
  and the clustering coefficient is 10. The optional `mean_losses=True`
  changes graph terms to elementwise MSE and averages KL across nodes.
  Record this choice for each run. DCRN propagation uses a separate coefficient.
- **Schedule.** One epoch visits every node once. We use a fixed final epoch
  without label-based model selection. DFCN mentions early stopping but does
  not specify a reproducible stopping rule. The default learning rate is
  0.0001 for DBLP. Use 0.00005 for ACM in the DFCN baseline.

## Batching and hardware

`batch_size=None` trains on the full graph. DFCN reports a batch size of 256
without specifying graph sampling. This implementation shuffles node IDs each
epoch and takes the induced submatrix of the normalized graph. Cross-batch
edges are omitted during optimizer steps. Global targets and K-means still
use all nodes. Loss histories are arithmetic means over optimizer steps.
Changing `block_size` only affects attention memory. Changing `batch_size`
changes the graph seen during training.

CPU and CUDA use sparse COO for graph propagation. MPS uses dense adjacency.
The feature matrix and decoder outputs are dense on all devices. Estimate
memory before using high-dimensional graphs, especially CORAFULL. With
19,793 nodes even a single dense float32 adjacency costs about 1.46 GiB.
Only CPU and a short MPS run on DBLP have been checked locally.

## Preliminary checks

These are local debugging results on raw DBLP features, seed 0, with the
30/100/200 schedule and 20 K-means initializations. They are single runs
without W&B tracking. The published DFCN mean in DCRN Table 3 is 76.00% ACC.

| Optimization graph | Default loss ACC | Mean loss ACC |
| --- | ---: | ---: |
| Full graph | 33.97% | 34.36% |
| 256-node batches | 31.08% | 31.85% |

The performance gap is unresolved. In the first random partition only 226
of 3,528 DBLP edges stayed within batches. The full-graph result is also
low, so dropped edges alone cannot explain the gap. Before a multi-seed
comparison, check feature preprocessing, latent scale, the inner-product
decoder convention and the relative sizes of the loss terms. The tests
compare equations and gradients against explicit calculations and replay
a saved initialization. They do not establish reproduction of the paper scores.

## Fine-tuning diagnostics

We tested whether the drop in DBLP accuracy came from K-means, the clustering
objective or the optimization schedule. We kept the original DFCN defaults.
These experiments are exploratory and do not count as the final DCRN runs.

### Repeat the pilot

From the repository root, use the [marimo notebook](../notebooks/00_dfcn_gpu_diagnostics.py)
or the command line. The [plan](../configs/dfcn_diagnostics.json) specifies
learning rates, variants and observation epochs. Rates for additional graphs
are provisional. Run the small check before committing GPU time.

```sh
uv run --locked python -m scripts.diagnose_dfcn --smoke --variants A F
uv run --locked python -m scripts.diagnose_dfcn --seeds 0 --wandb offline --csv results/dfcn_diagnostics/initial.csv
uv run --locked python -m scripts.diagnose_dfcn --seeds 1 2 --variants A F --wandb offline --csv results/dfcn_diagnostics/repeats.csv
```

- Each training seed starts with one raw-feature checkpoint, using 30 epochs
  per branch and 100 joint epochs with batches of 256. Each variant reloads
  those weights. Unit guidance reinitializes centers with K-means on unit
  vectors and normalizes both vectors and centers for Student-t assignments.
  It leaves reconstruction inputs unchanged.
- Each fit lasts 200 epochs. The runner stores embeddings at epochs 0, 1, 5,
  25, 100 and 200. It uses labels only after the fit to evaluate K-means
  with the training seed and 20 initializations. Every snapshot gets two
  evaluations using raw and row-normalized (L2) embeddings. B is the L2
  evaluation of A. Only epoch 200 enters final pilot comparisons.
- For the first batch following each snapshot except the last, we measure
  gradient norms of reconstruction and weighted KL separately on the two
  encoders and fusion parameters. Centers and decoders are excluded.
- For a CUDA host, open the notebook, check the detected GPU, then choose
  **smoke**, DBLP, A and F, seed 0. After checking the results, change the
  graph and select **pilot** for the full schedule. For PUBMED or CORAFULL,
  check one minibatch variant first. Full-graph targets and embedding
  snapshots still require all nodes. G and I also backpropagate through the
  entire graph. The CLI accepts `--device cuda --dataset pubmed`.
- Smoke checks use one epoch per stage and two K-means initializations.
  Outputs are separate from the pilot. Per-trial JSON files contain the
  configuration, data and checkpoint digests, environment, metrics and
  losses under `results/dfcn_diagnostics/{smoke,pilot}/<graph>/seed-<n>/`.
  Repeating a variant replaces its local JSON. Use `--output` for a new
  directory or download the JSON and CSV in the notebook.
- Data downloads are automatic unless the CLI receives `--offline`. W&B
  logging defaults to disabled. Offline logging writes to local `wandb/`.
  Online logging uses the authenticated account and the project
  `dcrn-reproduction` by default. Each completed variant has one run.
  The notebook can also be checked headlessly with
  `uv run --locked marimo export html notebooks/00_dfcn_gpu_diagnostics.py -o /tmp/dfcn.html -f -- --smoke true`.

### DBLP results

The [72 recorded observations](../results/summaries/dfcn_dblp_pilot.csv)
cover 12 CPU trials with Python 3.11.14, PyTorch 2.15.0 and scikit-learn
1.9.1. We recorded the completed trials in W&B offline. The CSV stores
fractions. The tables below use percentages.

| Seed 0 variant | Change from A | Raw ACC | L2 ACC |
| --- | --- | ---: | ---: |
| A / B | Original training, both evaluations | 31.08 | 35.89 |
| C | Unit guidance | 38.28 | 43.65 |
| D | Average only KL over batch nodes | 34.80 | 36.97 |
| E | Refresh target every five epochs | 32.17 | 35.86 |
| F | Continue reconstruction with KL disabled | 38.92 | 73.90 |
| G | C with full-graph fine-tuning | 49.20 | 68.79 |
| H | C with batch-mean KL | 43.73 | 52.65 |
| I | H with full-graph fine-tuning | 40.84 | 64.28 |

On the shared seed 0 checkpoint, initial raw ACC was 30.07% and initial L2
ACC ranged from 72.71% to 72.76% across repeated evaluations. Under A, L2
ACC fell to 58.22% by epoch 5 and 35.54% by epoch 25. The first weighted KL
gradient was 996 times the reconstruction gradient. D reduced that ratio to
3.89 but recovered only 1.08 percentage points in final L2 ACC. The initial
gradient ratio alone is a poor predictor of final quality. G and I alter
both graph context and the number of optimizer steps per epoch (16 to 1).

We repeated A and F with two additional training seeds after inspecting seed
0. The following means and population standard deviations cover seeds 0–2.

| Training and readout | ACC | NMI | ARI | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| A, raw | 32.69 ± 1.24 | 5.93 ± 0.67 | 5.93 ± 0.83 | 27.06 ± 1.18 |
| A, L2 | 37.19 ± 1.09 | 7.40 ± 0.55 | 6.74 ± 1.37 | 36.34 ± 1.25 |
| F, raw | 36.49 ± 3.54 | 8.54 ± 4.83 | 3.82 ± 2.02 | 32.36 ± 4.01 |
| F, L2 | 74.76 ± 1.62 | 41.32 ± 1.93 | 45.09 ± 2.75 | 74.38 ± 1.57 |

F preserved useful directions on all three seeds, but its raw ACC stayed
low. This points to two issues in our implementation. K-means is sensitive
to vector length, and the current KL training step degrades directional
separation. F omits the clustering loss and cannot stand in for the published
DFCN baseline. A useful next check is to compare the frozen full-graph target
with the assignments actually seen on each induced subgraph, holding the
number of optimizer updates fixed.

## Graph encoder pretraining

The [stage notebook](../notebooks/00_igae_pretraining.py) asks when the graph
encoder starts favoring a single shared center. The [pilot CSV](../results/summaries/igae_stages.csv)
uses fractional scores. The JSON runs in the local
`results/dfcn_diagnostics/stages/` directory also retain losses, per-center
counts, hyperparameters and library versions. Repeating the same combination
of mode, graph, seed, variant and scope replaces its local JSON.

For each training seed, fit the model from scratch and observe full-graph
embeddings after 30 separate and 100 joint epochs. Full runs continue through
200 epochs of triplet KL fine-tuning with weight 10. The observer records
vectors and centers under `torch.no_grad()`. Labels are read for evaluation
only after fitting. Compare three measurements at each stage.

- **Shared centers.** Assign each IGAE vector to its highest-probability
  center by the Student-t rule. The largest share is the fraction choosing
  the most popular center. At the independent boundary the network has no
  centers yet, so the diagnostic fits temporary ones on the fused vectors.
  The joint and final measurements use the model's initialized and learned
  centers, respectively. A 100% share concerns the winning center. The soft
  probabilities and vectors can still differ across nodes.
- **Separate clustering.** Fit K-means independently to each of AE, IGAE
  and fused vectors. Compare raw and row-normalized scores to isolate how
  vector lengths influence evaluation. Input normalization in the l1 and
  l2 variants happens before training and affects all stages.
- **Target.** Recompute the sharpened target on the full graph from each
  snapshot. Its argmax ACC measures how informative the resulting guidance
  would be. It can differ from the frozen target used in the last update.

### Reproduce the stage comparisons

Use the notebook controls or run the following from the repository root in
the locked environment. Use a single CPU thread for the paired runs. Earlier
DBLP diagnostics used four PyTorch threads, so compare variants within this
pilot. The two adjacency controls keep message passing and weighted feature
reconstruction active. Their weight overrides expire at the stage boundary.

```python
import torch
from pathlib import Path
from src.pretrain_diagnostics import log_stage_trial, run_stage_trial, stage_csv

torch.set_num_threads(1)
trials = []
for dataset, variant, seeds, full in [
    ("dblp", "baseline", range(3), True),
    ("dblp", "tanh", [0], True),
    ("dblp", "l2", range(3), True),
    ("dblp", "full_graph", [0], True),
    ("dblp", "independent_no_adj", [0], False),
    ("dblp", "joint_no_adj", [0], False),
    ("dblp", "l1", [0], False),
    ("acm", "baseline", [0], False),
]:
    for seed in seeds:
        trial = run_stage_trial(dataset, variant, seed, finetune=full)
        trials.append(trial)
        log_stage_trial(trial, mode="offline")
Path("results/dfcn_diagnostics/igae_stages.csv").write_text(stage_csv(trials))
```

### Findings from the stage comparisons

With seed 0, the DBLP graph encoder favored the same shared center for all
4,057 nodes at both pretraining boundaries. ACM showed the same pattern for
3,025 nodes. On ACM after joint training, separate K-means on IGAE reached
50.18% ACC. Raw and L2-normalized fused vectors reached 37.75% and 79.34%.
These measurements show that a single winning center can coexist with
useful information in the embeddings. We only tested pretraining on ACM.

| DBLP seed 0 | Mean IGAE norm after joint training | Largest IGAE share | Joint raw ACC | Final raw ACC |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.220 | 100.00% | 29.95% | 31.67% |
| No independent adjacency loss | 0.298 | 100.00% | 38.33% | — |
| No joint adjacency loss | 5.571 | 100.00% | 37.76% | — |
| Tanh | 0.301 | 100.00% | 47.70% | 33.74% |
| L1 inputs | 0.180 | 99.51% | 33.72% | — |
| L2 inputs | 0.192 | 100.00% | 54.10% | 60.54% |
| Full graph | 0.219 | 69.36% | 30.17% | 33.97% |

ACC in this table comes from K-means on raw fused vectors. A dash marks a
run that ended after joint training. Removing the joint adjacency term
increased the mean graph vector length by about 25 times without spreading
the winning assignments across centers. Full-graph training spread the
assignments, but also reduced optimizer steps per epoch from 16 to one.
Neither vector length nor center usage alone predicts final accuracy.

We selected input L2 normalization for two additional DBLP seeds after
inspecting seed 0. Each paired run used the same initialization seed,
minibatch schedule, reconstruction objective and KL weight. We divided
each nonzero input row by its Euclidean length before either encoder saw
it. We kept zero rows unchanged.

| DBLP seed | Baseline final ACC | L2 inputs final ACC |
| --- | ---: | ---: |
| 0 | 31.67% | 60.54% |
| 1 | 33.18% | 36.90% |
| 2 | 34.14% | 38.65% |
| Mean ± population SD | 33.00 ± 1.01% | 45.36 ± 10.75% |

After joint training, the IGAE vectors still favored a single center in
all six runs. Yet L2 inputs raised the mean accuracy of the sharpened
target from 30.88% to 48.77%. Final raw NMI, ARI and macro F1 increased
from 6.15%, 6.11% and 27.75% to 22.14%, 18.38% and 41.86%, respectively.
The size of the gain varied widely by seed. The baseline defaults remain
unchanged. These 12 exploratory trials (32 observed stages) are distinct
from the ten-seed paper comparison.

On raw inputs, independent K-means ACC on IGAE fell from 40.58% to 31.35%
during joint training while L2 readout of the fused vectors rose from
64.15% to 73.47%. It then fell to 36.84% after fine-tuning. The baseline
preserves information in vector directions up to the start of KL guidance.
A useful next control would vary center initialization alone, separately
from changing the geometry of all Student-t assignments as in variant C.
