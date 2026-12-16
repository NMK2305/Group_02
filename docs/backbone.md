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

The [two-view trainer](dcrn.md) uses this interface. Its
[DCRN module](../src/models/dcrn.py) wraps an initialized DFCN instance.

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

Averaging the two fused embeddings follows DCRN equation 9. The trainer
also averages the branch embeddings for the triplet KL loss, preserves
both fused views for correlation losses and decodes on the original
symmetrically normalized graph.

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

## Initialization and Student-t assignments

The [center study notebook](../notebooks/00_center_initialization.py) crosses
two decisions that the first pilot changed together. The primary outcome
is K-means accuracy on raw fused vectors after epoch 200. We also score
L2-normalized output rows from the same weights. All trials use the original
raw input features, ReLU graph layers and the triplet KL loss with weight 10.

| Trial | Input to initial K-means | Student-t comparison |
| --- | --- | --- |
| A | Raw fused vectors | Raw embeddings and centers |
| J | Row-normalized fused vectors | Raw embeddings and centers |
| K | Raw fused vectors | Unit embeddings and centers |
| C | Row-normalized fused vectors | Unit embeddings and centers |

For J and C, K-means returns the centroids of unit-length observations. The
centroids themselves need not have unit length. K and C normalize both
arguments inside the Student-t kernel, including the full-graph target
refresh and all three branches during training. Center parameters remain
trainable. The previous `unit_guidance` behavior is preserved when
`unit_init` is unspecified.

For each seed, A and K reuse the stored raw centers. J and C refit centers
on the same pretrained embeddings with the same K-means seed. Repeat with

```sh
OMP_NUM_THREADS=1 uv run --locked python -m scripts.diagnose_dfcn --center-study \
  --dataset dblp --seeds 0 1 2 --threads 1 --wandb offline \
  --csv results/dfcn_diagnostics/centers/repeat.csv
```

Add `--smoke` for one epoch per stage. Each JSON in
`results/dfcn_diagnostics/centers/{smoke,pilot}/dblp/seed-<n>/` includes
losses for every epoch and six snapshots for the full run. To keep earlier
local files, use a separate `--output` directory on repeat runs. The W&B
group is `dfcn-centers`. Offline run IDs in the CSV identify the local logs.
The raw and normalized metrics are stored as fractions.

At each snapshot we recompute the full-graph target from the current
weights. Target ACC uses the row winners and Hungarian matching after
training. Confidence is the mean of the largest probability in each target
row. The IGAE share is the fraction of graph vectors favoring the most
popular center. Center norm measures the underlying parameters before
any normalization in the kernel. The last snapshot has no gradient
measurement because no further update follows it.

### DBLP center study results

The [observation log](../results/summaries/dfcn_centers.csv) contains 72
snapshots from 12 CPU runs with one PyTorch thread each. Each seed (0–2)
used a single verified checkpoint across all four variants. The
[final summary](../results/summaries/dfcn_centers_summary.csv) gives means
and population standard deviations in percent for both K-means readouts.
All 12 W&B runs are offline.

| Trial | Initial target ACC | Epoch 200 raw ACC | Epoch 200 L2 ACC | Raw NMI | Raw ARI | Raw macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 30.96 | 32.69 ± 1.24 | 37.18 ± 1.11 | 5.93 | 5.93 | 27.06 |
| J | 73.00 | 48.39 ± 6.68 | 54.94 ± 5.64 | 25.32 | 20.67 | 45.83 |
| K | 45.10 | 40.23 ± 2.34 | 41.61 ± 3.51 | 10.43 | 9.49 | 36.35 |
| C | 74.43 | 44.58 ± 6.47 | 55.13 ± 8.42 | 22.41 | 17.37 | 39.37 |

With raw Student-t assignments, changing initialization alone (J minus A)
improved final raw ACC by 14.79, 24.65 and 7.64 percentage points in seed
order. The mean gain from unrounded results was 15.69 points. With unit
assignments the corresponding mean gain (C minus K) was 4.35 points,
including a decline on seed 0. The effects depend on each other. Three seeds
on one graph are too few to generalize this ranking.

The targets improved at first, then lost accuracy even as they grew more
confident. From epoch 5 to 200, J's mean target ACC fell from 77.04% to
53.64% while mean confidence rose from 35.18% to 49.83%. Over the same
interval J's L2 readout fell from 77.05% to 54.94% and C's fell from
77.29% to 55.13%. The intermediate measurements help locate the decline.
They cannot justify picking an epoch by its label score. A useful follow-up
would keep J fixed and compare a frozen initial target with periodic target
refreshes at equal update counts to test whether refreshed targets amplify
early errors.

## Target refresh frequency

The [target refresh notebook](../notebooks/00_target_refresh.py) tests
whether rebuilding the sharpened distribution too often reinforces early
errors. Each run starts from the same raw-feature checkpoint as variant J
for its seed. We fit K-means centers on normalized fused vectors, then use
ordinary Student-t assignments for the triplet KL loss. The optimizer,
minibatch order, raw features and final epoch stay fixed across schedules.

| Trial | Build a new target | Constructions including the first | Last construction after epoch |
| --- | --- | ---: | ---: |
| J1 | Every epoch | 200 | 199 |
| J2 | Every 5 epochs | 40 | 195 |
| J3 | Every 10 epochs | 20 | 190 |
| J4 | Every 25 epochs | 8 | 175 |
| J5 | Only at initialization | 1 | 0 |

J5 sets `target_interval=None`. Only the target is frozen. The cluster
centers, encoders, fusion and decoders continue to train. The primary
outcome is raw fused K-means ACC after 200 epochs. L2 readout is a
secondary evaluation on the same weights. To repeat the pilot, run

```sh
OMP_NUM_THREADS=1 uv run --locked python -m scripts.diagnose_dfcn --refresh-study \
  --dataset dblp --seeds 0 1 2 --threads 1 --wandb offline \
  --csv results/dfcn_diagnostics/refresh/repeat.csv
```

Add `--smoke` for one epoch per stage. This checks the pipeline because
the schedules all use the same first target. A full run saves per-epoch
losses and actual construction epochs in
`results/dfcn_diagnostics/refresh/pilot/dblp/seed-<n>/`. Set `--output`
to a new path to preserve the previous local JSON files. The
[observation log](../results/summaries/dfcn_refresh.csv) stores fractions
and offline W&B IDs for group `dfcn-refresh`. The
[summary](../results/summaries/dfcn_refresh_summary.csv) reports percentages
with population standard deviations across seeds.

### Reading the log

At epochs 0, 1, 5, 25 and 100, the observer inspects the full target that
will guide the next update. At epoch 200 it inspects the last target used.
The observer separately recomputes the distribution from the current model
without applying it to training. Ground truth enters only after training.

- `active_epoch` counts completed epochs when the active target was last built.
  `active_acc` and `active_confidence` describe that distribution.
- `target_acc` and `target_confidence` describe the recomputed target.
  Accuracy uses Hungarian matching. Confidence averages the largest
  probability in each node's row.
- `target_disagreement` is the fraction of nodes whose winning center differs
  between the two targets using the model's own center IDs. It measures
  change within one run. It does not measure accuracy.

### DBLP refresh study results

All 15 CPU runs used one PyTorch thread. Within each seed, we verified
matching checkpoint hashes and identical settings except for the target
interval. J1 reproduced the preceding J run's entire 200-epoch loss history
for every seed. All five schedules used identical first-epoch losses per seed.
The log contains 90 observations and 15 verified offline W&B run IDs.

| Trial | Raw ACC, seed 0 | Seed 1 | Seed 2 | Mean raw ACC ± SD | Mean L2 ACC ± SD | Raw NMI | Raw ARI | Raw macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| J1 | 45.87 | 57.53 | 41.75 | 48.39 ± 6.68 | 54.94 ± 5.64 | 25.32 | 20.67 | 45.83 |
| J2 | 58.52 | 62.26 | 55.26 | 58.68 ± 2.86 | 65.25 ± 0.84 | 34.87 | 30.35 | 56.04 |
| J3 | 57.90 | 76.98 | 57.73 | 64.20 ± 9.03 | 68.78 ± 5.94 | 37.91 | 36.34 | 61.72 |
| J4 | 58.29 | 77.42 | 74.83 | 70.18 ± 8.47 | 71.50 ± 6.74 | 38.82 | 40.84 | 69.87 |
| J5 | 39.61 | 41.61 | 31.67 | 37.63 ± 4.29 | 65.48 ± 6.99 | 10.42 | 6.42 | 34.92 |

All table entries are percentages at epoch 200. Relative to J1, J4 gained
12.42, 19.89 and 33.08 percentage points in raw ACC, averaging 21.80 points
from unrounded scores. Slower refreshes helped every seed, but freezing
the target hurt raw ACC on every seed. J5 still reached 65.48% with an L2
readout, so the evaluation remains sensitive to embedding lengths.

J4 and J5 shared the same training target through the first 25 epochs and
both reached 65.21% raw ACC there. At epoch 100 they reached 75.54% and
50.14%, respectively. Their divergence supports retaining periodic updates.
J4's drop from 75.54% to 70.18% by epoch 200 came mainly from seed 0,
which fell from 72.91% to 58.29%. The other two seeds lost less than one
point each. We retained the fixed endpoint to avoid selecting by labels.

This exploratory comparison used three previously inspected DBLP seeds.
The 25-epoch interval is a candidate for a fixed comparison against J1
on independent seeds and ACM. The results do not establish an optimal
interval, and the default training schedule remains unchanged.

## When to stop J4

The earlier DBLP results suggested that J4 could lose accuracy after epoch
100. Seeds 0–2 informed that hypothesis. We fixed the
[stopping rules](../configs/dfcn_stopping.json) before running the comparison
and evaluated seeds 3–9 separately. These are new initializations of the
same graph. The first three runs reproduced the earlier J4 checkpoint hashes
and all 200 epochs of losses exactly.

### How we chose epochs

We trained J4 once per seed through epoch 200, keeping its 25-epoch target
refresh interval. Each rule saw the same training history up to its own
stopping time. We saved fused embeddings every five epochs, then applied
the rules before using any labels for evaluation.

- The two fixed rules select epoch 100 or 200.
- Starting at epoch 50, the two loss rules track trailing 25-epoch means
  of reconstruction loss or total training loss. An improvement must exceed
  0.5% relative to the previous best. After 25 epochs without an improvement,
  each rule selects the embedding from its last qualifying epoch. It also
  uses that embedding if training reaches the cap. Both use training losses
  without a validation split.
- Starting at epoch 50, the stability rule compares each node's highest
  probability Student-t center with its center five epochs earlier. The
  learned center IDs persist across checks. Three consecutive checks must
  each have every center occupied and at most 0.5% of nodes changing IDs.
  Otherwise the rule runs up to epoch 200.

### DBLP results

The table reports K-means scores in percent across ten seeds, with population
standard deviations for raw ACC. We used 20 K-means initializations. Raw
fused embeddings are the primary evaluation. L2 ACC uses the same embeddings
after normalizing each row to unit length. Stop and selected are mean epochs
for the decision and the embedding evaluated, respectively.

| Rule | Stop | Selected | Raw ACC ± SD | Raw NMI | Raw ARI | Raw macro F1 | L2 ACC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 100 | 100 | 100 | 71.26 ± 5.00 | 39.25 | 41.71 | 70.47 | 72.42 |
| Fixed 200 | 200 | 200 | 64.55 ± 7.39 | 35.40 | 34.95 | 63.65 | 66.99 |
| Reconstruction loss | 75 | 50 | 68.33 ± 3.72 | 37.08 | 34.68 | 68.25 | 73.45 |
| Assignment stability | 121 | 121 | 67.82 ± 6.92 | 37.23 | 37.91 | 67.07 | 71.01 |
| Total loss | 75 | 50 | 68.33 ± 3.72 | 37.08 | 34.68 | 68.25 | 73.45 |

Epoch 100 beat epoch 200 on all four raw metrics for every seed. On seeds
3–9, raw ACC increased from 62.13 ± 5.27% to 69.43 ± 4.76%, a paired gain
of 7.30 percentage points. The gains ranged from 1.33 to 18.68 points.
The earlier three seeds reached 75.54% at epoch 100, so relying on them
alone would have overstated average performance.

Both moving losses rose between epochs 50 and 75 on every seed. Both rules
therefore selected the first eligible embedding each time. Their identical
scores reflect the same decision. They gave the highest mean L2 ACC, while
raw ACC peaked among the tested rules at fixed epoch 100. This reversal
makes the choice of embedding normalization important to report. Stability
triggered between epochs 95 and 170. For seed 8 it triggered at 170 with
57.83% raw ACC, down from 66.58% at epoch 100. Stable center assignments
can still disagree with the reference classes.

This is a DBLP backbone diagnostic. The shorter schedule changes the
200-epoch protocol, and the training defaults remain unchanged. All runs
completed 200 epochs, so the comparison measures no wall-clock savings.
A useful next check is to freeze both fixed schedules and compare them on ACM.

### Reproduce and audit

Run the [marimo notebook](../notebooks/00_early_stopping.py) in pilot mode
on CPU or use the following command from the repository root.

```bash
OMP_NUM_THREADS=1 uv run --locked python -m scripts.diagnose_stopping \
  --dataset dblp --seeds 0 1 2 3 4 5 6 7 8 9 --threads 1 --wandb offline
```

Results go to `results/dfcn_diagnostics/stopping/pilot/dblp/` by default.
Use `--output` to choose a separate root. The [summary](../results/summaries/dfcn_stopping_summary.csv)
separates all, prior and new seeds. The [50 selections](../results/summaries/dfcn_stopping.csv)
store unrounded metric fractions, checkpoint hashes and offline W&B IDs.
The [400 checks](../results/summaries/dfcn_stopping_checks.csv) contain
all inputs needed to replay the decisions per seed. We verified the exported
decisions and matched the scores to ten local W&B runs in group
`dfcn-stopping`, each with 200 history entries.

## Transfer of the DBLP schedules to ACM

We froze three endpoints after the DBLP experiments. J1 and J4 start
from the same pretrained checkpoint within each seed. Comparing them
at epoch 200 isolates the frequency of refreshing the clustering target.
Comparing J4 at epochs 100 and 200 isolates the effect of continuing the
same fit. This gives three outcomes per seed from two training runs.

We used ACM's 3,025 nodes, all 1,870 input attributes and three centers.
Seeds 0–9 each used a learning rate of 0.00005, batch size 256, 30 epochs
of independent training and 100 epochs of joint pretraining. Initial centers
came from K-means on normalized fused embeddings. Both fits used ordinary
Student-t assignments, a KL weight of 10 and 200 fine-tuning epochs.
Each run used one CPU thread. K-means used 20 initializations for each
evaluation. Labels entered scoring only after training.

J1 built 200 targets. J4 built four for the first 100 epochs and eight
overall. The observation at epoch 100 captures weights after 100 epochs
of updates. The logged active target there is the one for the upcoming
update, so its creation does not count toward the short schedule.

### Reproduce the comparison

Open the [ACM notebook](../notebooks/00_acm_transfer.py) in **saved** mode
for the committed results. **Smoke** checks the first epoch on one seed.
**Pilot** runs all ten pairs. To reproduce the CPU run from the repository
root and write a separate set of observations and summary files, run

```bash
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 uv run --locked python -m scripts.diagnose_dfcn \
  --dataset acm --refresh-study --variants J1 J4 --threads 1 \
  --seeds 0 1 2 3 4 5 6 7 8 9 --wandb offline \
  --output results/dfcn_diagnostics/repeat \
  --csv results/dfcn_diagnostics/repeat/dfcn_acm.csv
```

The [observations](../results/summaries/dfcn_acm.csv) give fractional scores
at epochs 0, 1, 5, 25, 100 and 200. The [summary](../results/summaries/dfcn_acm_summary.csv)
gives percentages and population standard deviations across seeds. Raw
K-means ACC is the primary outcome. The secondary L2 evaluation normalizes
each fused vector before K-means. For each metric, the signed gap subtracts
the DFCN mean in [DCRN Table 3](../paper/DCRN.pdf) from our mean. Absolute
relative error divides the absolute gap by the paper mean and multiplies by
100. Both use unrounded observations.

### ACM findings

The table compares the three planned endpoints on raw embeddings. Scores
are percentages. The last column uses the published DFCN ACC as the denominator.

| Schedule | ACC ± SD | NMI | ARI | Macro F1 | Relative ACC error |
| --- | ---: | ---: | ---: | ---: | ---: |
| J1 at 200 | 61.58 ± 4.31 | 39.85 | 36.21 | 58.63 | 32.25% |
| J4 at 200 | 63.43 ± 7.69 | 31.56 | 31.26 | 61.31 | 30.22% |
| J4 at 100 | 65.79 ± 8.92 | 34.07 | 34.62 | 64.48 | 27.63% |
| Published DFCN | 90.90 ± 0.20 | 69.40 | 74.90 | 90.80 | — |

**Refresh interval.** At epoch 200, J4 beat J1 on ACC for six seeds,
tied once and lost three times. Its mean gain from unrounded scores was
1.84 percentage points.
Mean NMI and ARI fell by 8.30 and 4.95 points respectively. Matching
individual nodes to classes improved on average, while agreement between
the two partitions weakened by these other measures.

**Training length.** Ending J4 at 100 raised mean raw ACC by 2.36 points
on ACM and 6.71 points on DBLP. Seven of ten ACM seeds improved, compared
with ten of ten on DBLP. Seed 6 gained 9.06 points while seed 1 lost 4.79.
With L2 evaluation only five ACM seeds improved and the mean gain shrank
to 0.56 points. The shorter schedule also had the largest raw ACC standard
deviation of the three endpoints. We kept the backbone defaults unchanged.

**Exploratory observation.** Figure 1 in the notebook shows J1 averaging
76.88 ± 3.53% raw ACC at epoch 25. All ten seeds had lower ACC at epoch
200, even as the mean confidence of the recomputed target rose from
44.64% to 56.93%. Increasing confidence alone would be a poor signal
for choosing an epoch here. We noticed this after inspecting labeled
scores, so epoch 25 needs an independent test before adoption.

**Remaining gap.** The best planned ACC was 25.11 points below the paper.
The refresh and stopping changes alone left a large discrepancy. With
256-node batches the optimizer sees only within-batch edges, while the
target comes from the full graph. A controlled follow-up could hold the
initial weights and target schedule fixed and compare this batching
choice with full-graph propagation. This experiment cannot isolate that
effect or the effects of input preprocessing and encoder widths.

All 20 offline W&B logs in group `dfcn-refresh` matched the 200 epochs
of losses, target construction times and six scored observations per
fit. Seeds 8 and 9 resumed from their saved pretrained checkpoints
after an interruption before either fine-tuning result had been saved.
