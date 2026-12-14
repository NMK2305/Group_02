# DFCN experiment review

**Recommendation.** Keep the published-method reproduction separate from the
new clustering variant. For a stronger starting point, freeze the joint
checkpoint and combine two graph-smoothed representations, the learned
attribute vectors and a PCA projection of the input features. This gives
75.87% ACC on DBLP, 85.87% on ACM and 64.85% on CITE. Graph-smoothed
PCA alone wins on ACM and CITE. Keep that cheap baseline in every future
comparison to measure what the learned encoder contributes.

The [input preprocessing study](backbone-preprocessing.md) moves PCA
before both encoders. For a trained J4 backbone on ACM, the simpler
zero-hop PCA input reached 88.57% ACC. The original inputs worked
better for J4 on DBLP.

## What changed

The [readout](../src/readout.py) changes the vectors passed to K-means.
It leaves the architecture, saved parameters, optimization defaults and
two-view interface intact. The main candidate, `ae_pca`, uses the attribute
encoder learned during DFCN pretraining. It bypasses the learned fusion and
IGAE at readout and skips KL fine-tuning. The `fused_pca` control retains
both encoders and learned fusion. Neither variant reproduces DFCN or DCRN.

1. Start with the same raw-feature checkpoint used by the earlier diagnostics.
   Use the full graph in loader order. Form the row-normalized graph
   P = D⁻¹(A + I) separately from DFCN's symmetric normalization.
2. L2-normalize the rows of the 20-dimensional AE output. Apply P twice,
   subtract each column mean and L2-normalize each row again.
3. L2-normalize raw input rows, apply P twice and fit centered PCA with 20
   components on this graph. L2-normalize these projected rows. Both
   propagation steps use sparse matrix products, without constructing P².
4. Concatenate the two blocks, giving 40 features and equal weight to
   nonzero unit vectors. Run seeded K-means with 20 initializations and
   the registry cluster count. Labels enter only in scoring.

The readout is transductive. Its means and PCA use all nodes in the graph.
During development I compared branches, centering, propagation depths,
smoothing before encoding, PCA placement and whitening on DBLP and ACM
seeds 0–2. I selected the two-step AE and PCA combination after seeing
those scores. I then fixed the transformation for seeds 3–9 and CITE.
Seeds 3–9 test sensitivity to training randomness on familiar graphs.
CITE tests transfer to another graph.

## Results on the same initializations

Entries are percentages over seeds 0–9, with population standard deviations.
The baseline is J4 at epoch 100, the strongest planned raw ACC endpoint
common to the two prior ten-seed comparisons. J4 initializes centers on
unit vectors and refreshes the target every 25 epochs. Each pair shares
the same checkpoint SHA-256. Differences use unrounded per-seed scores.

| Graph and method | ACC ± SD | NMI | ARI | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| DBLP · J4 at 100, raw | 71.26 ± 5.00 | 39.25 | 41.71 | 70.47 |
| DBLP · AE + PCA | **75.87 ± 1.07** | 43.62 | 46.52 | 75.61 |
| DBLP · published DFCN | 76.00 ± 0.80 | 43.70 | 47.00 | 75.70 |
| ACM · J4 at 100, raw | 65.79 ± 8.92 | 34.07 | 34.62 | 64.48 |
| ACM · AE + PCA | **85.87 ± 1.36** | 58.55 | 63.35 | 85.71 |
| ACM · graph PCA alone | 88.72 ± 0.05 | 64.26 | 69.65 | 88.73 |
| ACM · published DFCN | 90.90 ± 0.20 | 69.40 | 74.90 | 90.80 |

Published values come from [DCRN Table 3](../paper/DCRN.pdf). The AE + PCA
ACC gaps are −0.13 and −5.03 points. Similar scores do not establish that
the published training method was reproduced.

| AE + PCA against J4 at 100 | DBLP | ACM |
| --- | ---: | ---: |
| Mean ACC gain, percentage points | +4.60 | +20.08 |
| Seeds with higher ACC | 8/10 | 10/10 |
| Lowest to highest paired ACC change | −1.06 to +14.17 | +2.41 to +34.84 |
| Mean gain against L2-normalized J4 | +3.45 | +20.45 |
| Seeds 3–9 only, J4 raw → AE + PCA | 69.43 → 75.54 | 64.49 → 85.97 |
| Seeds 3–9 with higher ACC | 6/7 | 7/7 |

The comparison changes the endpoint, graph propagation, feature width and
representation. It cannot attribute the whole gain to one of them.
Within each seed the following controls use the same frozen checkpoint.
Graph PCA uses only the input graph and attributes.

| Frozen readout · mean ACC ± SD | DBLP | ACM | CITE |
| --- | ---: | ---: | ---: |
| Raw fused vectors | 33.45 ± 3.19 | 40.83 ± 2.76 | 37.36 ± 3.48 |
| L2 fused vectors | 71.76 ± 2.76 | 62.96 ± 8.06 | 56.75 ± 4.64 |
| L2 AE vectors | 64.26 ± 3.32 | 62.06 ± 7.32 | 45.94 ± 3.96 |
| Smoothed, centered fused vectors | 71.98 ± 4.36 | 75.23 ± 8.10 | 60.11 ± 3.13 |
| Smoothed, centered AE vectors | 74.84 ± 2.62 | 81.26 ± 2.24 | 59.28 ± 3.51 |
| Graph PCA alone | 71.60 ± 0.31 | **88.72 ± 0.05** | **66.05 ± 0.09** |
| Smoothed fused vectors + graph PCA | 73.40 ± 3.58 | 85.91 ± 1.06 | 65.16 ± 1.24 |
| Smoothed AE vectors + graph PCA | **75.87 ± 1.07** | 85.87 ± 1.36 | 64.85 ± 0.83 |

The [DBLP and ACM summary](../results/summaries/dfcn_readout_summary.csv)
and [CITE summary](../results/summaries/dfcn_readout_cite_summary.csv)
include NMI, ARI and macro F1. Check the [DBLP and ACM observations](../results/summaries/dfcn_readout.csv)
and [CITE observations](../results/summaries/dfcn_readout_cite.csv)
for seed-level scores. All 240 rows matched the graph and checkpoint hashes
for their seed. Repeating the DBLP and ACM evaluation reproduced all 160
rows exactly on this machine.

**Transfer to CITE.** AE + PCA improved over L2 fused vectors by 8.09
points and won on all ten seeds, as it did on DBLP and ACM. It reached
39.35% NMI, 39.36% ARI and 61.38% macro F1. Its ACC was 4.65 points
below published DFCN (69.50%). There is no matched CITE J4 run here.

**Contribution of the AE.** Adding AE to graph PCA gained 4.27 points on
DBLP (10/10 seeds) but lost 2.85 points on ACM (1/10 wins) and 1.20
points on CITE (2/10 wins). Equal weighting does not transfer uniformly.
The [consistency experiment](#ae-consistency-during-fine-tuning) tests
whether retaining the learned AE directions during training helps the
original fused output without PCA.

## Earlier experiments

I regenerated the 11 historical CSVs from the 81 local pilot records.
All 875 data rows matched after ignoring row order. These include summary
rows, repeated observations and 400 stopping checks. The studies share
checkpoints and some identical trajectories, so the 81 records cannot be
pooled as independent trials. The [backbone guide](backbone.md) gives
the detailed schedules and the original tables.

| Study | Records | Main result |
| --- | ---: | --- |
| [DBLP pilot](../results/summaries/dfcn_dblp_pilot.csv) | 12 | Across three seeds, standard fine-tuning ended at 32.69% raw and 37.19% L2 ACC. Continuing reconstruction without KL gave 36.49% and 74.76%. The six other single-seed runs varied guidance, loss scaling, target timing and graph context. |
| [Pretraining stages](../results/summaries/igae_stages.csv) | 12 | DBLP baseline L2 ACC rose to 73.47% after joint training and fell to 36.84% after KL. L2 inputs improved final raw ACC from 33.00% to 45.36% with a 10.75-point SD. Tanh, adjacency loss changes, L1 inputs and full-graph training were single-seed checks. |
| [Center initialization](../results/summaries/dfcn_centers_summary.csv) | 12 | DBLP raw ACC was 32.69% for A, 48.39% for unit initialization alone (J), 40.23% for normalized assignments alone (K) and 44.58% for both (C). J began with 73.00% target ACC. |
| [Target refresh](../results/summaries/dfcn_refresh_summary.csv) | 15 | DBLP raw ACC at epoch 200 was 48.39%, 58.68%, 64.20%, 70.18% and 37.63% for intervals 1, 5, 10, 25 and frozen. The frozen target still gave 65.48% L2 ACC. |
| [Stopping rules](../results/summaries/dfcn_stopping_summary.csv) | 10 | Ten DBLP J4 trajectories gave 71.26% at epoch 100 and 64.55% at 200. Both loss rules picked epoch 50, giving 68.33% raw and 73.45% L2. Assignment stability gave 67.82% raw. |
| [ACM transfer](../results/summaries/dfcn_acm_summary.csv) | 20 | J1 and J4 ended at 61.58% and 63.43% raw ACC. J4 at 100 reached 65.79%. An exploratory J1 snapshot at 25 reached 76.88%. All ten J1 seeds scored lower at 200 despite higher mean target confidence. |

Additional local evidence outside the six tables above includes the following.

- The [initial DBLP checks](backbone.md#preliminary-checks) gave 31.08–34.36%
  raw ACC at seed 0 across full or batched training and two loss scalings.
- An earlier eight-record pretraining pass under `stages/pilot` gave
  30.99% raw and 73.53% L2 mean DBLP joint ACC for three baseline seeds.
  Five single-seed perturbations overlap the later paired stage study.
- The local `audit-9f5e231` directory contains four training replays and
  three diagnostic files. Only about 204 of 3,528 edges survived an average
  first partition on seeds 0–2. Global and minibatch target winners differed
  on 52.91% of nodes. Building targets from those same batches changed raw
  ACC from 32.69% to 34.45% and L2 ACC from 37.19% to 33.41%. Separately,
  rescaling graph embeddings to match the fused mean norm left 99.88% of
  nodes choosing one center. The fused norm correlated with feature count
  at 0.83 on average. These are diagnostics, not causal estimates.
- I excluded 17 one-epoch smoke records from performance comparisons.
  The earlier local files are Git-ignored. No earlier backbone performance
  tables were present for CITE, AMAP, PUBMED, CORAFULL or Wiki.

## Repeat the readout experiment

Use the [runner](../scripts/diagnose_readout.py) with the local archives
available. These commands write separate results under the ignored
diagnostics directory. Missing checkpoints trigger pretraining. The
[plan](../configs/dfcn_diagnostics.json) uses 30 independent epochs,
100 joint epochs, batches of 256 and learning rates of 0.0001 for DBLP
and CITE and 0.00005 for ACM. CITE's rate is provisional. Runs used one
CPU thread, Python 3.11.14, PyTorch 2.15.0 and scikit-learn 1.9.1.

```sh
uv run --locked python -m src.data dblp acm cite --offline
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked python -m scripts.diagnose_readout --datasets dblp acm
uv run --locked python -m scripts.diagnose_readout --datasets cite \
  --csv results/dfcn_diagnostics/dfcn_readout_cite.csv
```

For a quick check append `--seeds 0`. Each per-seed file stores fractional
scores, projection width and graph and checkpoint hashes. The summary files
give percentages. The runner validates paired checkpoints and seed coverage.
Local readout runs do not publish to W&B.

To use just the candidate after pretraining, the AE forward pass suffices.
The comparison runner also computes full fusion to score every control.

```python
import torch
from src.diagnostics import prepare_diagnostics
from src.evaluate import evaluate_embeddings
from src.readout import graph_readouts
from src.train import load_pretrained

seed = 0
torch.set_num_threads(1)
graph, config, path, _ = prepare_diagnostics("dblp", seed, offline=True)
model = load_pretrained(path)
with torch.no_grad():
    ae = model.ae.encoder(torch.from_numpy(graph.features.toarray()))
z = graph_readouts(graph.features, graph.adjacency, ae, seed=seed)["ae_pca"]
scores = evaluate_embeddings(z, graph.labels, graph.spec.classes, seed, n_init=config.n_init)
```

## AE consistency during fine-tuning

**Question.** Does keeping each attribute vector close to its direction
after joint pretraining improve the original 20-dimensional fused embedding?
The experiment compares two fresh fits of the same checkpoint on seeds
0–9. DBLP and ACM motivated the change. AMAP tests transfer. Neither fit
uses PCA, extra features or the smoothed readout.

**Loss.** At the start of fine-tuning, cache the row-normalized output of
the pretrained AE encoder for every node, with gradients disabled. For
each minibatch, index that cache by the original node IDs. For current
AE vectors `z` and the corresponding cached rows `r`, the penalty is

```text
L_consistency = 0.5 × sum_i ||normalize(z_i) − r_i||²
L_total = L_reconstruction + 10 × L_KL + λ × L_consistency
```

For nonzero vectors each summand including the half factor equals one
minus cosine similarity. The cache remains fixed when J4 refreshes its
clustering target. The [loss](../src/losses/clustering.py) uses the same
node reduction as KL. All reported fits use sums. Final AE drift is the
mean penalty per node on the full graph after the last update. It measures
how much the AE encoder moved, independently of how well the fused vectors
cluster. The training history stores the unweighted minibatch penalty
under `ae_consistency` when enabled.

**Fixed comparison.** Before scoring, we chose λ = 1 for the experiment
and λ = 0 for the control. These settings give the new term one tenth
the coefficient of KL. Their gradient magnitudes can still differ.
The two fits differ only in the consistency coefficient.
Both reload the same raw-feature checkpoint, initialize centers on L2
fused vectors and use ordinary Student-t assignments, Adam, 256-node
batches in the same order and target refreshes before epochs 1, 26, 51
and 76. The [dataset plan](../configs/dfcn_diagnostics.json) specifies
learning rates of 0.0001 on DBLP, 0.00005 on ACM and 0.001 on AMAP.
The AMAP rate was provisional and remained fixed.

Both runs stop at 100 epochs. After both fits, K-means uses 20 starts
with the training seed. Primary ACC uses raw fused vectors. The secondary
evaluation L2-normalizes rows. We also compare NMI, ARI and macro F1.
Ten seeds measure variability on a fixed graph.

### Results and decision

**Keep the penalty off by default.** The AE directions moved less in all
30 pairs. Mean drift fell by 69% on DBLP, 87% on ACM and 89% on AMAP.
Even so, all four mean raw clustering metrics declined on every graph.
Preserving AE directions alone did not improve the primary endpoint.

| Graph | J4 raw ACC | With consistency | Change (pp) | Wins | Mean AE drift, J4 → consistency |
| --- | ---: | ---: | ---: | ---: | ---: |
| DBLP | 71.24 ± 5.00 | 67.95 ± 6.11 | −3.29 | 1/10 | 0.418 → 0.129 |
| ACM | 65.79 ± 8.92 | 62.71 ± 9.19 | −3.07 | 2/10 | 0.345 → 0.044 |
| AMAP | 40.94 ± 2.62 | 39.45 ± 4.45 | −1.48 | 4/10 | 0.947 → 0.102 |

**L2 readout.** With the same trained weights, row normalization changed the
conclusion on ACM and AMAP. Consistency improved all four mean L2 metrics
on both graphs. On DBLP the four means still fell. This comparison supports
testing direction-based clustering on additional graphs. It gives no
single setting that improves every dataset.

| Graph | J4 L2 ACC | With consistency | Change (pp) | Wins | NMI Δ | ARI Δ | Macro F1 Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DBLP | 72.42 ± 3.76 | 68.67 ± 5.39 | −3.75 | 2/10 | −3.22 | −5.87 | −4.19 |
| ACM | 65.41 ± 8.22 | 70.08 ± 5.93 | +4.66 | 9/10 | +4.05 | +4.14 | +5.86 |
| AMAP | 46.91 ± 6.72 | 50.04 ± 4.33 | +3.13 | 7/10 | +3.42 | +5.49 | +3.15 |

The [60 observations](../results/summaries/dfcn_consistency.csv) include
graph and checkpoint hashes. The [summary](../results/summaries/dfcn_consistency_summary.csv)
reports percentages with population standard deviations. Gains are paired
differences in percentage points computed before rounding. Wins count
strict improvements over J4.

**AMAP stability.** In seed 9 with consistency, epoch-mean reconstruction
loss spiked to 12,030.83 at epoch 75 and finished at 3.38. The tables
retain that seed. Excluding its pair as a sensitivity check gave −1.54
points raw and +4.63 points L2. AMAP's L2 gains ranged from −12.21 to
+15.96 points across seeds. Even the improved L2 mean was 26.84 points
below the published DFCN ACC of 76.88% in [Table 3](../paper/DCRN.pdf).

**Reproducibility.** The ACM controls matched the earlier first 100 epochs
of losses and both sets of endpoint scores for every seed. DBLP controls
averaged 0.02 points below the earlier raw ACC, with a maximum absolute
difference of 0.10 points per seed. Replaying DBLP seed 0 for one epoch
matched the earlier losses with `VECLIB_MAXIMUM_THREADS` unset and the
new losses with it set to 1. We used 1 for both arms of every fresh pair.
We checked all checkpoint digests and recomputed the total objective from
the logged terms across 6,000 fine-tuning epochs.

### Repeat the consistency experiment

```sh
uv run --locked python -m src.data dblp acm amap --offline
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked python -m scripts.diagnose_consistency \
  --output results/dfcn_diagnostics/consistency-repeat
```

The [runner](../scripts/diagnose_consistency.py) creates missing pretrained
checkpoints and saves both fits in one JSON per dataset and seed. It uses
one PyTorch CPU thread per process. Use `--datasets dblp --seeds 0` for
one pair, or `--summarize-only` to rebuild the CSVs from local JSON.
The code checks the paired configurations, refresh times, epoch counts,
objective decomposition and seed coverage. The default consistency weight remains zero. To set up the experimental
schedule for DBLP using the training API, use

```python
from src.train import TrainConfig

config = TrainConfig(
    lr=1e-4, batch_size=256, finetune_epochs=100, target_interval=25,
    unit_init=True, unit_guidance=False, ae_consistency_weight=1.0,
)
```
