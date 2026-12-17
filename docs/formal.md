# DCRN-A formal experiments

## Run in Google Colab

1. Open one of the five numbered `.ipynb` files from [notebooks](../notebooks) in Colab. Upload the local **DCRN-Colab.zip** when the first cell requests it. The archive includes the code, seven pinned archives and saved tables. No repository credentials are needed.
2. Run **review** first. It reads a packaged snapshot. Select **smoke** for a one-epoch check per stage. Smoke outputs live under a separate directory and never enter paper comparisons.
3. Select **formal**, choose a dataset and an inclusive seed interval within 0–9. Use a GPU runtime for training. Leave Drive persistence enabled to save checkpoints, full JSON records, CSV exports and offline W&B logs across sessions. Reuse that location across studies. Use one writer per output root. Review mode always displays the packaged snapshot.
4. Repeat interrupted commands with the same device, PyTorch version and output root. An interrupted model starts again at its joint checkpoint. Completed models are validated and skipped. A changed environment needs a separate root. CPU and GPU results for one dataset cannot be pooled. Do not select the best-performing seeds.
5. Inspect `endpoints.csv`, each study CSV and `pairs.csv`. A missing reference or an incomplete ten-seed group has no calculated gap. The formal plan is 400 neural endpoints after reusing shared controls, plus 70 optional raw K-means fits. The large graphs require dense exact PPR and full reconstruction. A 19,793 × 19,793 float32 array alone needs 1.46 GiB. Avoid simultaneous large jobs. Running out of memory leaves that endpoint missing. No graph subsampling or reduced schedule is substituted.

### Terminal equivalent

Run from the repository root after preparing all datasets. Use a separate output path for each runtime. The following commands share initialization files and skip completed variants.

```sh
python -m src.data all --offline
out=runs/colab-cuda
python notebooks/01_main_experiments.py --study main --device cuda --output "$out"
python -m scripts.formal --study paper --device cuda --output "$out"
python -m scripts.formal --study dual --device cuda --output "$out"
python -m scripts.formal --study custom --device cuda --output "$out"
python -m scripts.formal --study wiki --device cuda --output "$out"
python -m scripts.attribute_control --output "$out"
python -m scripts.formal --summarize --output "$out"
python -m scripts.tracking_snapshot --output "$out"
```

Use `--datasets dblp --seeds 0` to restrict a neural study. The default CPU output is `results/formal`. Rebuild the local Colab package with `python -m scripts.package_colab` after refreshing the tables. Packaging preserves the exported snapshot even if new runs finish during the build. Keep the archive private because it includes the local benchmark copies. No API key, local account file, model weight or W&B binary is packaged. Only the curated CPU evidence and the code needed to repeat the experiments are included. W&B uses project `dcrn-reproduction` in offline mode. The `tracking_snapshot` command adds a local summary run containing all current tables. Its `tracking.json` receipt records the ID and CSV hashes. Set `--no-wandb` on the training command to disable per-model logging. No public project or submission is claimed.

## What is frozen

The source fingerprint is `0748aa88c69f3c90013a911b2b9f3f9afdaf20e5273ea572bd0132f50a23adf3`.
It covers every Python file under `src/` in path order, including the edits present at the freeze on top of `b5fa3db`. [The formal runner](../scripts/formal.py) checks it before training. Frozen means the architecture, objectives and evaluation rules are fixed across experiments. Weights are fitted separately for each graph and seed. Each comparison reloads identical initial weights and centers within a seed.

| Origin | Decision |
| --- | --- |
| [DCRN](../paper/DCRN.pdf), Algorithm 1 and parameter settings | 30 independent epochs, 100 joint epochs and 400 fine-tuning steps. Adam. λ = 10, γ = 1,000, K = class count. Dataset-specific learning rates and teleport probabilities are listed in the [training guide](dcrn.md). |
| [DFCN interpretation](dcrn.md) | 20 latent coordinates, node-specific branch weights, full attention, two sigmoid inner products for reconstruction. Mean squared errors with structure weight 0.1. KL uses a detached fused target against the mean of three assignment distributions, averaged over nodes. |
| Choices where the paper is ambiguous | Use the expanded forms of equations 5 and 8, a fixed seeded partition, cosine masking once on existing undirected edges, exact symmetric PPR and independent multiplicative feature noise each epoch. Compute symmetric JSD on row softmaxes of the mean fused embedding and its row-normalized propagation. |
| Training conventions | Pretrain at 0.001, with 256-row batches for AE alone. Full graph for all graph updates. DBLP uses full-SVD PCA-50. Others retain loader attributes, including L1 scaling on PUBMED. PUBMED has 44,324 edges, one below Table 2. Wiki uses DBLP's learning rate, raw Wiki features and 17 clusters. |
| Evaluation | Use clean inputs on the fixed graph views after update 400. K-means uses 20 starts, seed 0–9, raw embeddings. Assignments are scored once. ACC and macro F1 share Hungarian matching. NMI uses arithmetic normalization. ARI uses unaligned IDs. Population SD uses ddof 0. |
| Provenance | The team wrote and trained the primary path. The team's earlier view and ablation designs are credited in [DCRN notes](dcrn.md). The release-informed layer placement and branch coefficients are [supplementary](dcrn-placement.md). Neither is active in A. No author-code reproduction scores are available here. |

The [reference table](../configs/paper_scores.csv) stores published percentages. Table 3 lists ACM NMI as 71.56 ± 0.61, Table 4 as 71.56 ± 0.52. Figure 5 provides no exact table for the two single-term variants. Blank values for those variants, random masking and Wiki are intentional. The signed gap is measured minus published. Relative error is 100 times the absolute gap divided by the absolute reference mean. Score files retain unrounded fractions per seed.

## First frozen runs

All rows below use seed 0 and the full 30/100/400 schedule. They are paired observations where a control exists. The [per-seed table](../results/formal/endpoints.csv) gives unrounded scores and hashes. See [main](../results/formal/main.csv), [custom](../results/formal/custom.csv) and [Wiki](../results/formal/wiki.csv) for current coverage.

| Dataset | Model | ACC (%) | NMI (%) | ARI (%) | Macro F1 (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| DBLP | DFCN | 76.44 | 44.93 | 48.02 | 76.06 |
| DBLP | DCRN-A | 68.08 | 35.12 | 31.54 | 68.28 |
| DBLP | Random-10 | 69.21 | 36.32 | 33.55 | 69.31 |
| ACM | DCRN-A | 84.56 | 55.84 | 59.96 | 84.66 |
| Wiki | DCRN-A | 45.11 | 42.40 | 18.80 | 36.47 |

The DBLP baseline and A shared a checkpoint. A scored 8.36 points below DFCN. This comparison changes both the input views and losses. Changing only the masking rule increased ACC by 1.13 points on this seed. The result is insufficient to rank the methods across seeds. On Wiki the same-seed raw K-means ACC was 27.11%, giving a difference of 18.00 points.

Rebuilding the ACM initialization gave identical pretraining histories and network parameters to the previous seed-0 pilot, except for the K-means centers, whose largest absolute coordinate difference was 1.49 × 10⁻⁸. Initial logged losses were identical. Small differences appeared by update 2 and final ACC was 84.56% versus 84.89% previously. The source revision also differs, so this comparison cannot attribute the divergence to centers alone. This is why each within-seed ablation reuses one verified checkpoint.

## Where the DBLP gap appears

The [earlier ten pairs](../results/formal/dblp_gap.csv) have a distinct source fingerprint. Their source matches the tree at `b5fa3db`. They are historical evidence and never enter the new seed counts. On seed 0 the frozen source reproduced all four scores and every loss value from the previous 400 steps exactly, including 68.08% ACC, using the same joint checkpoint. This checks one replay only. The earlier [validation](dcrn-gamma.md) included seed 3 used during development, so the other nine seeds are the main robustness check.

| ACC (%) | Published Table 4 | Earlier implementation | Difference (pp) |
| --- | ---: | ---: | ---: |
| Dual correlation without propagation (B) | 79.63 | 73.17 | −6.46 |
| Full model (A) | 79.66 | 67.19 | −12.47 |
| Effect of adding propagation (A − B) | +0.03 | −5.98 | −6.01 |

The 12.47-point shortfall separates arithmetically into a 6.46-point deficit before propagation and a 6.01-point difference in propagation effects. This decomposition does not identify why the authors obtained different scores. Removing propagation won all ten pairs, with a 6.05-point gain excluding seed 3. The corresponding three-seed ACM gain was 0.26 points.

The [loss audit](../scripts/dblp_gap.py) checks each weighted objective and matching initial losses. At the final noisy pre-update step, A lowered raw JSD from 0.001558 to 0.000322 on average. Reconstruction, KL and feature-correlation losses were higher in A on every seed. The sample term fell in seven of ten pairs. These measurements suggest competing objectives. They cannot establish that JSD dominates optimization, that the model collapsed, or that the paper used the same reductions. The [gradient probes](dcrn-gamma.md) and [placement controls](dcrn-placement.md) give additional context. Pretraining, preprocessing, normalization and decoder choices remain plausible sources of the residual. No best checkpoint or release-specific alternative replaces A.

## What the edge ablation measures

[Ten seed-specific masks per graph and rule](../results/formal/edge_audit.csv) were constructed from verified clean joint checkpoints before fine-tuning. The [audit](../scripts/edge_audit.py) used labels only to describe the removed edges after selection.

| Graph | Rule | Removed | Mean newly isolated nodes | Same-class share of removed edges |
| --- | --- | ---: | ---: | ---: |
| DBLP | Similarity | 353 | 60.3 | 52.69% |
| DBLP | Random | 353 | 114.5 | 80.34% |
| ACM | Similarity | 1,313 | 62.1 | 72.03% |
| ACM | Random | 1,313 | 36.0 | 82.33% |

DBLP already had 1,466 isolates and ACM had 561. Similarity removed a smaller proportion of same-class links on both graphs, yet its effect on isolation reversed. This is a structural diagnostic. The clustering endpoint is the within-seed ACC change for random minus similarity after 400 updates. The ZIP includes the 20 prior DBLP histories to replay the loss audit with `python -m scripts.dblp_gap`. Rebuilding the structural audit requires the original local joint checkpoints under `results/dfcn_diagnostics`. The Colab notebooks can rerun the neural comparisons from scratch without those development files.

## Local notebook review

Local Jupyter review also requires pandas, matplotlib and ipykernel. Use a kernel based on the project Python 3.11 environment to avoid mixing incompatible numerical libraries.
