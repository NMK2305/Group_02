# Reproducing deep graph clustering with DCRN

Upload [Reproduce the report](notebooks/00_reproduce_report.ipynb) to [Google Colab](https://colab.research.google.com/) and choose **Runtime → Run all**.
The default review uses saved observations and requires no tracking account, graph download or GPU.
Share the updated notebook links with your instructor. The report notebook works independently.
Each study notebook can also train in a new Colab runtime without uploading project files.
Use Python 3.11 or later with SciPy for the two Wiki tests. A local Jupyter environment can be prepared with
`python -m pip install jupyterlab scipy` followed by `python -m jupyterlab`.

The notebook writes **46 recalculated CSV files** to `recomputed_tables.zip` in the output folder printed by the export cell.
Open `main.csv` and `wiki.csv` for the two endpoint tables, then `report/` for nine other report tables.
The files ending in `-metrics.csv` preserve unrounded values. The `analysis/` folder contains ranks, paired differences,
checks on the numerical claims in the text and dataset dimensions.

**Wiki evidence.** The ten paired neural results and ten K-means controls support the external metrics and paired tests.
The original accuracy chart and cluster geometry summary are [report exhibits](results/report/README.md).
Their underlying per-seed histories and embeddings were unavailable. The notebook displays the exhibits separately.
Training Wiki again produces a new curve and new measurements.

## Choose a study

| Notebook | What it reproduces | Optional training |
| --- | --- | --- |
| [Main comparison](notebooks/01_main_clustering_comparison.ipynb) | K-means, DFCN and DCRN-A on six graphs, 180 results | Matched initialization per graph and seed |
| [AMAP](notebooks/02_amap_pretraining_and_fusion.ipynb) | Encoder branches, norm matching and 70 intervention runs | Seven configurations, with pilot and full schedules |
| [Controlled ablations](notebooks/03_correlation_propagation_and_edge_ablations.ipynb) | Propagation, correlation, view-specific losses, epoch selection and edge controls | Separate pretraining per study and graph |
| [All baselines](notebooks/04_full_baseline_comparison.ipynb) | 14 methods × 6 graphs × 10 seeds, including the main comparison | Eleven additional outputs with resumable training |
| [Wiki](notebooks/05_wiki_transfer.ipynb) | External scores and paired tests on a seventh graph | Saves the learning curve and three geometry scores |
| [Kaggle](notebooks/kaggle/main_and_wiki_comparisons.ipynb) | Main and Wiki comparisons | One selected graph or the complete study |

Use [the measurement guide](results/report/README.md) to trace each result to its per-seed CSV.
The main comparison and ablations have **different training protocols**. For example, on AMAP the main DCRN-A
accuracy is 39.30%, the separate intervention control is 39.09% and the shared-pretraining ablation reaches 46.93%.
Retain these as distinct estimates. The [training guide](docs/formal.md), [AMAP protocol](docs/amap-gap.md)
and [baseline methods](docs/table3.md) describe the differences.

## Train from scratch

1. In Colab, open a study notebook and leave `package = None`. Training needs Internet access. For local execution, install the project dependencies below.
2. Set `mode = "smoke"` and run all cells. This tests the pipeline on one seed. Its short schedule cannot estimate reported performance.
3. Select a GPU for the long schedules. Use `formal` for the complete experiments or `full` for AMAP. Save the training directory on persistent storage. Start large graphs one at a time. Fresh results depend on hardware and numerical libraries.
4. Review the separately labeled training outputs. The archived tables remain available for comparison. The optional training cells disable tracking uploads.

In a fresh runtime the notebook retrieves the shared model, configuration and evaluation code from
[a fixed GitHub revision](https://github.com/eiwik1402/clustering/tree/438a84fda3ecd35f64cd8ab39211aee3c638d4d2).
It checks every selected file against its SHA-256 digest. Each notebook includes the extra training modules needed
for that experiment. You can inspect their text in `inputs["training"]["extensions"]`.
The data loader downloads and verifies the selected graph archives. AMAP training also downloads the public weights.

The optional offline ZIP includes the seven checksum-verified datasets and the [public AMAP checkpoint](https://github.com/yueliu1999/DCRN/tree/189f6f3/model_pretrain).
Source-only installations download inputs as needed. No original run directories or private checkpoints are required for review.

## Source paper

Yue Liu et al. [Deep Graph Clustering via Dual Correlation Reduction](paper/DCRN.pdf).
*Proceedings of the AAAI Conference on Artificial Intelligence*, 36(7), 7603–7611, 2022.
The backbone follows [DFCN](https://arxiv.org/abs/2012.09600). The [authors' implementation](https://github.com/yueliu1999/DCRN)
provides an independent comparison for epoch selection.

## Setup

From the repository root, use [uv](https://docs.astral.sh/uv/) with the
Python 3.11 version selected by `.python-version`.

```sh
uv sync --locked
uv run --locked python -c "import networkx, numpy, scipy, sklearn, torch, wandb; print('Imports OK')"
```

Alternatively, use pip in a fresh Python 3.11 virtual environment.

```sh
python -m pip install -r requirements.txt
```

After changing dependencies, update the lockfile and regenerate the pip export.

```sh
uv lock
uv export --locked --no-hashes --no-emit-project -o requirements.txt
```

## Prepare the datasets

Run these commands from the repository root. No W&B account is needed for data preparation.

```sh
uv run --locked python -m src.data dblp acm
uv run --locked python -m src.data all
uv run --locked python -m src.data all --offline
```

The first run downloads missing archives to `data/raw/` (about 34 MiB for all
seven). Every load checks the archive SHA-256 against the
[dataset registry](configs/datasets.json). The registry records the source URL,
filename, complete digest, format and expected counts. The digest identifies
the exact release used here. Keep the archives for offline runs.

The loader verifies dimensions, feature values, label coverage, symmetry and
edge counts. It caches validated sparse arrays under `data/processed/`, keyed
by archive digest and preprocessing version. Dense NPY members are read in
blocks. The pipeline never needs a dense in-memory adjacency for the full graph.

- `--root PATH` places both directories under a different data root.
- `--offline` requires the local archives and disables downloads.
- `--refresh` rebuilds processed files from verified archives.
- `--strict-paper` exits with a failure for differences from Table 2, including
  the known PUBMED discrepancy. Wiki has no Table 2 entry.

If a download fails its checksum, compare its source with the registered URL.
Move a damaged local archive aside and retry. A Google Drive quota page or a
changed upstream release can also cause a mismatch.

### Verified dataset versions

Edge counts use unique, undirected node pairs with self-loops excluded.
The version column gives the first 12 hex digits of each archive SHA-256.

| Dataset | Nodes | Features | Edges | Table 2 edges | Classes | Source | Version |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| DBLP | 4,057 | 334 | 3,528 | 3,528 | 4 | [ADGC][adgc] | `5aef3f949f34` |
| CITE | 3,327 | 3,703 | 4,552 | 4,552 | 6 | [ADGC][adgc] | `78d004ef05ee` |
| ACM | 3,025 | 1,870 | 13,128 | 13,128 | 3 | [ADGC][adgc] | `48cb431fe676` |
| AMAP | 7,650 | 745 | 119,081 | 119,081 | 8 | [ADGC][adgc] | `19e19dee550b` |
| PUBMED | 19,717 | 500 | 44,324 | 44,325 | 3 | [GNN benchmark][pubmed] | `94c7448837e3` |
| CORAFULL | 19,793 | 8,710 | 63,421 | 63,421 | 70 | [ADGC][adgc] | `01b04febc3f1` |
| Wiki | 2,405 | 4,973 | 11,596 | — | 17 | [Wiki attributed graph][wiki] | `73c80942e498` |

[adgc]: https://github.com/yueliu1999/Awesome-Deep-Graph-Clustering/tree/main/dataset
[pubmed]: https://github.com/shchur/gnn-benchmark/blob/master/data/npz/pubmed.npz
[wiki]: https://drive.google.com/file/d/1EPhlbziZTQv19OsTrKrAJwsElbVPEbiV/view

**PUBMED** — The ADGC archive yielded 50,699 unique non-loop pairs after
symmetrizing its weighted adjacency. The sparse GNN benchmark and the
[original LINQS citation data](https://linqs-data.soe.ucsc.edu/public/Pubmed-Diabetes.tgz)
both yielded 44,324. We preserve these edges and emit a warning for the one-edge
difference from the paper. The GNN benchmark labels match the ADGC row order.
L1 normalization of the feature rows matches the ADGC values within `1e-6`.

**Wiki** — The sparse attributed graph archive stores explicit node IDs and
one-based labels. The loader aligns labels by ID and converts classes to 0–16.
The sparse and ADGC archives both yield 11,596 unique undirected pairs under
our counting rule. The ADGC catalog lists 8,261. Wiki is an additional dataset.

### Notebook API

```python
from src.data import load_dataset, normalize_adjacency, preprocess_features

graph = load_dataset("dblp")  # Download if missing, then validate and cache.
x = graph.features
a = graph.adjacency
a_row = normalize_adjacency(a)
a_sym = normalize_adjacency(a, mode="symmetric")
y_eval = graph.labels  # Evaluation only
```

Features and adjacency are SciPy CSR matrices with float32 values. Node order
and isolated nodes are preserved. Positive links in either direction become
one binary edge. The stored adjacency has no self-loops. Normalization adds
one loop per node before computing the degree matrix D. Use row normalization
`D⁻¹(A + I)` for DCRN propagation and symmetric normalization
`D⁻¹ᐟ²(A + I)D⁻¹ᐟ²` for DFCN or the input to graph diffusion. With
`self_loops=False`, isolated rows remain zero.

Features retain the source values apart from float32 conversion and the
PUBMED scaling above. Optional `preprocess_features(x, row_normalize=True)`
performs row-wise L1 normalization. Use
`preprocess_features(x, n_components=128, seed=42)` for an optional centered
PCA projection with a dense output. The papers do not specify a universal
PCA dimension. Record any projection, normalization and seed in the run config.

## Verify or regenerate the submission

Run these commands from the project root after installing the dependencies.
Use the first command to regenerate the notebooks after editing the source measurements or teaching cells.

```sh
python -m scripts.build_notebooks
python -m scripts.build_notebooks --check
python -m unittest discover
python -m scripts.package_submission
```

Add `--offline` to the last command when the verified data archives and public AMAP weights are available.
The resulting `dist/graph_clustering_reproduction.zip` includes a checksum manifest.
The optional command-line diagnostics below cover preliminary experiments. Their results stay separate from the report.

## Run two-view DCRN

This CPU check runs one epoch per stage and evaluates the single-view
baseline and full DCRN from the same initialization. Use a fresh output
directory for each run.

```sh
uv run --locked python -m src.data dblp
uv run --locked python -m scripts.run_dcrn --smoke --variants Baseline Baseline-P-D --output results/dfcn_diagnostics/dcrn_smoke
```

Omit `--smoke` for the 30/100/400 schedule. The [DCRN guide](docs/dcrn.md)
explains the paper equations, graph views, evaluation and experiment options.
The [DBLP ablation study](docs/dcrn-ablation.md) compares all eight
combinations of the correlation and propagation losses on the same views.
The [propagation study](docs/dcrn-gamma.md) compares six γ values and
measures how each loss affects the training gradient.
The [placement study](docs/dcrn-placement.md) compares ten matched seeds
on DBLP and ACM. With branch-specific correlations, enabling layer-wise
propagation changed mean accuracy by less than 0.03 points on either graph.

## Train the DFCN backbone

The [revised DBLP backbone](docs/revised-dblp.md) adds node-specific fusion,
PCA-50 inputs, full-graph training and a choice of KL objectives. The existing
DFCN defaults and saved checkpoints remain available. To compare both fusion
and KL choices on the cached DBLP graph, run

```sh
uv run --locked python -m scripts.diagnose_revised_dblp --seeds 3 --epochs 40
```

The [ten-seed DBLP validation](docs/dblp-validation.md) compares node-specific
fusion, shared scalar fusion and the earlier J4 schedule at epochs 40 and 100.
Run `uv run --locked python -m scripts.validate_dblp` for epoch 40, then
`uv run --locked python -m scripts.extend_dblp` for epoch 100.

This short CPU check runs all optimizer stages using DBLP. It uses one epoch
per stage so the output only verifies the integration. See the
[backbone guide](docs/backbone.md) for the longer schedule, known performance
gap, batched training and two-view integration.

```python
from src.data import load_dataset
from src.evaluate import evaluate_embeddings
from src.train import TrainConfig, train_dfcn

graph = load_dataset("dblp")
cfg = TrainConfig(pretrain_epochs=1, joint_epochs=1, finetune_epochs=1)
result = train_dfcn(
    graph.features, graph.adjacency, graph.spec.classes, seed=0, config=cfg
)
print(result.embedding.shape)
print(evaluate_embeddings(result.embedding, graph.labels, graph.spec.classes, seed=0))
```

## Evaluate clustering results

Use `src.metrics.evaluate_clustering(y_true, y_pred)` for existing predictions.
For embeddings, use `src.evaluate.cluster_embeddings` to retain predicted IDs,
or `evaluate_embeddings` to fit K-means and score the result in one call.
Pass the number of clusters from metadata. Ground-truth assignments only enter
the scoring step.

This local example checks the K-means baseline on DBLP using raw attributes.
Replace `graph.features` with the learned embedding for a neural model.

```python
from src.data import load_dataset
from src.evaluate import aggregate_results, compare_with_paper, evaluate_embeddings

graph = load_dataset("dblp")
seeds = range(10)
runs = []
for seed in seeds:
    scores = evaluate_embeddings(
        graph.features, graph.labels, graph.spec.classes, seed, n_init=20
    )
    runs.append({
        "dataset": graph.spec.name, "dataset_sha256": graph.spec.sha256,
        "model": "kmeans", "config": {"n_init": 20}, "seed": seed, **scores,
    })

summary = aggregate_results(runs, expected_seeds=seeds)
paper = {"acc": 38.65, "nmi": 11.45, "ari": 6.97, "macro_f1": 31.92}  # Table 3
print(summary)
print(compare_with_paper(summary, paper))
```

- **Scoring.** Supply two nonempty 1D integer vectors in the same node order.
  ACC and macro F1 share the Hungarian assignment that maximizes correct matches.
  IDs are ordered by first appearance for tie handling. Extra clusters count as
  errors and every true class enters macro F1. Arithmetic NMI and adjusted Rand
  index use the original partitions. ARI can be negative.
- **Repetitions.** Each seed produces one run. We use 20 K-means initializations
  within a run and population standard deviation (`ddof=0`) across runs. These
  are project conventions. Keep scores as unrounded fractions.
- **Aggregation.** Pass one configuration at a time. Include `dataset`,
  `dataset_sha256`, `model`, `variant`, `source` and `config` when applicable.
  Put shared hyperparameters inside `config`. The aggregator rejects conflicting
  metadata, duplicate seeds and invalid scores. Supply `expected_seeds` to
  check for missing or unexpected seeds.
- **Paper comparison.** Enter reference means in percent. The signed gap is
  reproduced minus published in percentage points. Absolute relative error
  is a percentage and returns `None` for a zero or missing reference.

## Tests

```sh
# Synthetic fixtures only. No dataset downloads.
uv run --locked python -m unittest discover -v

# Rebuild and reload all seven local archives offline and score K-means on DBLP.
DCRN_TEST_DATA=1 uv run --locked python -m unittest discover -v
```

## DFCN diagnostics

Start with the [results and readout comparison](docs/backbone-results.md).
The new `ae_pca` readout combines graph-smoothed AE vectors and projected
input features. It skips KL fine-tuning and leaves the DFCN defaults intact.
The comparison includes a graph PCA control that needs no neural model.

The [input preprocessing study](docs/backbone-preprocessing.md) compares
PCA with and without neighbor averaging before training. On ACM, L2-normalized
PCA inputs raised mean J4 accuracy from 65.79% to 88.57% on ten seeds.
It also improved AMAP from 40.94% to 48.64%, but reduced DBLP from
71.24% to 64.52%. See the
[per-seed measurements](results/summaries/dfcn_preprocessing.csv) and
[summary](results/summaries/dfcn_preprocessing_summary.csv).

The [AMAP branch study](docs/amap-branches.md) traces both encoders,
the learned mixture, local propagation and global attention. On ten new
graph PCA seeds the joint checkpoint reached 75.70% ACC with
`model.encode(x, adj, fusion_stage="mixed")` and 54.18% with full fusion.
The standard forward pass still uses full fusion.

The [AE consistency experiment](docs/backbone-results.md#ae-consistency-during-fine-tuning)
measures whether preserving pretrained AE directions during J4 fine-tuning
improves the original 20-dimensional fused embedding. The
[paired scores](results/summaries/dfcn_consistency.csv) and
[ten-seed summaries](results/summaries/dfcn_consistency_summary.csv)
cover DBLP, ACM and AMAP. Raw ACC fell on all three graphs. L2 ACC
improved on ACM and AMAP. The penalty defaults to zero.

```sh
# Use local datasets and reuse matching checkpoints, or pretrain if missing.
uv run --locked python -m scripts.diagnose_readout --datasets dblp acm --seeds 0
```

For a short DBLP test, run
`uv run --locked python -m scripts.diagnose_dfcn --smoke --variants A F`.
The [diagnostics guide](docs/backbone.md#fine-tuning-diagnostics) gives
the full schedules, tracking options and interpretation.

The [IGAE pretraining investigation](docs/backbone.md#graph-encoder-pretraining)
shows how the attribute and graph
encoders change during separate training, joint reconstruction and optional
KL fine-tuning. It supports CPU and CUDA and uses the same dataset registry.

The [center initialization study](docs/backbone.md#initialization-and-student-t-assignments)
separates K-means initialization from the Student-t assignment rule on
the same checkpoints. See the [paired results](results/summaries/dfcn_centers_summary.csv)
and [per-seed observations](results/summaries/dfcn_centers.csv).

The [target refresh study](docs/backbone.md#target-refresh-frequency) keeps
variant J's initialization fixed and compares four refresh intervals with
a frozen target. See the [five schedules](results/summaries/dfcn_refresh_summary.csv)
and [per-seed target measurements](results/summaries/dfcn_refresh.csv).

The [J4 stopping study](docs/backbone.md#when-to-stop-j4) compares five
rules on ten DBLP seeds. See the
[summary](results/summaries/dfcn_stopping_summary.csv),
[per-seed scores](results/summaries/dfcn_stopping.csv)
and [inputs to each decision](results/summaries/dfcn_stopping_checks.csv).

The [ACM comparison](docs/backbone.md#transfer-of-the-dblp-schedules-to-acm)
checks J1 at epoch 200 and J4 at epochs 100 and 200 on ten matched seeds.
The [summary](results/summaries/dfcn_acm_summary.csv) includes errors against
DFCN in DCRN Table 3. The [observations](results/summaries/dfcn_acm.csv)
include checkpoint hashes.
