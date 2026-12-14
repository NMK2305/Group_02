# DCRN reproduction

This project investigates whether reducing correlations between nodes and
between feature dimensions improves clustering on attributed graphs.

**Status** — The data pipeline downloads, verifies and prepares all six DCRN
benchmarks and Wiki. The models, experiments, public runs and report are pending.

## Paper and scope

Yue Liu et al. [Deep Graph Clustering via Dual Correlation Reduction](paper/DCRN.pdf).
*Proceedings of the AAAI Conference on Artificial Intelligence*, 36(7),
7603–7611, 2022.

Our target is to reproduce the full DCRN evaluation across all six datasets.
We will distinguish baseline runs we perform from results quoted from the paper.
Independently rerunning all 13 baselines is a stretch goal.
The implementation will follow the paper and the
[DFCN backbone description](https://arxiv.org/abs/2012.09600).
The [authors' implementation](https://github.com/yueliu1999/DCRN) is reserved
for an independent comparison of results.

## Setup

From the repository root, use [uv](https://docs.astral.sh/uv/) with the
Python 3.11 version selected by `.python-version`.

```sh
uv sync --locked
uv run --locked python -c "import marimo, networkx, numpy, scipy, sklearn, torch, wandb; print('Imports OK')"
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

### Tests

```sh
# Synthetic fixtures only. No dataset downloads.
uv run --locked python -m unittest discover -v

# After preparing all seven archives at the default root, rebuild and reload each offline.
DCRN_TEST_DATA=1 uv run --locked python -m unittest discover -v
```

## Planned experiments

| Notebook in `notebooks/` | Experiment | Data | Molab | W&B |
| --- | --- | --- | --- | --- |
| `01_main_experiments.py` | Table 3 performance comparison | All six | Pending | Pending |
| `02_paper_ablation.ipynb` | Table 4 correlation reduction and propagation regularization | All six | Colab | Optional |
| `03_dual_reduction.ipynb` | Figure 5 sample and feature correlation reduction | All six | Colab | Optional |
| `04_readout_sensitivity.py` | Figure 6 sensitivity to the readout size K | All six | Pending | Pending |
| `05_embedding_visualization.py` | Figure 4 t-SNE plots | DBLP, ACM | Pending | Pending |
| `06_collapse_heatmaps.py` | Figure 1 node similarity heatmaps | ACM | Pending | Pending |
| `07_memory.py` | GPU memory comparison with MVGRL | DBLP, CITE, ACM | Pending | Pending |
| `08_custom_ablation.ipynb` | Similarity-based vs random edge removal | DBLP, ACM | Colab | Optional |
| `09_new_dataset.ipynb` | Transfer to a graph with 17 classes | Wiki | Colab | Optional |

The target is ten seeds per configuration. Report mean and standard deviation
for accuracy (ACC), normalized mutual information (NMI), adjusted Rand index
(ARI), and macro F1. Match cluster IDs to class IDs with the Hungarian
algorithm for ACC and macro F1. Use ground-truth assignments only for
evaluation. Compare reproduced means with published values using relative
error and report the original implementation's results separately.

The public Weights & Biases project link will be added with the first runs.
Each run should record the dataset version, model, seed, configuration,
commit, losses, and final metrics. Keep API keys out of version control.

### Model and ablation code

The model is implemented from the paper's equations and the DFCN backbone
description, not from the authors' code.

| Module | Content |
| --- | --- |
| `src/model.py` | Main algorithm: AE, IGAE and the siamese DCRN encoder; L_N, readout and L_F, L_R (JSD), L_REC, L_KL; `Config` with ablation flags, pretraining, Algorithm 1 and cached `run_many` |
| `src/utils.py` | Seeding; Eq. 1 feature noise, Eq. 2 similarity or random edge removal, Eq. 3 PPR diffusion; Table 4 and Figure 5 variants with per-dataset seeds; published Table 4 values, relative-error tables and plots |
| `src/metrics.py` | ACC and macro F1 after Hungarian matching, NMI, ARI, and the mean and std over seeds |

The ablation notebooks are Colab `.ipynb` files generated by
`python notebooks/make_notebooks.py`. Edit the script, not the notebooks. Upload
the repository to `MyDrive/clustering`, select a GPU runtime and run all. Set
`SMOKE_TEST = True` first for a quick check. Runs are cached in
`results/runs/<dataset>.json` and resume after a disconnect. Colab already
provides pandas and matplotlib, which the reporting code needs.

Unstated details and our choices: noise std 0.1 drawn anew every epoch, as in
the authors' code (`resample_noise=False` draws it once); L_N and L_F average
the diagonal and off-diagonal of S − I separately and add them, as in the
authors' code, because the literal mean over all entries of Eq. 5 gives the
diagonal a weight of 1/N; edge similarity from the pretrained
embedding on the original graph; readout averages K fixed random node groups;
DICR applies to the view embeddings of Eq. 4 and 7; the baseline is a one-view
DFCN; results are K-means on Z after the last epoch, with the label-selected
best epoch reported separately. PUBMED and CORAFULL subsample L_N and the
structure term to 4,096 nodes per epoch and use three seeds.

## Repository layout

Local downloads, processed caches and model weights under `data/` and
`checkpoints/` are ignored by Git.

| Path | Purpose |
| --- | --- |
| `src/` and `src/models/` | Shared data, evaluation, training, and model code |
| `configs/` | Pinned dataset registry and experiment settings |
| `tests/` | Checks for preprocessing, metrics, losses, and models |
| `notebooks/` | One marimo notebook per experiment |
| `results/` | Tables, figures, and run summaries |
| `report/` | IEEE conference report sources, with the final `Report.pdf` at the repository root |

## Team

| Name | Student ID (MSSV) | Responsibilities |
| --- | --- | --- |
| Pending | Pending | Pending |
