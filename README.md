# DCRN reproduction

This project studies whether reducing correlations between nodes and between
feature dimensions improves clustering on attributed graphs. We plan to
implement the Dual Correlation Reduction Network (DCRN) in PyTorch and compare
it with K-means, an autoencoder (AE), and the Deep Fusion Clustering Network
(DFCN).

**Status** — The repository contains the paper and a reproducible Python
environment. Model code, experiments, public run links, and the report are pending.

## Paper and scope

Yue Liu et al. [Deep Graph Clustering via Dual Correlation Reduction](paper/DCRN.pdf).
*Proceedings of the AAAI Conference on Artificial Intelligence*, 36(7),
7603–7611, 2022.

The core reproduction covers selected comparisons from Tables 3 and 4.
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

## Planned experiments

| Notebook in `notebooks/` | Question | Data | Molab | W&B |
| --- | --- | --- | --- | --- |
| `01_main_experiments.py` | How does DCRN compare with K-means, AE and DFCN in Table 3? | DBLP, ACM | Pending | Pending |
| `02_paper_ablation.py` | What does each combination of correlation reduction and propagation regularization contribute in Table 4? | DBLP, ACM | Pending | Pending |
| `03_custom_ablation.py` | Does removing low-similarity edges outperform random removal at the same rate? | DBLP, ACM | Pending | Pending |
| `04_new_dataset.py` | Do improvements transfer to a graph with 17 classes? | Wiki | Pending | Pending |

The target is ten seeds per configuration. Report mean and standard deviation
for accuracy (ACC), normalized mutual information (NMI), adjusted Rand index
(ARI), and macro F1. Match cluster IDs to class IDs with the Hungarian
algorithm for ACC and macro F1. Use ground-truth assignments only for
evaluation. Compare reproduced means with published values using relative
error and report the original implementation's results separately.

The public Weights & Biases project link will be added with the first runs.
Each run should record the dataset version, model, seed, configuration,
commit, losses, and final metrics. Keep API keys out of version control.

## Data and outputs

The planned source for DBLP, ACM, and Wiki is the
[benchmark dataset collection](https://github.com/yueliu1999/Awesome-Deep-Graph-Clustering#benchmark-datasets).
The data loader and exact dataset versions are pending. Local downloads in
`data/` and model weights in `checkpoints/` are ignored by Git.

| Path | Purpose |
| --- | --- |
| `src/` and `src/models/` | Shared data, evaluation, training, and model code |
| `configs/` | Dataset and experiment settings |
| `tests/` | Checks for preprocessing, metrics, losses, and models |
| `notebooks/` | One marimo notebook per experiment |
| `results/` | Tables, figures, and run summaries |
| `report/` | IEEE conference report sources, with the final `Report.pdf` at the repository root |

## Team

| Name | Student ID (MSSV) | Responsibilities |
| --- | --- | --- |
| Pending | Pending | Pending |
