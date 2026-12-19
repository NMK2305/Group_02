# Deep graph clustering with DCRN

Yue Liu et al. [Deep Graph Clustering via Dual Correlation Reduction](paper/DCRN.pdf).
*Proceedings of the AAAI Conference on Artificial Intelligence*, 36(7), 7603–7611, 2022.
The backbone follows [DFCN](https://arxiv.org/abs/2012.09600). The [authors' implementation](https://github.com/yueliu1999/DCRN)
provides an independent comparison for epoch selection.

## Team

| Member | Student ID (MSSV) | Responsibilities |
| --- | --- | --- |
| Nguyễn Minh Khoa | 24127188 | Graph preparation, DFCN and DCRN implementation, evaluation, main benchmark, additional baselines, AMAP controls and Colab packaging |
| Hoàng Trung Kiên | 24127194 | Propagation and correlation experiments, edge ablation, Wiki transfer, author-code comparisons, W&B tracking and implementation documentation |

## Run in Google Colab

Start with **00** and select **Runtime → Run all**. Each notebook works independently.
The default `review` mode checks the archived observations and recalculates the tables on CPU.
It needs no project upload, Drive mount, W&B credentials or GPU. The final review cell writes
`recomputed_tables.zip` under `runs/notebook-tables/<notebook>/` in the Colab Files panel.

| Notebook and source | Google Colab | W&B example runs |
| --- | --- | --- |
| [00 · Rebuild report results · Tables VII–XIV](notebooks/00_reproduce_report.ipynb) | [Open in Colab](https://colab.research.google.com/drive/1nz9HwzWVyqs8-qruBbtz6lKBYziGdkf6?usp=sharing) | [Project](https://wandb.ai/nguyenminhkhoa2305-i-h-c-qu-c-gia-tp-hcm/dcrn-reproduction) |
| [01 · Main comparison on six graphs](notebooks/01_main_clustering_comparison.ipynb) | [Open in Colab](https://colab.research.google.com/drive/1Xy96YowJImHhiUcgmrSH6Pvx4-8NsPrw?usp=sharing) | [Main](https://wandb.ai/nguyenminhkhoa2305-i-h-c-qu-c-gia-tp-hcm/dcrn-reproduction/runs/dztjwbqx) · [Author CPU check](https://wandb.ai/nguyenminhkhoa2305-i-h-c-qu-c-gia-tp-hcm/dcrn-reproduction/runs/hist3f1977d5d867086642) |
| [02 · AMAP pretraining and fusion](notebooks/02_amap_pretraining_and_fusion.ipynb) | [Open in Colab](https://colab.research.google.com/drive/1_5xq2IIT4dqOM3YDZiW6HF611wno_uva?usp=sharing) | [Diagnostics](https://wandb.ai/nguyenminhkhoa2305-i-h-c-qu-c-gia-tp-hcm/dcrn-reproduction/runs/histb8f4a8686f5673d3d6) · [Interventions](https://wandb.ai/nguyenminhkhoa2305-i-h-c-qu-c-gia-tp-hcm/dcrn-reproduction/runs/hist4b1736bbb6e39ebade) |
| [03 · Propagation and dual correlation losses](notebooks/03_propagation_ablation.ipynb) | [Open in Colab](https://colab.research.google.com/drive/11vJtYWMAeqoenNQz8JeGT0PKruyrbU9e?usp=sharing) | [Table 4](https://wandb.ai/nguyenminhkhoa2305-i-h-c-qu-c-gia-tp-hcm/dcrn-reproduction/runs/k2pl6zzy) · [Per view](https://wandb.ai/nguyenminhkhoa2305-i-h-c-qu-c-gia-tp-hcm/dcrn-reproduction/runs/l1mw4vxy) · [Author GPU check](https://wandb.ai/nguyenminhkhoa2305-i-h-c-qu-c-gia-tp-hcm/dcrn-reproduction/runs/1pottz4j) |
| [04 · Sample and feature correlation losses](notebooks/04_correlation_ablation.ipynb) | [Open in Colab](https://colab.research.google.com/drive/1bF5zYBhMGPqLqtzgalPHBBDRhbILfGrf?usp=sharing) | [Correlation](https://wandb.ai/nguyenminhkhoa2305-i-h-c-qu-c-gia-tp-hcm/dcrn-reproduction/runs/q3j55kds) |
| [05 · Custom ablation with matched edge counts](notebooks/05_edge_removal.ipynb) | [Open in Colab](https://colab.research.google.com/drive/11c6yeM0aqQx-gVl3cxjtqmTeRfeb0Q-0?usp=sharing) | [Removal](https://wandb.ai/nguyenminhkhoa2305-i-h-c-qu-c-gia-tp-hcm/dcrn-reproduction/runs/m8pficb7) |
| [06 · Full benchmark with 14 methods](notebooks/06_full_baseline_comparison.ipynb) | [Open in Colab](https://colab.research.google.com/drive/1kGgFaQ_qTDVhV4Q7bgxb1gkrx65jYT4o?usp=sharing) | [Baselines](https://wandb.ai/nguyenminhkhoa2305-i-h-c-qu-c-gia-tp-hcm/dcrn-reproduction/runs/t32701f550767dd99eaded) · [Shared controls](https://wandb.ai/nguyenminhkhoa2305-i-h-c-qu-c-gia-tp-hcm/dcrn-reproduction/runs/dztjwbqx) |
| [07 · Supplement · Wiki with per-seed pretraining](notebooks/07_wiki_transfer.ipynb) | [Open in Colab](https://colab.research.google.com/drive/1D1XVBL30J0eOEEXsuuw9kHuOeEezfMNc?usp=sharing) | [Neural models](https://wandb.ai/nguyenminhkhoa2305-i-h-c-qu-c-gia-tp-hcm/dcrn-reproduction/runs/t0o7y2uh) · [K-means](https://wandb.ai/nguyenminhkhoa2305-i-h-c-qu-c-gia-tp-hcm/dcrn-reproduction/runs/hist8026538350f5aa33f2) |
| [08 · Report · Wiki with shared pretraining](notebooks/08_wiki_shared_pretraining.ipynb) | [Open in Colab](https://colab.research.google.com/drive/1ejeAgASQmueQcMwOo9URV-qsBTnx8Tg5?usp=sharing) | [Shared checkpoint](https://wandb.ai/nguyenminhkhoa2305-i-h-c-qu-c-gia-tp-hcm/dcrn-reproduction/runs/1xg6yr02) |

Browse the [public W&B project](https://wandb.ai/nguyenminhkhoa2305-i-h-c-qu-c-gia-tp-hcm/dcrn-reproduction) or filter the [complete run index](results/report/wandb_runs.csv)
by notebook, study, dataset, model and seed. Each row links to a specific run. The index identifies 91
historical imports from archived measurements. Their W&B creation dates reflect the import date.
Notebook 00 aggregates existing runs. The 180 main runs in 01 also appear in 06.

### Train from scratch

1. Open **01–08**. Leave `package = None` and set `mode = "smoke"` in the first code cell. Run all cells with Internet access. This runs a short training check on the first selected graph and seed 0.
2. For the original training schedule, select a GPU runtime and use `mode = "formal"`. Notebook 02 uses `"pilot"` for three seeds or `"full"` for ten. For large graphs, set `scope` to one dataset such as `"pubmed"`. Full runs can exceed a Colab session or its GPU memory. Set `training_directory` to persistent storage for long jobs.
3. Fresh scores are saved separately under `runs/training/` by default. Notebook 06 trains the eleven additional readouts and combines complete runs with the archived core. Use 01 to retrain the three core methods. Student and grader reruns leave the public W&B records unchanged.

The notebooks verify shared source files from a [fixed GitHub revision](https://github.com/eiwik1402/clustering/tree/824d7fdc7358b2fc955867686f597d3d3f9a0cdc).
Experiment-specific Python modules are included in each notebook under `inputs["training"]["extensions"]`.
The loader downloads missing graph archives and checks their SHA-256 digests. The AMAP experiment also downloads the
[released initialization](https://github.com/yueliu1999/DCRN/tree/189f6f389a3e4f13d4b855b0d1035560238ecbf8/model_pretrain) for one comparison.

## Reading the results

- **Benchmark.** Compare final ACC, NMI, ARI and macro F1 against the paper. ACC and macro F1 use Hungarian matching. The CSV files ending in `-metrics.csv` include unrounded means, population standard deviations, signed gaps in percentage points and absolute relative errors where paper means are available.
- **Ablations.** The main comparison uses a separate initialization for each seed. The controlled ablations use PCA and share a pretrained checkpoint within each graph and study. Table XII uses all ten seeds from notebook 04. The eight-seed subset is supplementary. Label-selected best epochs are diagnostics.
- **Wiki in Table XIV.** Run **08** for the report and **00** for the complete review. DFCN and DCRN-A average 44.87% and 44.03% ACC on the same PCA-100 checkpoint. The original Kaggle log supplies peak scores, the learning curve and the internal metric summaries. Formal training in 08 generates new measurements. The raw K-means control available here averages 31.28% ACC. The draft’s 31.14% has no matching seed file.
- **Supplementary Wiki experiment.** Notebook **07** fits one checkpoint per seed. DFCN and DCRN-A average 44.01% and 40.98% ACC. The report excludes these neural runs.

See the [measurement guide](results/report/README.md), [training protocols](docs/formal.md),
[AMAP analysis](docs/amap-gap.md) and [baseline implementations](docs/table3.md).

## Local setup

Use Python 3.11 or later. The following commands install the pinned environment and verify the notebooks.

```sh
git clone https://github.com/eiwik1402/clustering.git
cd clustering
# Use the submission branch until the notebooks are merged into main.
if [ ! -f notebooks/00_reproduce_report.ipynb ]; then git switch final-submission; fi
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.build_notebooks --check
python -m unittest discover
```

To open the notebooks locally, install JupyterLab with `python -m pip install jupyterlab` and run
`jupyter lab notebooks`. Run `python -m src.data all` to prepare all seven graphs before an offline training session.
The optional data checks run with `DCRN_TEST_DATA=1 python -m unittest discover`.

## Data sources and versions

[The dataset registry](configs/datasets.json) lists the download URLs and full SHA-256 checksums.
The archives have no common release numbering, so the checksums identify the exact inputs.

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
