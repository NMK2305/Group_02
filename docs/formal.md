# Training and evaluation

Run [the report notebook](../notebooks/00_reproduce_report.ipynb) with the default settings to rebuild tables offline.
The other notebooks review the archived results first, then optionally train. A later failure in training leaves the review outputs intact.

## Select the runtime

- **Jupyter** — Install the project dependencies and start the kernel inside the extracted project. The training code locates the dataset registry by searching parent directories.
- **Colab** — Import an individual notebook and choose a GPU for full training. Leave `package = None` to load verified code from [GitHub](https://github.com/eiwik1402/clustering) and download the selected datasets. Study-specific training modules are included in the notebook. No project upload is needed. Set `training_directory` to persistent storage before starting a long run.

To test the main and Wiki pipelines in a terminal, use the following commands from the project root.

```sh
python -m src.data dblp wiki
python -m scripts.formal --study main --datasets dblp --smoke --no-wandb --output runs/main
python -m scripts.formal --study wiki --datasets wiki --smoke --no-wandb --output runs/wiki
```

Remove `--smoke` for all ten seeds. Use `--device cuda` to select a GPU.
For a complete main comparison, also run `python -m scripts.attribute_control --datasets dblp --output runs/main`
and `python -m scripts.formal --summarize --output runs/main`. The notebooks handle these steps automatically.
Repeat interrupted runs with the same output root, device and library versions. Use a fresh root for a different setup.
The large graphs require several dense matrices. One 19,793 by 19,793 float32 matrix alone takes about 1.46 GiB.
The command line supports optional W&B logging. Online logging requires explicit configuration of your own account and `--wandb-online`.

## Controlled experiments

The ablation notebooks and shared-checkpoint Wiki study use PCA-50 on DBLP and PCA-100 elsewhere.
Each study fits the attribute encoder for 100 epochs, graph encoder for 50 and joint model for 100, sharing one checkpoint per study and graph.
Each study evaluates the training representation every ten epochs, before that step’s parameter update. For two-view variants the representation includes feature noise. Use seeds 0–9 for the full studies and 0–2 for the two view-specific checks. Notebook 04 also shows the original correlation subset with seeds 0–7. The fixed edge budget uses DBLP and ACM only.
Each removed undirected edge corresponds to two adjacency entries.

The [published implementation observations](../results/report/published_implementation_accuracy.csv) record final and best ACC from
40 GPU runs. The independent CPU check uses DBLP seed 3. To repeat the CPU check, obtain the
[public release](https://github.com/yueliu1999/DCRN/tree/189f6f389a3e4f13d4b855b0d1035560238ecbf8) as an unmodified Git checkout
and pass its directory to `python -m scripts.table3_author DCRN --datasets dblp --seed 3`.
The program uses the published weights and writes a separate epoch history. A peak selected using labels serves only as a diagnostic.

Notebook 08 supplies Table XIV. It reports the final epoch, the label-selected peak, the paired tests and three internal metrics. A fresh formal run includes an independent K-means control on raw attributes.

Supplementary notebook 07 uses the main protocol for Wiki. New runs retain clean evaluations every ten epochs,
then evaluate separation on the final embeddings. The notebook exports a fresh SVG curve, CSV histories and geometry summaries.
Earlier exploratory CPU controls in `results/formal` do not enter the report.

## Main comparison protocol

The source fingerprint is `0748aa88c69f3c90013a911b2b9f3f9afdaf20e5273ea572bd0132f50a23adf3`.
The runner recognizes this historical identifier by checking the sources in `src/` with docstrings and blank lines removed. [The formal runner](../scripts/formal.py) checks it before training. Frozen means the architecture, objectives and evaluation rules are fixed across experiments. Weights are fitted separately for each graph and seed. Each comparison reloads identical initial weights and centers within a seed.

| Origin | Decision |
| --- | --- |
| [DCRN](../paper/DCRN.pdf), Algorithm 1 and parameter settings | 30 independent epochs, 100 joint epochs and 400 fine-tuning steps. Adam. λ = 10, γ = 1,000, K = class count. Dataset-specific learning rates and teleport probabilities are listed in the [training guide](dcrn.md). |
| [DFCN interpretation](dcrn.md) | 20 latent coordinates, node-specific branch weights, full attention, two sigmoid inner products for reconstruction. Mean squared errors with structure weight 0.1. KL uses a detached fused target against the mean of three assignment distributions, averaged over nodes. |
| Choices where the paper is ambiguous | Use the expanded forms of equations 5 and 8, a fixed seeded partition, cosine masking once on existing undirected edges, exact symmetric PPR and independent multiplicative feature noise each epoch. Compute symmetric JSD on row softmaxes of the mean fused embedding and its row-normalized propagation. |
| Training conventions | Pretrain at 0.001, with 256-row batches for AE alone. Full graph for all graph updates. DBLP uses full-SVD PCA-50. Others retain loader attributes, including L1 scaling on PUBMED. PUBMED has 44,324 edges, one below Table 2. Wiki uses DBLP's learning rate, raw Wiki features and 17 clusters. |
| Evaluation | Use clean inputs on the fixed graph views after update 400. K-means uses 20 starts, seed 0–9, raw embeddings. Assignments are scored once. ACC and macro F1 share Hungarian matching. NMI uses arithmetic normalization. ARI uses unaligned IDs. Population SD uses ddof 0. |

The [reference table](../configs/paper_scores.csv) stores published percentages. Table 3 lists ACM NMI as 71.56 ± 0.61, Table 4 as 71.56 ± 0.52. Figure 5 provides no exact table for the two single-term variants. Blank values for those variants, random masking and Wiki are intentional. The signed gap is measured minus published. Relative error is 100 times the absolute gap divided by the absolute reference mean. Score files retain unrounded fractions per seed.
