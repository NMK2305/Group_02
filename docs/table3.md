# Full Table 3 reproduction

The [full comparison](../results/table3/full/Table-3.csv) contains **840 measured results** across six graphs, 14 methods and ten seeds. Each group produces four means and population standard deviations. The [reference CSV](../configs/table3.csv) records all 336 published means and standard deviations from [DCRN, Table 3](../paper/DCRN.pdf). On PDF page 5, the authors describe rerunning ARGA, ARVGA, MVGRL and DFCN and taking other comparison values from [DFCN](https://arxiv.org/abs/2012.09600). These experiments extend coverage with independent implementations. Choices the publications leave unresolved are fixed below.

Choose **Run all** in [the full comparison notebook](../notebooks/04_full_baseline_comparison.ipynb)
to regenerate both the full table and the separate 220-readout PUBMED and
CORAFULL summary offline. For new training set `mode = "formal"` and choose
`scope = "all"`, `scope = "pubmed+corafull"` or a single graph name.
The training workflow verifies the 110 readouts per completed graph and
writes a separate ZIP archive. Resume from the same output directory with
the same GPU type and library versions.

With all ten seeds and the default method list, the full comparison notebook joins new readouts
with the three archived core methods for the selected graphs. The separate
`additional.csv` contains only the new readouts.

## Inputs and evaluation

- The [original comparison](../results/table3/original/Table-3.csv) combines 120 ten-seed Colab readouts and 60 CPU raw K-Means readouts. The [manifest](../results/table3/original/manifest.json) pins these tables and the raw files, including the 60 joint checkpoints. The submission includes their hashes and measurements. No Kaggle or ablation endpoints enter the table.
- The eleven new readouts use the existing loader's float32 attributes, binary undirected edges, original node order and fixed class counts. The attribute models take no graph messages. Graph models use symmetric normalization with self-loops except for the attention operator. The original formal DCRN-A and DFCN models used PCA-50 for DBLP. This input difference affects cross-method interpretation.
- Use seeds 0–9. The trainer never receives label values. The final evaluation uses Hungarian matching for ACC and macro F1, arithmetic NMI and adjusted Rand index. Whenever K-Means is used, it has 20 starts. Keep all runs. The gap is measured minus published in percentage points. The absolute relative error is 100 times the absolute gap divided by the absolute published mean.
- Different model families intentionally use different training schedules. All optimizers are Adam. The fixed endpoints avoid choosing configurations by ground-truth performance. The one exception for variable run length is MVGRL's unsupervised loss patience.

## Implemented protocols

| Model family | Configuration and readout |
|---|---|
| AE, [DEC](https://arxiv.org/abs/1511.06335), [IDEC](https://www.ijcai.org/proceedings/2017/0243.pdf) | Following the [SDCN benchmark settings](https://arxiv.org/abs/2002.01633), pretrain a symmetric 500–500–2000–10 ReLU autoencoder for 30 epochs at 0.001 with batches of 256. K-Means on the code gives AE. Initialize DEC and IDEC from identical weights and centers. Run 50 epochs, refreshing the detached target each epoch. DEC minimizes KL. IDEC adds 0.1 times KL to reconstruction. Both report the maximum Student-t assignment. |
| [GAE and VGAE](https://arxiv.org/abs/1611.07308) | Use the SDCN comparison dimensions of 256 and 16, 30 epochs and rate 0.01. Balance all positive edges against an equal number of sampled nonedges each epoch. VGAE adds mean node KL divided by the node count. Apply K-Means to deterministic codes or posterior means. |
| [ARGA and ARVGA](https://arxiv.org/abs/1802.04407) | A 32–16 encoder and a discriminator with hidden widths 16 and 64 use a Gaussian prior. Alternate a discriminator step and an encoder step with balanced reconstruction and a non-saturating adversarial loss. Use 200 epochs, or 2,000 on PUBMED. Rates are 0.001 except the PUBMED discriminator at 0.008. Decode with K-Means. |
| [SDCN-Q and SDCN](https://arxiv.org/abs/2002.01633) | Share one 50-epoch graph run initialized from AE. The delivery coefficient is 0.5. Weight clustering KL by 0.1 and graph KL by 0.01. Use rate 0.001 except 0.0001 on CITE. Report the AE Student-t assignment and graph softmax separately. |
| [DAEGC](https://arxiv.org/abs/1906.06532) | Attention widths 256 and 16. Weight neighbor logits by the average of one- and two-step transition probabilities. Use sampled balanced reconstruction for 200 epochs, then 200 more with clustering KL weighted by 10. Refresh its target every five steps. Rate 0.001. Report Student-t assignments. |
| [MVGRL](https://arxiv.org/abs/2006.05582) | Contrast adjacency and exact symmetric PPR with restart 0.2. Use two aligned sampled subgraphs of up to 2,000 nodes each step, separate 512-dimensional graph encoders and a shared bilinear discriminator. Stop at 2,000 steps or 20 consecutive steps without a lower loss. Rate 0.001. Apply K-Means to the final sum of the full-graph codes. |

These are graph-clustering adaptations. The sampled reconstruction loss, target schedules, input preprocessing, optimizers, and epoch budgets can differ from original benchmark code. A smoke run tests execution only.

## Reproduction

From the repository root, use the project Python environment. The optional command-line package builder expects the six verified data archives locally. The [Colab notebook](../notebooks/04_full_baseline_comparison.ipynb) retrieves the shared code from GitHub and includes the additional baseline implementations. No manual project upload is needed. Keep the job output directory separate for each runtime.

```sh
python -m scripts.package_table3
python -m scripts.table3_run --offline --smoke --datasets dblp corafull --device cuda
python -m scripts.table3_run --offline --datasets dblp --seeds 0 --device cuda
python -m scripts.table3_run --offline --device cuda
python -m scripts.table3_report
```

The runner restores interrupted jobs every ten epochs by default. It checks code, runtime, dataset and schedule before resuming. Files ending in `.pt` are for trusted local state. The runner retains the AE weights for reuse and removes transient optimizer checkpoints once the endpoint is safe. Each final JSON has a loss trace and a SHA-256 hash of the embedding and assignment archive. SDCN-Q and SDCN have the same training time. Do not sum both for a compute estimate.

Each archive contains the per-seed JSON records and arrays for one graph.
The collection command checks the arrays and recomputes all scores. To combine
fresh readouts with the archived three-method comparison, use the same output
directory for collection and reporting.

```sh
python -m scripts.table3_collect dblp dblp.zip
python -m scripts.table3_report
```

The original joint checkpoints are excluded from the submission. The AMAP notebook can also compute the branch diagnostics from new
joint checkpoints. See the [AMAP study](amap-gap.md) for the pairing rules.
