# Full Table 3 reproduction

The target is **840 measured results** across six graphs, 14 methods and ten seeds. Each group produces four means and population standard deviations. The [reference CSV](../configs/table3.csv) records all 336 published means and standard deviations from [DCRN, Table 3](../paper/DCRN.pdf). On PDF page 5, the authors describe rerunning ARGA, ARVGA, MVGRL and DFCN and taking other comparison values from [DFCN](https://arxiv.org/abs/2012.09600). These experiments extend coverage with independent implementations. Choices the publications leave unresolved are fixed below.

## Inputs and evaluation

- The [original comparison](../results/table3/original/Table-3.csv) combines 120 ten-seed Colab readouts and 60 CPU raw K-Means readouts. The [manifest](../results/table3/original/manifest.json) pins these tables and the raw files, including the 60 joint checkpoints. Large originals live in the local `runs/table3/original` backup. No Kaggle or ablation endpoints enter the table.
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

From the repository root, use the project Python environment. The package builder expects the six verified data archives locally. The [Colab notebook](../notebooks/10_full_baselines.ipynb) can run the same implementation from Drive. Keep the job output directory separate for each runtime.

```sh
python -m scripts.package_table3
python -m scripts.table3_run --offline --smoke --datasets dblp corafull --device cuda
python -m scripts.table3_run --offline --datasets dblp --seeds 0 --device cuda
python -m scripts.table3_run --offline --device cuda
python -m scripts.table3_report
```

The runner restores interrupted jobs every ten epochs by default. It checks code, runtime, dataset and schedule before resuming. Files ending in `.pt` are for trusted local state. The runner retains the AE weights for reuse and removes transient optimizer checkpoints once the endpoint is safe. Each final JSON has a loss trace and a SHA-256 hash of the embedding and assignment archive. SDCN-Q and SDCN have the same training time. Do not sum both for a compute estimate.

A Colab archive should contain paths of the form `dblp/0/AE.json` and `dblp/0/AE.npz`. Import a finished graph with `python -m scripts.table3_collect dblp dblp.zip`. The importer checks every assignment against the local labels and refuses overlapping results with different hashes. The CLI project runner uses `runs/table3/full/formal` by default. The tracker verifies the team project and uploads loss histories and scores only when explicitly requested.

```sh
python -m scripts.table3_track --upload
python -m scripts.table3_report --freeze
python -m scripts.table3_gaps --snapshot runs/table3/reports/frozen
```

The [tracking project](https://wandb.ai/nguyenminhkhoa2305-i-h-c-qu-c-gia-tp-hcm/dcrn-reproduction) uses group `table3-full-v1` for the additional comparisons and K-Means. The earlier neural runs retain their original IDs. The final freeze requires 840 distinct validated results. It copies code, references, original result tables and new embeddings with a digest manifest. Existing freezes cannot be overwritten.

## Independent gap checks

Use the original backup manifest to verify the joint checkpoints before reading them. The separate diagnostic commands preserve the frozen endpoints.

```sh
python -m scripts.table3_trace
python -m scripts.table3_balance
python -m scripts.table3_gaps
```

The [stage comparisons](../results/table3/analysis/stages_vs_joint.csv) use each seed's joint fused embedding as the reference. The [AMAP scale test](../results/table3/analysis/scale_changes.csv) matches the graph encoder's average vector length to the attribute encoder's before the learned mixture. A scalar rescaling preserves directions. Weights, adjacency, node order and K-Means seeds stay fixed. Pilot seeds 0–2 and follow-up seeds 3–9 are exploratory because their original scores were known.

The isolated author comparison runs an [unmodified checkout](https://github.com/yueliu1999/DCRN/tree/189f6f389a3e4f13d4b855b0d1035560238ecbf8) with its shipped weights. That checkout supports DBLP, ACM, CITE and AMAP. Use an environment with the two additional upstream dependencies `munkres` and `tqdm`, then run `python -m scripts.table3_author /path/to/DCRN`. Each CSV contains the initialization and 400 reported epochs. The author-selected score uses the best observed ACC. Retain the final iteration as a separate comparison. Neither enters the reproduction table. The modern CPU environment differs from the historical software stack.
