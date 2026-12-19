# AMAP gap experiments

The [Colab notebook](../notebooks/02_amap_pretraining_and_fusion.ipynb) tests which changes survive 400 epochs of DCRN-A fine-tuning. The original AMAP results stay in [Table 3](../results/table3/original/Table-3.csv). The published DCRN ACC was 79.94%, the independent final ACC was 39.30%, and the saved joint checkpoint scored 39.82% before fine-tuning. Compare like stages when estimating changes.

The default `review` mode recomputes fixed-checkpoint scores and both stages of
the ten-seed study offline. The follow-up table uses seeds 3–9 only. The pilot
is part of the full study.

## Running the pilot

Set `mode = "pilot"` and use a GPU runtime. Leave `package = None` to retrieve the shared code from GitHub.
The notebook verifies the data and public weights, then writes an archive under the selected training directory.
Use `mode = "full"` for the ten-seed experiment. Each run also evaluates the original and norm-matched embeddings
of its newly trained control. The historical fixed-weight measurements remain separate.

Pilot uses seeds 0–2. Full uses seeds 0–9. The same GPU and library versions allow reuse of completed training stages. Each model and seed saves its joint checkpoint or reuses the published weights, then saves pre- and post-fine-tuning embeddings, assignments, scores and loss histories. An interrupted training stage runs again. Smoke uses one epoch for each stage and separate outputs. Only the full run supports a ten-seed comparison. The training script does not upload to W&B or write to the original comparison.

## Matched comparisons

| Change | Treatment | Reference | What is held fixed |
|---|---|---|---|
| PCA-100 | PCA | control | Symmetric graph and training schedule |
| Row normalization | row normalization | control | Original 745 features |
| Balanced fusion | balanced fusion | control | Same raw-feature joint weights |
| Row normalization after PCA | PCA + row | PCA | Same PCA features |
| Released initialization | published weights | PCA + row | PCA features, row graph for center initialization and fine-tuning protocol |
| Balanced fusion after PCA and row normalization | PCA + row + balancing | PCA + row | Same PCA and row-pretrained weights |

For row normalization and PCA + row, the normalization changes in pretraining and center initialization. The same fine-tuning code uses the original symmetric graph and diffusion in every arm. A change to fine-tuning normalization would require a separate study. For balanced fusion and PCA + row + balancing, the ratio of mean AE to mean IGAE norms is computed once before center initialization, then held fixed during fine-tuning. Centers and edge masks are obtained from the resulting representations. published weights transfers the layers, node weights and attention initialization used by the [released loader](https://github.com/yueliu1999/DCRN/blob/189f6f389a3e4f13d4b855b0d1035560238ecbf8/utils.py). The supplied checkpoint is reused for every seed. It does not represent ten independent upstream pretraining runs.

The main quantity is the change in final ACC in percentage points within each seed, using the listed reference. Check NMI, ARI and macro F1 for agreement. The joint score shows whether a change already affects the starting embedding. Compare the new control with the earlier result separately. Avoid selecting a best epoch or adding gains across treatments.

## Colab results on ten seeds

The [full export](../results/table3/analysis/amap_colab_full/summary.csv) has 70 runs. All 21 pilot runs are included with identical JSON and NPZ hashes. Separate [seeds 3–9](../results/table3/analysis/amap_colab_full/followup.csv) when assessing whether the pilot findings held up. The full-run control averaged 39.09% final ACC. Keep the original 39.30% in the main table.

| Final ACC change in points | Pilot 0–2 | Additional 3–9 | All 0–9 | Wins on all seeds |
|---|---:|---:|---:|---:|
| balanced fusion vs control | -5.10 | -12.02 | -9.94 | 2/10 |
| PCA vs control | +10.60 | -4.01 | +0.38 | 4/10 |
| row normalization vs control | +8.25 | -1.68 | +1.30 | 6/10 |
| PCA + row vs PCA | -1.84 | +10.67 | +6.92 | 7/10 |
| published weights vs PCA + row | +12.44 | +5.10 | +7.30 | 7/10 |
| PCA + row + balancing vs PCA + row | -1.66 | +3.05 | +1.64 | 5/10 |

The advantage of PCA alone or row normalization alone did not persist on the seven new seeds. Together they averaged 46.39% final ACC. With the released checkpoint, the same preprocessing reached 53.69% (population SD 1.92 points). Relative to PCA + row, published weights won on ACC for four of the seven new seeds and on NMI, ARI and macro F1 for [every seed](../results/table3/analysis/amap_colab_full/paired.csv). The same released weights were used throughout. The entire published weights configuration beat the control on all ten seeds by 14.60 points on average. This comparison changes multiple factors.

The remaining gap to the published ACC is 26.25 points. For published weights, ACC fell on every seed from a mean of 74.51% to 53.69%. The [mean share of nodes in the largest cluster](../results/table3/analysis/amap_colab_full/scores.csv) rose from 18.44% to 44.63%. To isolate the effect of training, score both single-graph and masked/diffused representations at initialization and after 400 updates, keeping masks and K-means settings fixed. The current export contains only the starting single-graph and final two-view representations.

## Colab pilot results

The [verified pilot](../results/table3/analysis/amap_colab_pilot/summary.csv) contains 21 runs on an L4. Each used 400 fine-tuning epochs. The control averaged 32.65% final ACC on seeds 0–2. Use it for the raw-feature comparisons. The 39.30% result remains the original ten-seed estimate.

- Balancing raw-feature fusion improved initial ACC by 10.94 points on average, then trailed the control by 5.10 points at the end. The fixed-checkpoint gain alone does not predict a final gain.
- PCA alone gained 10.60 points and row normalization alone gained 8.25 points at the end. Both won on two of three seeds. Adding row normalization to PCA lost 1.84 points on average.
- With PCA and row initialization, the released checkpoint improved final ACC over local pretraining by 15.65, 7.88 and 13.79 points on seeds 0, 1 and 2. NMI, ARI and macro F1 also improved in every [paired comparison of published weights with PCA + row](../results/table3/analysis/amap_colab_pilot/paired.csv). published weights reached 53.85% ACC and remains 26.09 points below the paper.
- All seven mean scores for ACC fell between the two stages. For published weights the largest predicted cluster grew from 18.44% to 42.92–46.08% of nodes across seeds. The [per-seed scores](../results/table3/analysis/amap_colab_pilot/scores.csv) include this share. Joint uses the starting graph and final uses the average of masked and diffused views. A follow-up should compare both readouts at initialization and after training with the same masks to distinguish changes in the representation calculation from changes in weights.

### Verify a new export

Extract the pilot archive into `amap-pilot` and run `python -m scripts.amap_collect amap-pilot`.
For a full export use `python -m scripts.amap_collect amap-full --mode full`.
The collector checks GPU run settings, loss histories, array hashes and CSVs, then recalculates metrics from assignments.
It verifies matching feature and checkpoint digests within seeds. The export omits pretraining weights and PCA inputs.
