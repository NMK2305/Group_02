# Report inputs

The score files here preserve the measurements used by the report. They are
sufficient for aggregation together with the Table 3 files below. Rebuilding
the tables requires no W&B login.

| Input | Rows | Origin and score units |
| --- | ---: | --- |
| [ablation_and_wiki_scores.csv](ablation_and_wiki_scores.csv) | 404 | W&B endpoints from the report audit and the local Wiki K-means control. Scores and optional best ACC are fractions. |
| [published_implementation_accuracy.csv](published_implementation_accuracy.csv) | 40 | W&B runs of the authors’ code, four graphs and seeds 0–9. Final and label-selected ACC are percentages. |
| [Core](../table3/original/) | 180 | 120 neural endpoints and 60 raw-attribute runs. |
| [Full](../table3/full/endpoints.csv) | 840 | The same 180 rows plus 660 additional readouts. The index pins the endpoint CSV. |
| [AMAP stages](../table3/diagnostics/amap.csv) and [scale](../table3/amap_balance.csv) | 10 seeds | The original joint checkpoints. The scale comparison uses the full graph. |
| [AMAP interventions](../table3/analysis/amap_colab_full/scores.csv) | 140 | 7 configurations × 10 seeds × 2 stages. Seeds 0–2 were the pilot. |

[Additional seeds](additional_seeds.csv) preserves 52 more W&B endpoints from the experiments branch.
Notebook 04 adds seeds 8 and 9 for each of four correlations and four graphs. The checkpoint for each graph matches seeds 0–7.
Notebook 08 evaluates DFCN and DCRN-A with PCA-100 and one shared Wiki checkpoint over ten seeds. Notebook 00 uses the same ten-seed correlation and shared Wiki results as notebooks 04 and 08.

## Report sources

The two branches share earlier commits. The table distinguishes where the results were archived from the code revision recorded at training time.

| Report | Notebook | Experiment and evidence |
| --- | --- | --- |
| VII–VIII | 01 | The original benchmark archive comes from `feat/full-baselines` at `9463bca`. The neural runs record `048229e`, an ancestor of both branches. |
| IX | 02 | The AMAP controls and interventions are in `feat/full-baselines` at `5bfb1a5`. |
| X–XI | 03 | [Propagation and authors’ runs](https://github.com/eiwik1402/clustering/blob/824d7fd/notebooks/kaggle/02_ablation_dicr.ipynb) on `feat/experiments`. The 160 propagation runs record `50434e9`. The six view-specific runs record `eae9382`. Compare view-specific results only on seeds 0–2. The 40 authors’ GPU runs use the separate published implementation. |
| XII | 04 | [SCR and FCR](https://github.com/eiwik1402/clustering/blob/824d7fd/notebooks/kaggle/03_ablation_scr_fcr.ipynb) on `feat/experiments`, run revision `eae9382`. Combine 128 original rows and 32 additional rows to cover seeds 0–9. Baseline-F-S is the two-loss Baseline-D in this study. The propagation study uses different checkpoints. |
| XIII | 05 | [Edge ablation](https://github.com/eiwik1402/clustering/blob/824d7fd/notebooks/kaggle/04_custom_ablation.ipynb) on `feat/experiments`, run revision `ec7db00`. Each removed undirected edge accounts for two directed entries. |
| XIV | 08 | [Wiki with one shared checkpoint](https://github.com/eiwik1402/clustering/blob/824d7fd/notebooks/kaggle/05_new_dataset.ipynb) on `feat/experiments`, run revision `ec7db00`. Use `wiki_shared` for both neural models. The independent raw K-means control uses the ten `wiki/K-Means` rows. |
| Supplement | 06, 07 | Notebook 06 extends the benchmark to 14 methods. Notebook 07 descends from the Wiki notebook on `feat/full-baselines`. Its per-seed neural runs record `c9eb155` on `feat/experiments`. |

See the [W&B index](wandb_runs.csv) for the experiment, dataset, model and seed of each run. The K-means control is indexed under notebook 07 and reused in 00 and 08.

## Wiki in the report

All 20 final neural scores in [additional_seeds.csv](additional_seeds.csv) use the same checkpoint. The final ACC means are 44.87% for DFCN and 44.03% for DCRN-A. The independent K-means control averages 31.28%. The draft’s 31.14% has no matching archived seed records. Keep the verified measurement visible.

The saved outputs of the [original notebook](https://github.com/eiwik1402/clustering/blob/824d7fd/notebooks/kaggle/05_new_dataset.ipynb) at `824d7fd` supply three exhibits.

- [Peak ACC by seed](wiki_shared_peaks.csv) uses the percentages printed in the training log (cell index 6), rounded to two decimals. Each seed selects its own best labeled epoch. Averaging gives 48.69% for DFCN and 50.88% for DCRN-A. Only the final scores are used for paired tests.
- [Internal metrics](wiki_shared_geometry.csv) transcribes the displayed mean and SD for ten seeds (cell index 8).
- [Mean ACC curve](wiki_shared_accuracy.png) is the original PNG from the analysis output (cell index 14). It shows how the advantage changes during training. The image cannot supply exact per-epoch scores.

The recalculated ZIP includes `report/table_XIV.csv`, the paired tests and peak diagnostics. The original curve and geometry are shown separately in `reference/`. To measure them again, run 08 with `mode = "formal"`. Look under `runs/training/experiment/wiki_shared/` for the new CSV archive, SVG and individual histories.

## Supplementary Wiki experiment

Notebook 07 compares 20 neural endpoints using a separate checkpoint for each seed. [Class counts](wiki_class_counts.csv) apply to both experiments. The [earlier figure](wiki_accuracy_figure.png) and [earlier geometry summary](wiki_geometry_as_reported.csv) belong to the earlier draft and are displayed only in 07.
