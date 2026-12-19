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
Notebook 08 evaluates DFCN and DCRN-A with PCA-100 and one shared Wiki checkpoint over ten seeds. The report tables keep the original eight-seed correlation comparison and per-seed Wiki protocol.

## Selecting the rows

- The propagation study has 160 runs, four configurations on four graphs with ten seeds each.
  The six view runs pair with the propagation study DCRN-A runs on DBLP and AMAP for seeds 0–2.
  The epoch selection table uses the final and best ACC of the 40 DCRN-A runs in the propagation study and the 40 authors’ runs. Label-selected maxima are diagnostic.
- The correlation study has 128 runs, using the eight matched seeds 0–7 for all four graphs and
  all four variants. Its checkpoints differ from the propagation study. Keep the two studies separate.
- The edge study has 80 runs. Edge-10 and Random-E10 must remove the same
  number of directed entries. Each undirected edge counts twice.
- Wiki has 20 neural endpoints matched by seed and checkpoint and ten local
  K-means runs. Those controls average 31.28% ACC. The archived scores cover
  external metrics. Reconstructing the internal metrics and training curve
  requires embeddings, assignments and evaluation histories absent here.

The notebooks compute percentage means and population standard deviations,
then round for display. Paired changes are model minus reference in percentage
points, with ties excluded from wins. Paper comparisons use the original
[Table 3](../../configs/table3.csv) and [Table 4](../../configs/paper_scores.csv)
references. Signed gaps and absolute relative errors use unrounded means.


## Wiki reference material

[Class counts](wiki_class_counts.csv) come from the validated Wiki graph.
The [accuracy chart](wiki_accuracy_figure.png) is the original report image.
The [geometry summary](wiki_geometry_as_reported.csv) transcribes the printed aggregate values.
Neither exhibit is calculated from the final external scores. Run the [Wiki notebook](../../notebooks/07_wiki_transfer.ipynb)
in formal mode to measure a new curve and final silhouette, Davies–Bouldin and Calinski–Harabasz scores.
