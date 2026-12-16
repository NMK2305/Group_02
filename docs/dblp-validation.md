# DBLP validation across ten seeds

**At epoch 100, node-specific fusion beat shared scalar fusion on all ten
seeds.** Mean raw accuracy reached 71.69%, a gain of 1.05 percentage points
over Scalar. Against J4 the difference was smaller at 0.42 points, with
five wins and five losses.

## Epoch 100

| Model | Raw ACC ± SD | NMI | ARI | Macro F1 | L2 ACC ± SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Node | 71.69 ± 2.02 | 41.31 | 38.76 | 71.96 | 74.11 ± 2.18 |
| Scalar | 70.64 ± 2.30 | 40.88 | 37.39 | 71.00 | 73.29 ± 2.35 |
| J4 | 71.26 ± 5.00 | 39.25 | 41.71 | 70.47 | 72.42 ± 3.75 |

From epoch 40 to 100, Node gained 1.43 points in mean raw ACC. It improved
on eight seeds and declined slightly on seeds 5 and 8. Its mean L2 ACC
fell from 74.36% to 74.11%. J4 gained 3.41 points in raw ACC over the
same interval and had the highest ARI at epoch 100.

The [per-seed results](../results/summaries/dfcn_dblp_100.csv) show why
the comparison with J4 is less conclusive. Node led by 10.89 points on
seed 6 but trailed by 6.98 on seed 1. The [summary](../results/summaries/dfcn_dblp_100_summary.csv)
also excludes pilot seed 3 in a separate comparison. Node still beat
Scalar on all nine remaining seeds by an average of 0.95 points.

## Epoch 40

**Node-specific fusion reached 70.25% mean raw ACC at epoch 40.** It beat
the revised scalar model on 7 of 10 seeds and the original J4 schedule on
8 of 10. The improvement over scalar fusion averaged 0.67 percentage points.
The improvement over J4 averaged 2.40 points, with the largest gains on
seeds 4, 6 and 8.

| Model | Raw ACC ± SD | NMI | ARI | Macro F1 | L2 ACC ± SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Node | 70.25 ± 1.21 | 39.24 | 35.16 | 70.78 | 74.36 ± 1.42 |
| Scalar | 69.58 ± 1.81 | 39.19 | 34.51 | 70.21 | 73.70 ± 2.06 |
| J4 | 67.85 ± 3.96 | 36.76 | 33.95 | 67.81 | 73.67 ± 3.04 |

The [summary](../results/summaries/dfcn_dblp_validation_summary.csv) also
reports the nine seeds excluding seed 3. Node still led by 0.68 points
over Scalar and 2.59 points over J4. The [per-seed scores](../results/summaries/dfcn_dblp_validation.csv)
show that Node already averaged 69.88% before fine-tuning. Branch-wise KL
and reconstruction together added 0.37 points over the next 40 epochs.

## Protocol

The [pilot](revised-dblp.md) informed the choice of symmetric normalization
and branch-wise KL. This follow-up uses seeds 0–9 and evaluates the raw
20-dimensional embedding after 40 and 100 fine-tuning epochs. Each summary
includes results with and without pilot seed 3.
All seeds use the same DBLP graph. They measure sensitivity to training and
K-means randomness on that graph.

- **J4** loads the original raw-feature checkpoint for each seed. It fits
  centers on unit-length embeddings, then uses ordinary Student-t assignments
  with targets refreshed every 25 epochs and 256-node batches.
- **Scalar** trains the revised PCA-50 model using one mixing coefficient
  shared by all nodes. The graph weight is its complement.
- **Node** trains the same revised model with two independent weights for
  every node and latent coordinate. The only change from Scalar is the
  mixing rule.

Both revised variants train from scratch on the full graph with the same
initial encoder parameters and AE shuffles for each seed. They use 30
independent pretraining epochs, 100 joint epochs, then 100 fine-tuning
epochs with branch-wise KL. The independent AE and graph loss histories
matched exactly within every seed pair. Each fine-tuning epoch gives one full-graph
optimizer update, whereas J4 takes 16 minibatch updates. Comparing Node
with Scalar isolates fusion. Comparing either with J4 measures the combined
effect of changes to inputs, architecture and training. These runs evaluate
single-view DFCN only. Two-view DCRN remains a separate experiment.

K-means uses four clusters and 20 starts. Evaluation uses a fresh full-graph
forward pass after the final optimizer step. Labels enter only in scoring.
The secondary L2 ACC uses normalized rows of the same embedding.

## Reproduction

Use the locked environment and prepare DBLP once. Run the 40-epoch study
before extending it. Both commands validate completed trials and run any
missing ones.

```sh
uv run --locked python -m src.data dblp
uv run --locked python -m scripts.validate_dblp
uv run --locked python -m scripts.extend_dblp
```

The [40-epoch runner](../scripts/validate_dblp.py) uses one PyTorch CPU thread per
process. Each trial writes its own scores under
`results/dfcn_diagnostics/dblp_validation/<variant>/seed-<seed>/`.
Revised trials also save their joint checkpoints and loss histories there.
J4 uses the raw checkpoints in `checkpoints/`, creating them if absent.
To run a subset, pass e.g. `--seeds 0 1 --variants node scalar`. To check
all completed runs and regenerate the CSVs without training, use
`--summarize-only`. Use a fresh `--output` directory to rerun the study.

The [100-epoch runner](../scripts/extend_dblp.py) replays fine-tuning from
each saved joint checkpoint. It checks that the first 40 values of total
loss, reconstruction loss and KL match the shorter run exactly. It saves
the full loss histories and endpoint scores in `epoch100.json`. For J4 it
uses the fixed epoch-100 scores from the [stopping study](../results/summaries/dfcn_stopping.csv)
and requires the same seed and checkpoint SHA-256. If you set `--output`
for the first command, pass that directory as `--root` to the extension.
Run the extension with both variants and all ten seeds to regenerate
`dfcn_dblp_100.csv` and `dfcn_dblp_100_summary.csv` in that directory.

The seed-level CSVs store fractions. Epoch 0 is the joint checkpoint for
each revised variant. Each summary uses a single endpoint and reports
means and population standard deviations in percent. Gains are paired
differences in percentage points calculated before rounding. A win requires
strictly higher raw ACC for the same seed.
