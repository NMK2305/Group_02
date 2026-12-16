# DBLP validation across ten seeds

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

Keep J4 as a baseline. The [earlier 100-epoch J4 study](../results/summaries/dfcn_stopping_summary.csv)
reached 71.26% raw ACC across these ten seeds. The revised architecture
has only been tested here through epoch 40. Its lower variation across
seeds makes it a candidate for a longer run, but these single-view results
do not establish a gain at epoch 100 or reproduce two-view DCRN.

## Protocol

The [pilot](revised-dblp.md) informed the choice of symmetric normalization
and branch-wise KL. This follow-up uses seeds 0–9 and evaluates the raw
20-dimensional embedding after exactly 40 fine-tuning epochs. The second
summary excludes the pilot seed 3 to show how much it affects the result.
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
independent pretraining epochs, 100 joint epochs, then 40 fine-tuning
epochs with branch-wise KL. The independent AE and graph loss histories
matched exactly within every seed pair. Each fine-tuning epoch gives one full-graph
optimizer update, whereas J4 takes 16 minibatch updates. Comparing Node
with Scalar isolates fusion. Comparing either with J4 measures the combined
effect of changes to inputs, architecture and training.

K-means uses four clusters and 20 starts. Evaluation uses a fresh full-graph
forward pass after the final optimizer step. Labels enter only in scoring.
The secondary L2 ACC uses normalized rows of the same embedding.

## Reproduction

Use the locked environment and prepare DBLP once. The default command runs
all three variants, validates existing completed trials and resumes missing
ones. No downloaded model weights are required.

```sh
uv run --locked python -m src.data dblp
uv run --locked python -m scripts.validate_dblp
```

The [runner](../scripts/validate_dblp.py) uses one PyTorch CPU thread per
process. Each trial writes its own scores under
`results/dfcn_diagnostics/dblp_validation/<variant>/seed-<seed>/`.
Revised trials also save their joint checkpoints and loss histories there.
J4 uses the raw checkpoints in `checkpoints/`, creating them if absent.
To run a subset, pass e.g. `--seeds 0 1 --variants node scalar`. To check
all completed runs and regenerate the CSVs without training, use
`--summarize-only`. Use a fresh `--output` directory to rerun the study.

The seed-level CSV stores fractions. Epoch 0 is the joint checkpoint for
each revised variant. The summary uses only the epoch 40 rows and reports
means and population standard deviations in percent. Gains are paired
differences in percentage points calculated before rounding. A win requires
strictly higher raw ACC for the same seed.
