import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import sys
    from pathlib import Path

    import marimo as mo
    import torch

    _root = Path(__file__).resolve().parents[1]
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    from src.data import DATASETS
    from src.diagnostics import (
        center_summary,
        comparison_row,
        log_diagnostic,
        run_diagnostics,
        summary_csv,
    )

    return (
        DATASETS,
        center_summary,
        comparison_row,
        json,
        log_diagnostic,
        mo,
        run_diagnostics,
        summary_csv,
        torch,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Do the initial centers explain the loss of cluster separation?

    ## 1. Separate two decisions

    Each seed starts from one DFCN checkpoint trained on raw node features.
    We change how K-means receives fused vectors when fitting the initial
    centers and how the Student-t distribution compares embeddings with
    those centers during fine-tuning.

    | Trial | K-means initialization | Student-t assignments |
    | --- | --- | --- |
    | A | Raw | Raw |
    | J | L2-normalized vectors | Raw |
    | K | Raw | Unit vectors and centers |
    | C | L2-normalized vectors | Unit vectors and centers |

    J keeps the actual K-means centroids of the normalized rows. K and C
    normalize the current centers and vectors inside both target construction
    and the triplet KL loss. Every run uses the same seed, optimizer settings
    and batch order as its paired controls. The pilot uses 200 fine-tuning
    epochs. Smoke runs use one epoch per stage to check execution.
    """)


@app.cell
def _(DATASETS, mo, torch):
    _devices = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    dataset = mo.ui.dropdown(list(DATASETS), value="dblp", label="Graph")
    device = mo.ui.dropdown(_devices, value=_devices[0], label="Device")
    schedule = mo.ui.dropdown(["smoke", "pilot"], value="smoke", label="Schedule")
    seeds = mo.ui.text(value="0", label="Seeds, comma-separated")
    logging_mode = mo.ui.dropdown(["disabled","offline","online"],value="disabled",label="W&B")
    launch = mo.ui.run_button(label="Run all four trials per seed")
    mo.vstack([
        mo.md(r"""
        ## 2. Run the paired experiment

        Start with DBLP. To repeat the pilot, select **pilot** and enter
        `0,1,2`. The notebook uses cached raw-feature checkpoints when
        available. For larger graphs check the smoke run on CUDA first.
        Online logging uses your W&B account. Offline logging saves locally.
        """),
        mo.hstack([dataset, device, schedule], justify="start"),
        seeds, logging_mode, launch,
    ])
    return dataset, device, launch, logging_mode, schedule, seeds


@app.cell
def _(
    dataset,
    device,
    launch,
    log_diagnostic,
    logging_mode,
    mo,
    run_diagnostics,
    schedule,
    seeds,
):
    mo.stop(not (launch.value or "smoke" in mo.cli_args()), mo.md("Ready to train."))
    _items = [s.strip() for s in seeds.value.split(",")]
    mo.stop(not all(s.isdecimal() and int(s) < 2**32 for s in _items),
            mo.md("Enter unsigned 32-bit integer seeds."))
    runs = []
    for _seed in dict.fromkeys(map(int, _items)):
        for _trial in run_diagnostics(
            dataset.value, _seed, center_study=True, device=device.value,
            smoke=schedule.value == "smoke",
        ):
            if logging_mode.value != "disabled":
                _trial["wandb_id"] = log_diagnostic(_trial, mode=logging_mode.value)
            runs.append(_trial)
            mo.output.append(mo.md(f"Finished trial **{_trial['variant']}**, seed {_seed}"))
    return (runs,)


@app.cell
def _(center_summary, comparison_row, json, mo, runs, summary_csv):
    mo.vstack([
        mo.md(r"""
        ## 3. Compare the fixed final epoch

        Scores are percentages. The first table uses population standard
        deviation across training seeds. Compare J with A and C with K to
        isolate initialization. Compare K with A and C with J to isolate
        assignment geometry. Raw and L2 readouts apply K-means to the same
        final embedding, either directly or after normalizing its rows.

        Initial target ACC scores the most probable class of the sharpened
        training target after matching cluster IDs. Labels enter only after
        fitting. A high initial target ACC need not survive fine-tuning.
        """),
        mo.ui.table(center_summary(runs), selection=None),
        mo.ui.table([comparison_row(r) for r in runs], selection=None),
        mo.download(summary_csv(runs).encode(),filename="center_observations.csv",mimetype="text/csv",label="Download stage metrics"),
        mo.download(json.dumps(runs).encode(),filename="center_trials.json",mimetype="application/json",label="Download all losses, settings and scores"),
    ])


if __name__ == "__main__":
    app.run()
