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
        refresh_summary,
        comparison_row,
        log_diagnostic,
        run_diagnostics,
        summary_csv,
    )

    return (
        DATASETS,
        comparison_row,
        json,
        log_diagnostic,
        mo,
        refresh_summary,
        run_diagnostics,
        summary_csv,
        torch,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # How often should DFCN refresh its training target?

    ## 1. Fix the initialization and vary one setting

    All trials use J from the center study. K-means initializes centers on
    L2-normalized fused embeddings. Input features and Student-t assignments
    stay raw. Within each seed the trials share the same pretrained weights,
    minibatch order, 200 fine-tuning epochs and KL weight of 10.

    | Trial | Target schedule | Target constructions including initialization |
    | --- | --- | ---: |
    | J1 | Every epoch | 200 |
    | J2 | Every 5 epochs | 40 |
    | J3 | Every 10 epochs | 20 |
    | J4 | Every 25 epochs | 8 |
    | J5 | Freeze the initial distribution | 1 |

    Freezing the target keeps the cluster centers trainable. A smoke test
    runs one epoch per stage, so all five arms should agree. Only the pilot
    compares different schedules.
    """)


@app.cell
def _(DATASETS, mo, torch):
    _devices = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    dataset = mo.ui.dropdown(list(DATASETS), value="dblp", label="Graph")
    device = mo.ui.dropdown(_devices, value=_devices[0], label="Device")
    schedule = mo.ui.dropdown(["smoke", "pilot"], value="smoke", label="Schedule")
    seeds = mo.ui.text(value="0", label="Seeds, comma-separated")
    logging_mode = mo.ui.dropdown(["disabled","offline","online"],value="disabled",label="W&B")
    launch = mo.ui.run_button(label="Run all five trials per seed")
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
            dataset.value, _seed, refresh_study=True, device=device.value,
            smoke=schedule.value == "smoke",
        ):
            if logging_mode.value != "disabled":
                _trial["wandb_id"] = log_diagnostic(_trial, mode=logging_mode.value)
            runs.append(_trial)
            mo.output.append(mo.md(f"Finished trial **{_trial['variant']}**, seed {_seed}"))
    return (runs,)


@app.cell
def _(comparison_row, json, mo, refresh_summary, runs, summary_csv):
    mo.vstack([
        mo.md(r"""
        ## 3. Compare the fixed final epoch

        Scores are percentages. Each row in the first table gives the mean
        and population standard deviation across seeds. Raw ACC is the
        primary outcome. The L2 evaluation normalizes the same final rows
        before K-means. Use the per-seed table to see whether gains repeat.
        Labels are used only after training.
        """),
        mo.ui.table(refresh_summary(runs), selection=None),
        mo.ui.table([comparison_row(r) for r in runs], selection=None),
        mo.download(summary_csv(runs).encode(),filename="refresh_observations.csv",mimetype="text/csv",label="Download stage metrics"),
        mo.download(json.dumps(runs).encode(),filename="refresh_trials.json",mimetype="application/json",label="Download all losses, settings and scores"),
    ])


@app.cell
def _(mo, runs):
    _rows = []
    for _trial in runs:
        for _epoch, _s in _trial["scores"].items():
            _rows.append({
                "seed": _trial["seed"], "variant": _trial["variant"],
                "epochs completed": int(_epoch),
                "active since": _s["active_epoch"],
                "active target ACC (%)": round(100 * _s["active_acc"], 2),
                "fresh target ACC (%)": round(100 * _s["target_acc"], 2),
                "changed winners (%)": round(100 * _s["target_disagreement"], 2),
                "raw ACC (%)": round(100 * _s["raw"]["acc"], 2),
                "L2 ACC (%)": round(100 * _s["l2"]["acc"], 2),
            })
    mo.vstack([
        mo.md(r"""
        ## 4. Inspect target changes

        The active target is used by the optimizer at the next update. At
        the final snapshot it is the last target used. The fresh target is
        recomputed for inspection from the same full graph. Changed winners
        measures the share of nodes whose most probable center differs
        between the two targets, using the same center IDs. A change can
        help or hurt, so also compare the fixed final clustering scores.
        """),
        mo.ui.table(_rows, selection=None),
    ])


if __name__ == "__main__":
    app.run()
