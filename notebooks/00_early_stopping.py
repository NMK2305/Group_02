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

    torch.set_num_threads(1)
    _root = Path(__file__).resolve().parents[1]
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    from src.data import DATASETS
    from src.stopping import (
        cohort_summary,
        csv_text,
        log_stopping,
        run_stopping,
        selection_rows,
        trace_rows,
    )

    return (
        DATASETS,
        cohort_summary,
        csv_text,
        json,
        log_stopping,
        mo,
        run_stopping,
        selection_rows,
        torch,
        trace_rows,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # When should J4 stop training?

    ## 1. Compare five policies on the same weights

    J4 uses raw features, initial centers fitted to normalized fused vectors,
    ordinary Student-t assignments and a fresh training target every 25 epochs.
    We run one trajectory per seed through 200 epochs. Every five epochs we
    save the fused embedding and measure changes in the node assignments.
    Decisions use only information available by the stopping epoch.
    We score selected embeddings with class labels after all decisions are made.

    | Policy | Selection rule |
    | --- | --- |
    | fixed_short | Use epoch 100 |
    | fixed_full | Use epoch 200 |
    | reconstruction | Track mean reconstruction loss over 25 epochs |
    | total | Track mean total training loss over 25 epochs |
    | stability | Stop after three checks with at most 0.5% of nodes switching centers and every center occupied |

    Adaptive checks start at epoch 50. Each loss rule requires more than 0.5%
    improvement to update its selected epoch. After 25 epochs without such
    improvement, restore the last qualifying embedding. At the cap, use the
    last qualifying embedding for loss rules or the final one for stability.
    """)


@app.cell
def _(DATASETS, mo, torch):
    _devices = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    dataset = mo.ui.dropdown(list(DATASETS), value="dblp", label="Graph")
    device = mo.ui.dropdown(_devices, value=_devices[0], label="Device")
    schedule = mo.ui.dropdown(["smoke", "pilot"], value="smoke", label="Schedule")
    seeds = mo.ui.text(value="0", label="Seeds, comma-separated")
    tracking = mo.ui.dropdown(
        ["disabled", "offline", "online"], value="disabled", label="W&B"
    )
    launch = mo.ui.run_button(label="Compare stopping policies")
    mo.vstack(
        [
            mo.md(r"""
        ## 2. Run from a verified checkpoint per seed

        Smoke mode tests the pipeline with four fine-tuning epochs. Select
        **pilot** with seeds `0,1,2,3,4,5,6,7,8,9` on DBLP to repeat the
        experiment on CPU with one PyTorch thread. The runner creates any
        missing checkpoints. Start with a
        CUDA smoke check on large graphs. Offline tracking stores the run
        locally. Online tracking uses the signed-in W&B account.
        """),
            mo.hstack([dataset, device, schedule], justify="start"),
            seeds,
            tracking,
            launch,
        ]
    )
    return dataset, device, launch, schedule, seeds, tracking


@app.cell
def _(
    dataset,
    device,
    launch,
    log_stopping,
    mo,
    run_stopping,
    schedule,
    seeds,
    tracking,
):
    mo.stop(not (launch.value or "smoke" in mo.cli_args()), mo.md("Ready to train."))
    _ids = [s.strip() for s in seeds.value.split(",")]
    mo.stop(
        not all(s.isdecimal() and int(s) < 2**32 for s in _ids),
        mo.md("Enter unsigned 32-bit integer seeds."),
    )
    trials = []
    for _seed in dict.fromkeys(map(int, _ids)):
        _trial = run_stopping(
            dataset.value, _seed, device=device.value, smoke=schedule.value == "smoke"
        )
        if tracking.value != "disabled":
            _trial["wandb_id"] = log_stopping(_trial, mode=tracking.value)
        trials.append(_trial)
        mo.output.append(mo.md(f"Finished seed **{_seed}**"))
    return (trials,)


@app.cell
def _(cohort_summary, csv_text, json, mo, selection_rows, trace_rows, trials):
    _summary = cohort_summary(trials)
    _rows = selection_rows(trials)
    mo.vstack(
        [
            mo.md(r"""
        ## 3. Compare fixed and adaptive decisions

        The summary shows percentages and population standard deviations.
        DBLP seeds 0–2 informed earlier investigations. The **new** group
        contains subsequent seeds. Inspect it separately to judge whether
        the conclusion holds. The second table stores unrounded fractions.

        **Stop** is the epoch at which a policy would end training.
        **Selected** is the epoch whose embedding was scored. All policies
        share one run per seed, so the stopping epoch estimates training
        work and does not measure elapsed time saved.
        """),
            mo.ui.table(_summary, selection=None),
            mo.ui.table(_rows, selection=None),
            mo.download(
                csv_text(_summary).encode(),
                filename="dfcn_stopping_summary.csv",
                mimetype="text/csv",
                label="Download summary",
            ),
            mo.download(
                csv_text(_rows).encode(),
                filename="dfcn_stopping.csv",
                mimetype="text/csv",
                label="Download selections",
            ),
            mo.download(
                csv_text(trace_rows(trials)).encode(),
                filename="dfcn_stopping_checks.csv",
                mimetype="text/csv",
                label="Download decision inputs",
            ),
            mo.download(
                json.dumps(trials).encode(),
                filename="stopping.json",
                mimetype="application/json",
                label="Download full records",
            ),
        ]
    )


if __name__ == "__main__":
    app.run()
