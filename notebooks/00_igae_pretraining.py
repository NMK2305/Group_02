import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path
    import sys

    import marimo as mo
    import torch

    _root = Path(__file__).resolve().parents[1]
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    from src.data import DATASETS
    from src.pretrain_diagnostics import (
        VARIANTS, log_stage_trial, run_stage_trial, stage_csv, stage_rows
    )

    return (
        DATASETS,
        VARIANTS,
        json,
        log_stage_trial,
        mo,
        run_stage_trial,
        stage_csv,
        stage_rows,
        torch,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # When does the graph encoder lose cluster separation?

    Compare the attribute autoencoder (AE), improved graph autoencoder (IGAE)
    and their fused vectors after each stage. Each run starts from fresh
    weights with the same seed across variants. The training loop never sees
    labels. The full schedule keeps the triplet KL divergence with weight 10.

    ## 1. Select controls

    | Variant | Change from the baseline |
    | --- | --- |
    | baseline | Raw features, ReLU, 256 nodes per batch |
    | independent_no_adj | Set adjacency loss weight to zero only during separate training |
    | joint_no_adj | Do the same only while training the fused model |
    | tanh | Replace hidden ReLU in both graph stacks with tanh |
    | l1 / l2 | Normalize each input feature row before training |
    | full_graph | Use one full-graph update per epoch in every stage |

    Both adjacency controls still pass messages and reconstruct weighted
    features. Full-graph training changes both the neighborhood and the
    number of updates. Keep that distinction in mind when comparing scores.
    """)


@app.cell
def _(DATASETS, VARIANTS, mo, torch):
    _devices = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    device = mo.ui.dropdown(_devices, value=_devices[0], label="Device")
    dataset = mo.ui.dropdown(list(DATASETS), value="dblp", label="Graph")
    variants = mo.ui.multiselect(list(VARIANTS), value=["baseline", "tanh"], label="Variants")
    schedule = mo.ui.dropdown(["smoke", "pretrain", "full"], value="smoke", label="Schedule")
    seeds = mo.ui.text(value="0", label="Seeds, comma-separated")
    tracking = mo.ui.dropdown(["disabled", "offline", "online"], value="disabled", label="W&B")
    launch = mo.ui.run_button(label="Train and compare")
    mo.vstack([
        mo.md(r"""
        **Smoke** runs one epoch per stage. **Pretrain** runs 30 independent and
        100 joint epochs. **Full** adds 200 fine-tuning epochs. Start with the
        DBLP smoke test. For PUBMED and CORAFULL use CUDA and test a minibatch
        variant first. Even these variants evaluate all nodes at stage boundaries.

        W&B is optional. Offline runs stay local. Online logging uses the
        signed-in account and the project `dcrn-reproduction`.
        """),
        mo.hstack([device, dataset, schedule],justify="start"),
        variants, seeds, tracking, launch,
    ])
    return dataset, device, launch, schedule, seeds, tracking, variants


@app.cell
def _(
    dataset,
    device,
    launch,
    log_stage_trial,
    mo,
    run_stage_trial,
    schedule,
    seeds,
    tracking,
    variants,
):
    mo.stop(not (launch.value or "smoke" in mo.cli_args()), mo.md("Ready to train."))
    _items = [s.strip() for s in seeds.value.split(",")]
    mo.stop(not all(s.isdecimal() and int(s) < 2**32 for s in _items), mo.md("Use unsigned 32-bit integer seeds."))
    mo.stop(not variants.value, mo.md("Select a variant."))
    trials = []
    for _seed in dict.fromkeys(map(int, _items)):
        for _variant in variants.value:
            _trial = run_stage_trial(
                dataset.value, _variant, _seed, device=device.value,
                smoke=schedule.value == "smoke", finetune=schedule.value != "pretrain",
            )
            trials.append(_trial)
            if tracking.value != "disabled":
                log_stage_trial(_trial, mode=tracking.value)
            mo.output.append(mo.md(f"Finished **{_variant}** · seed {_seed}"))
    return (trials,)


@app.cell
def _(json, mo, stage_csv, stage_rows, trials):
    _summary = []
    for _trial in trials:
        for _row in stage_rows(_trial):
            _summary.append({
                "Seed":_row["seed"],"Variant":_row["variant"], "Stage":_row["stage"],
                "AE norm":round(_row["ae_norm"],3),
                "IGAE norm":round(_row["igae_norm"],3),
                "IGAE centers used":_row["igae_centers_used"],
                "Largest share (%)":round(100*_row["igae_largest_share"],2),
                "IGAE ACC (%)":round(100*_row["igae_raw_acc"],2),
                "Fused ACC (%)":round(100*_row["fused_raw_acc"],2),
                "Fused L2 ACC (%)":round(100*_row["fused_l2_acc"],2),
            })
    mo.vstack([
        mo.md(r"""
        ## 2. Compare the three representations

        The two norms are mean vector lengths. **Largest share** is the
        fraction of nodes whose graph vector favors the most popular shared
        center. Before joint training we fit temporary centers on the fused
        vectors. Later stages use the model's actual centers.

        A share of 100% means all nodes choose one center. Check the independent
        IGAE K-means ACC alongside it to see whether the vectors still
        distinguish nodes. Fused L2 ACC applies row normalization only before
        evaluation. This differs from the l2 variant, which changes the input.
        """),
        mo.ui.table(_summary,selection=None),
        mo.download(stage_csv(trials).encode(), filename="igae_stages.csv", mimetype="text/csv",label="Download stage scores"),
        mo.download(json.dumps(trials).encode(),filename="igae_trials.json",mimetype="application/json",label="Download configuration, losses and metrics"),
    ])


if __name__ == "__main__":
    app.run()
