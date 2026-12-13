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

    # Permit both marimo from the repository root and direct script execution.
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from src.data import DATASETS
    from src.diagnostics import (
        PLAN,
        comparison_row,
        log_diagnostic,
        run_diagnostics,
        summary_csv,
    )

    return (
        DATASETS,
        PLAN,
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
    # DFCN fine-tuning diagnostics

    **Question** · Does clustering quality deteriorate during fine-tuning or
    when K-means reads the final embedding?

    Run from a copy of this repository with its locked environment. On a
    CUDA host, first run the short check on DBLP. Then choose a dataset,
    training seeds and variants. The pilot uses 30 independent pretraining
    epochs, 100 joint epochs and 200 fine-tuning epochs. A short check uses
    one epoch per stage and writes to a separate directory.

    Each seed gets one pretrained checkpoint shared by every selected
    variant. The experiment measures raw and unit-length embeddings from
    the **same weights**. True assignments are used only for evaluation
    after training. Compare final scores across independent seeds.
    """)


@app.cell
def _(DATASETS, PLAN, mo, torch):
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.insert(0, "cuda")
    if torch.backends.mps.is_available():
        devices.append("mps")
    dataset = mo.ui.dropdown(list(DATASETS), value="dblp", label="Graph")
    device = mo.ui.dropdown(devices, value=devices[0], label="Device")
    schedule = mo.ui.dropdown(["smoke", "pilot"], value="smoke", label="Schedule")
    trials = mo.ui.multiselect(
        list(PLAN["variants"]), value=["A", "F"], label="Training variants"
    )
    seeds = mo.ui.text(value="0", label="Training seeds, comma-separated")
    tracking = mo.ui.dropdown(
        ["disabled", "offline", "online"], value="disabled", label="W&B"
    )
    launch = mo.ui.run_button(label="Run selected trials")
    _hardware = (
        f"CUDA detected · {torch.cuda.get_device_name(0)} · "
        f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB"
        if torch.cuda.is_available()
        else "CUDA unavailable. Use CPU for the DBLP smoke check."
    )
    mo.vstack([
        mo.md("## 1. Choose a paired comparison"),
        mo.md(r"""
        | Variant | Change from the baseline |
        | --- | --- |
        | A and B | Baseline, scored raw (A) and with row L2 normalization (B) |
        | C | Initialize and guide clusters using unit vectors |
        | D | Divide only the KL loss by batch size |
        | E | Refresh the global target every five epochs |
        | F | Continue reconstruction without KL |
        | G | C with full-graph fine-tuning |
        | H | C with batch-mean KL |
        | I | H with full-graph fine-tuning |

        For PUBMED and CORAFULL start with a single **CUDA** minibatch
        variant. G and I use the full graph at every update. Even minibatch
        variants compute full-graph targets and final embeddings. On MPS,
        dense adjacency alone can use roughly 1.5 GiB for the largest graphs.
        """),
        mo.md(_hardware),
        mo.hstack([dataset, device, schedule], justify="start"),
        trials, seeds, tracking,
        mo.md("Online logging requires your existing W&B login. Offline logging saves local runs for later sync."),
        launch,
    ])
    return dataset, device, launch, schedule, seeds, tracking, trials


@app.cell
def _(
    dataset,
    device,
    launch,
    log_diagnostic,
    mo,
    run_diagnostics,
    schedule,
    seeds,
    tracking,
    trials,
):
    # A headless check via marimo export uses only the default smoke settings.
    mo.stop(not (launch.value or "smoke" in mo.cli_args()), mo.md("Ready to run."))
    _ids = [s.strip() for s in seeds.value.split(",")]
    mo.stop(not all(s.isdecimal() and int(s) < 2**32 for s in _ids),
            mo.md("Enter comma-separated integer seeds from 0 to 4294967295."))
    mo.stop(not trials.value, mo.md("Choose at least one training variant."))
    results = []
    for _seed in dict.fromkeys(map(int, _ids)):
        for _record in run_diagnostics(
            dataset.value,
            _seed,
            variants=trials.value,
            device=device.value,
            smoke=schedule.value == "smoke",
        ):
            results.append(_record)
            if tracking.value != "disabled":
                log_diagnostic(_record, mode=tracking.value)
            mo.output.append(mo.md(f"Finished **{dataset.value}** · seed {_seed} · {_record['variant']}"))
    return (results,)


@app.cell
def _(comparison_row, json, mo, results, summary_csv):
    mo.vstack([
        mo.md(r"""
        ## 2. Check final scores

        Scores are percentages. The gradient ratio divides the norm of
        weighted KL gradients by the reconstruction gradient norm on the
        first optimizer batch. Both norms cover the shared encoders and
        fusion. A high ratio can indicate an imbalance. It does not by
        itself prove that KL caused a loss of quality.
        """),
        mo.ui.table([comparison_row(r) for r in results], selection=None),
        mo.download(summary_csv(results).encode(), filename="dfcn_observations.csv",
                    mimetype="text/csv", label="Download scores and gradients as CSV"),
        mo.download(json.dumps(results).encode(), filename="dfcn_diagnostics.json",
                    mimetype="application/json",label="Download complete run records"),
    ])


@app.cell
def _(mo, results):
    _rows = []
    for _result in results:
        for _epoch, _scores in _result["scores"].items():
            _grad = _result["gradients"].get(_epoch, {})
            _rows.append({
                "seed": _result["seed"], "variant": _result["variant"],
                "epochs completed": int(_epoch),
                "ACC (%)": round(100 * _scores["raw"]["acc"], 2),
                "L2 ACC (%)": round(100 * _scores["l2"]["acc"], 2),
                "mean vector length": round(_scores["norm_mean"], 4),
                "reconstruction gradient": _grad.get("reconstruction"),
                "weighted KL gradient": _grad.get("weighted_kl"),
            })
    mo.vstack([
        mo.md(r"""
        ## 3. Locate the change

        Epoch zero is the shared initialization. Gradients describe the
        first update **after** each recorded snapshot, so the last row
        has no gradient. Check how the two scores move together. Keep
        the fixed final epoch for reporting, regardless of any earlier peak.
        """),
        mo.ui.table(_rows, selection=None),
    ])


if __name__ == "__main__":
    app.run()
