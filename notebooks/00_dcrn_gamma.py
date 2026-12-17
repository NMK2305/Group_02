import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import csv
    import subprocess
    import sys
    from pathlib import Path

    import marimo as mo
    import torch

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from scripts.analyze_dcrn_gamma import GAMMAS, PROBES

    def table(path):
        with path.open() as stream:
            return mo.ui.table(list(csv.DictReader(stream)), selection=None)

    return GAMMAS, PROBES, mo, root, subprocess, sys, table, torch


@app.cell
def _(mo):
    mo.md(r"""
    # How much propagation should DCRN use?

    **Pilot** measures all five gradients on DBLP seed 3. The ratio compares
    the weighted propagation norm to the norm of the sum of the other four
    weighted gradients. A negative cosine indicates opposition. All probes
    occur before Adam updates the model.

    **Validation** pairs the two controls and an optional lower positive
    weight across DBLP seeds 0–9. Inspect the nine seeds excluding seed 3
    first. **Transfer** repeats the frozen comparison on ACM. Each seed uses
    one fresh 30/100 joint checkpoint shared across weights. CUDA results
    form a separate experiment from the saved CPU pilot.

    To check whether layer-wise propagation adds value, set **Propagation**
    to **layers**. Use **fused** correlations to compare C with B or
    **branches** to compare E with F. At γ = 0 the recorded divergence has
    zero weight. Its placement cannot affect the optimizer update.

    **Reading the results.** In the E/F tables, γ = 1,000 is E and γ = 0
    is F. The layer-wise tables show the effect of enabling propagation
    (E − F) in percentage points. Read `change_vs_0_pp` in the γ = 1,000
    row. The original fused study keeps γ = 1,000 as its reference.

    Evaluate clean embeddings after 400 updates. Keep the paper setting at
    γ = 1,000 even when another setting scores higher. All runs log to W&B
    offline. Smoke runs only check the pipeline.
    """)


@app.cell
def _(mo, torch):
    mode = mo.ui.dropdown(
        ["saved", "smoke", "pilot", "validation", "transfer"],
        value="saved",
        label="Study",
    )
    device = mo.ui.dropdown(
        ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
        value="cuda" if torch.cuda.is_available() else "cpu",
        label="Device",
    )
    candidate = mo.ui.dropdown(
        ["controls only", "1", "10", "100", "500"],
        value="controls only",
        label="Extra γ for validation and transfer",
    )
    correlation = mo.ui.dropdown(
        ["fused", "branches"], value="fused", label="Correlations"
    )
    propagation = mo.ui.dropdown(
        ["fused", "layers"], value="fused", label="Propagation"
    )
    start = mo.ui.run_button(label="Run selected study")
    mo.vstack([mode, device, mo.hstack([correlation, propagation]), candidate, start])
    return candidate, correlation, device, mode, propagation, start


@app.cell
def _(
    GAMMAS,
    PROBES,
    candidate,
    correlation,
    device,
    mo,
    mode,
    propagation,
    root,
    start,
    subprocess,
    sys,
    table,
):
    _study = mode.value
    _saved = root / "results" / "summaries"
    if _study == "saved":
        _saved_tables = {
            "DBLP loss placement on seed 3": "dblp_placement",
            "E and F on DBLP excluding seed 3": "dblp_gamma_branches_layers_validation_excluding_pilot",
            "E and F on all ten DBLP seeds": "dblp_gamma_branches_layers_validation_summary",
            "DBLP paired changes from F to E": "dblp_gamma_branches_layers_validation_paired",
            "E and F on ten ACM seeds": "acm_gamma_branches_layers_transfer_summary",
            "ACM paired changes from F to E": "acm_gamma_branches_layers_transfer_paired",
            "DBLP validation excluding seed 3": "dblp_gamma_validation_excluding_pilot",
            "DBLP validation on all ten seeds": "dblp_gamma_validation_summary",
            "ACM transfer on seeds 0–2": "acm_gamma_transfer_pilot_summary",
            "DBLP sensitivity on seed 3": "dblp_gamma",
            "DBLP gradient measurements": "dblp_gamma_gradients",
        }
        _display = []
        for _title, _name in _saved_tables.items():
            _file = _saved / f"dcrn_{_name}.csv"
            if _file.exists():
                _display.extend([mo.md(f"### {_title}"), table(_file)])
    else:
        mo.stop(
            not start.value, mo.md("Select a device and start the study when ready.")
        )
        _placement = [
            "--correlation-mode",
            correlation.value,
            "--propagation-mode",
            propagation.value,
        ]
        _dataset = "acm" if _study == "transfer" else "dblp"
        _extra = (
            []
            if candidate.value == "controls only" or _study in ("pilot", "smoke")
            else [candidate.value]
        )
        _gammas = (
            list(map(str, GAMMAS)) if _study == "pilot" else ["0", *_extra, "1000"]
        )
        _seeds = (
            [3] if _study == "pilot" else [0] if _study == "smoke" else list(range(10))
        )
        _path = (
            root
            / "results"
            / "dfcn_diagnostics"
            / "gamma_notebook"
            / device.value
            / _study
            / f"{correlation.value}-{propagation.value}"
            / "-".join(_gammas)
        )
        _python = [sys.executable, "-u", "-m"]
        subprocess.run([*_python, "src.data", _dataset], cwd=root, check=True)
        _folders = []
        for _seed in mo.status.progress_bar(_seeds, title="Paired seeds"):
            _folder = _path / f"trial-{_seed}"
            _folders.append(str(_folder))
            if (_folder / "scores.csv").exists() and len(
                list(_folder.rglob("Baseline-P-D.json"))
            ) == len(_gammas):
                continue
            if _folder.exists():
                # Keep interrupted trials for inspection and retry the whole pair.
                from uuid import uuid4 as _uuid4

                _folder.rename(_folder.with_name(f"partial-{_seed}-{_uuid4().hex}"))
            _args = ["--smoke", "--gradient-epochs", "1"] if _study == "smoke" else []
            if _study == "pilot":
                _args = ["--gradient-epochs", *map(str, PROBES)]
            subprocess.run(
                [
                    *_python,
                    "scripts.run_dcrn",
                    *_placement,
                    "--dataset",
                    _dataset,
                    "--device",
                    device.value,
                    "--seeds",
                    str(_seed),
                    "--gamma",
                    *_gammas,
                    "--output",
                    str(_folder),
                    "--wandb-offline",
                    *_args,
                ],
                cwd=root,
                check=True,
            )
        if _study == "smoke":
            _display = [table(_path / "trial-0" / "scores.csv")]
        else:
            _reports = _path / "reports"
            subprocess.run(
                [
                    *_python,
                    "scripts.analyze_dcrn_gamma",
                    *_placement,
                    "--study",
                    _study,
                    "--runs",
                    *_folders,
                    "--output",
                    str(_reports),
                    *(["--candidate", *_extra] if _extra else []),
                ],
                cwd=root,
                check=True,
            )
            _display = [
                mo.vstack([mo.md(f"**{_report.name}**"), table(_report)])
                for _report in sorted(_reports.glob("*.csv"))
            ]
        _display.append(mo.md(f"Local results in `{_path}`"))
    mo.vstack(_display or [mo.md("No saved pilot tables found.")])


if __name__ == "__main__":
    app.run()
