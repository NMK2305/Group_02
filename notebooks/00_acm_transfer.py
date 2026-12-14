import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import csv
    import json
    import sys
    from pathlib import Path

    import marimo as mo
    import torch

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from src.diagnostics import (
        acm_summary,
        log_diagnostic,
        run_diagnostics,
        summary_csv,
    )

    torch.set_num_threads(1)
    return (
        acm_summary,
        csv,
        json,
        log_diagnostic,
        mo,
        root,
        run_diagnostics,
        summary_csv,
        torch,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Does the DBLP schedule transfer to ACM?

    ## 1. Freeze the comparison before training

    ACM contains 3,025 papers, 1,870 attributes and three classes. We keep
    the original features and set the learning rate to 0.00005. For each
    seed we pretrain the two encoders for 30 epochs, train them jointly for
    100 epochs and initialize cluster centers with K-means on unit vectors.
    Each pair starts from the same pretrained weights and uses the same
    minibatch order. We evaluate two fits at three fixed endpoints.

    | Fit | Target refresh | Epoch scored | Question |
    | --- | --- | ---: | --- |
    | J1 | Every epoch | 200 | How well does frequent refresh work? |
    | J4 | Every 25 epochs | 200 | Does a slower refresh help at the same budget? |
    | J4 | Every 25 epochs | 100 | Does ending J4 earlier help? |

    The short result uses the embedding saved halfway through J4.
    We evaluate labels only after training. Raw K-means ACC is the primary
    metric. L2 normalizes each embedding before fitting K-means.
    """)


@app.cell
def _(mo, torch):
    mode = mo.ui.dropdown(["saved", "smoke", "pilot"], value="saved", label="Mode")
    device = mo.ui.dropdown(
        ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
        value="cpu",
        label="Device",
    )
    tracking = mo.ui.dropdown(
        ["disabled", "offline", "online"], value="disabled", label="W&B"
    )
    start = mo.ui.run_button(label="Run selected mode")
    mo.vstack(
        [
            mo.md(r"""
        ## 2. Inspect saved data or run the experiment

        **Saved** reads the repository CSVs. **Smoke** runs one epoch per
        stage on seed 0 and checks the shared initialization. **Pilot** fits
        both schedules on seeds 0–9 and uses 20 K-means initializations.
        Offline W&B logs stay local. Online logging uses the signed-in account.
        """),
            mo.hstack([mode, device, tracking], justify="start"),
            start,
        ]
    )
    return device, mode, start, tracking


@app.cell
def _(
    acm_summary,
    csv,
    device,
    log_diagnostic,
    mo,
    mode,
    root,
    run_diagnostics,
    start,
    summary_csv,
    tracking,
):
    selected_mode = "smoke" if "smoke" in mo.cli_args() else mode.value
    runs = []
    if selected_mode == "saved":
        _folder = root / "results" / "summaries"
        observations = (_folder / "dfcn_acm.csv").read_text()
        with (_folder / "dfcn_acm_summary.csv").open() as _file:
            summary = list(csv.DictReader(_file))
    else:
        mo.stop(not (start.value or "smoke" in mo.cli_args()), mo.md("Ready to train."))
        _smoke = selected_mode == "smoke"
        for _seed in range(1 if _smoke else 10):
            for _trial in run_diagnostics(
                "acm",
                _seed,
                refresh_study=True,
                variants=["J1", "J4"],
                smoke=_smoke,
                device=device.value,
            ):
                if tracking.value != "disabled":
                    _trial["wandb_id"] = log_diagnostic(_trial, mode=tracking.value)
                runs.append(_trial)
                mo.output.append(
                    mo.md(f"Finished **{_trial['variant']}**, seed {_seed}")
                )
        observations = summary_csv(runs)
        summary = [] if _smoke else acm_summary(runs)
    return observations, runs, selected_mode, summary


@app.cell
def _(mo):
    def accuracy_plot(records, reference):
        """Plot mean raw ACC by observed epoch for both schedules and the paper reference."""
        from statistics import mean

        def x(epoch):
            return 58 + 3.1 * epoch

        def y(pct):
            return 42 + (100 - pct) * 3.4

        parts = [
            '<svg viewBox="0 0 760 326" width="100%" role="img" '
            'aria-label="Mean raw accuracy at six observed epochs for J1 and J4" '
            'style="background:#fafbfd;border-radius:8px;font:13px sans-serif;fill:#21344b">',
            '<text x="16" y="22" font-weight="bold">Mean raw ACC (%)</text>',
        ]
        for pct in range(30, 101, 10):
            parts.append(
                f'<path d="M58 {y(pct)}h620" stroke="#dce3eb"/>'
                f'<text x="46" y="{y(pct) + 4}" text-anchor="end">{pct}</text>'
            )
        for epoch in (0, 25, 50, 100, 150, 200):
            parts.append(
                f'<text x="{x(epoch)}" y="299" text-anchor="middle">{epoch}</text>'
            )
        parts.append(
            '<text x="368" y="319" text-anchor="middle">Fine-tuning epochs completed</text>'
            f'<path d="M58 {y(reference)}h620" stroke="#66758b" stroke-dasharray="5 4"/>'
            f'<text x="673" y="{y(reference) - 5}" text-anchor="end">DFCN reference {reference:.2f}%</text>'
        )
        for code, color, left in (("J1", "#005da8", 440), ("J4", "#ae470b", 555)):
            group = [r for r in records if r["variant"] == code]
            points = []
            for epoch in sorted({int(r["epoch"]) for r in group}):
                pct = mean(
                    100 * float(r["raw_acc"]) for r in group if int(r["epoch"]) == epoch
                )
                points.append((x(epoch), y(pct), epoch, pct))
            path = " ".join(f"{px},{py}" for px, py, _, _ in points)
            parts.append(
                f'<path d="M{left} 18h25" stroke="{color}" stroke-width="3"/>'
                f'<text x="{left + 32}" y="22">{code}</text>'
                f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{path}"/>'
            )
            for px, py, epoch, pct in points:
                parts.append(
                    f'<circle cx="{px}" cy="{py}" r="4" fill="{color}">'
                    f"<title>{code}, epoch {epoch}, {pct:.2f}%</title></circle>"
                )
        return mo.Html("".join(parts) + "</svg>")

    return (accuracy_plot,)


@app.cell
def _(accuracy_plot, csv, json, mo, observations, runs, selected_mode, summary):
    _items = []
    _records = list(csv.DictReader(observations.splitlines()))
    if selected_mode == "smoke":
        assert runs[0]["checkpoint_sha256"] == runs[1]["checkpoint_sha256"]
        assert runs[0]["losses"] == runs[1]["losses"]
        _items.append(
            mo.md(
                "Both smoke fits used the same checkpoint and produced identical first-epoch losses."
            )
        )
    else:
        _items.append(
            mo.md(r"""
        ## 3. Compare the fixed endpoints

        Values are percentages with population standard deviations over
        seeds. The reference is the DFCN column of DCRN Table 3. A gap is
        our mean minus the published mean in percentage points. Relative
        error divides the absolute gap by the published mean and multiplies
        by 100. The detailed table includes both readouts and all four metrics.
        """)
        )
        _keys = (
            "variant",
            "epoch",
            "readout",
            "seeds",
            "acc_mean_pct",
            "acc_std_pct",
            "nmi_mean_pct",
            "ari_mean_pct",
            "macro_f1_mean_pct",
            "acc_gap_pp",
        )
        _items.append(
            mo.ui.table([{k: r[k] for k in _keys} for r in summary], selection=None)
        )
        _items.append(accuracy_plot(_records, float(summary[0]["acc_paper_pct"])))
        _items.append(
            mo.md(
                "*Figure 1. Mean raw ACC at epochs 0, 1, 5, 25, 100 and 200. "
                "Lines connect observations. Intermediate scores are exploratory. "
                "Only the three endpoints in the table above were fixed before training.*"
            )
        )
        _items.append(
            mo.accordion(
                {
                    "All metrics and reference errors": mo.ui.table(
                        summary, selection=None
                    )
                }
            )
        )
        _scores = {
            (int(r["seed"]), r["variant"], int(r["epoch"])): 100 * float(r["raw_acc"])
            for r in _records
        }
        _paired = []
        for _seed in sorted({key[0] for key in _scores}):
            _base = _scores[_seed, "J1", 200]
            _full = _scores[_seed, "J4", 200]
            _short = _scores[_seed, "J4", 100]
            _paired.append(
                {
                    "seed": _seed,
                    "pretrained": round(_scores[_seed, "J1", 0], 2),
                    "J1 at 200": round(_base, 2),
                    "J4 at 200": round(_full, 2),
                    "J4 at 100": round(_short, 2),
                    "slower refresh (pp)": round(_full - _base, 2),
                    "earlier stop (pp)": round(_short - _full, 2),
                }
            )
        _items.extend(
            [
                mo.md(r"""
            ### Which seeds improved?

            The first four scores are raw ACC in percent. Slower refresh
            compares J4 with J1 at epoch 200. Earlier stop compares J4 at
            epoch 100 with the same fit at epoch 200. Positive differences
            favor the proposed change. Both differences use unrounded scores.
            """),
                mo.ui.table(_paired, selection=None),
            ]
        )
    _items.extend(
        [
            mo.md(
                "## 4. Audit each seed\n\nObservation scores are fractions. Match the checkpoint hashes within each seed. Each W&B ID covers one fit, including its intermediate scores."
            ),
            mo.ui.table(_records, selection=None),
            mo.download(
                observations.encode(),
                filename=f"dfcn_acm_{selected_mode}.csv",
                mimetype="text/csv",
                label="Download observations",
            ),
        ]
    )
    if runs:
        _items.append(
            mo.download(
                json.dumps(runs).encode(),
                filename=f"acm_{selected_mode}.json",
                mimetype="application/json",
                label="Download training records",
            )
        )
    mo.vstack(_items)


if __name__ == "__main__":
    app.run()
