"""Optional training functions shared by the reproducibility notebooks."""

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from scripts.notebook_tables import rebuild, show_table, write_rows


def fetch_training_project(source):
    """Read only the pinned project files needed by this notebook, in a clean folder."""
    from io import BytesIO
    from urllib.request import urlopen

    revision = source["revision"]
    url = f"https://codeload.github.com/eiwik1402/clustering/zip/{revision}"
    print("Downloading training code from GitHub at", revision)
    with urlopen(url, timeout=90) as response:
        archive = BytesIO(response.read())
    files = {}
    with zipfile.ZipFile(archive) as bundle:
        for name, digest in source["github_files"].items():
            content = bundle.read(f"clustering-{revision}/{name}")
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"GitHub source checksum mismatch for {name}")
            files[name] = content

    for name, code in source["extensions"].items():
        if name in files:
            raise ValueError(f"Conflicting training sources for {name}")
        files[name] = code.encode("utf-8")
    directory = Path(tempfile.mkdtemp(prefix="graph-clustering-")).resolve()
    for name, content in files.items():
        target = directory / name
        if not target.resolve().is_relative_to(directory):
            raise ValueError("Invalid training file path")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    (directory / "scripts/__init__.py").touch()
    print("Verified", len(source["github_files"]), "repository files.")
    print("Study-specific modules:", ", ".join(sorted(source["extensions"])))
    return directory


def locate_project(package=None, source=None):
    """Prefer an explicit local input, otherwise use the current project or GitHub."""
    current = Path.cwd()
    for candidate in (
        [Path(package).resolve()] if package else [current, *current.parents]
    ):
        if (candidate / "configs/datasets.json").is_file() and (
            candidate / "scripts/formal.py"
        ).is_file():
            if (candidate / "checksums.json").exists():
                return writable_project(candidate)
            return candidate
    if package is None and source is not None:
        return fetch_training_project(source)
    path = Path(package) if package else current / "graph_clustering_reproduction.zip"
    if not path.is_file():
        raise FileNotFoundError(
            "Open the notebook inside the extracted project or set package to the supplied ZIP."
        )
    directory = Path(tempfile.mkdtemp(prefix="graph-clustering-")).resolve()
    with zipfile.ZipFile(path) as bundle:
        for name in bundle.namelist():
            if not (directory / name).resolve().is_relative_to(directory):
                raise ValueError("Unexpected archive path")
        bundle.extractall(directory)
    if not (directory / "configs/datasets.json").is_file():
        raise ValueError("Expected the complete project ZIP")
    return writable_project(directory, extracted=True)


def writable_project(directory, extracted=False):
    """Verify packaged inputs and restore archives in writable storage on hosted kernels."""
    if not (directory / "checksums.json").exists():
        return directory
    manifest = json.loads((directory / "checksums.json").read_text())
    target = (
        directory
        if extracted
        else Path(tempfile.mkdtemp(prefix="training-inputs-")).resolve()
    )
    for name, digest in manifest.items():
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()) or not (
            target / name
        ).resolve().is_relative_to(target):
            raise ValueError("Invalid project manifest")
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Changed project input {name}")
        if directory == target:
            continue
        output = target / name
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(content)
    return target


def prepare_training(package, output_folder, graphs, mode, source):
    """Choose the accelerator and verify the selected raw archives before training."""
    import torch

    root = locate_project(package, source)
    destination = Path(output_folder).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and mode != "smoke":
        print(
            "CPU selected. Full training can take many hours and requires substantial memory."
        )
    run_module(root, "src.data", *graphs)
    print("Training on", device, "with PyTorch", torch.__version__)
    return root, destination, device


def run_module(root, module, *arguments):
    """Run in an isolated interpreter and propagate failures to the calling cell."""
    subprocess.run(
        [sys.executable, "-u", "-m", module, *map(str, arguments)], cwd=root, check=True
    )


def read_records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def train_paired(root, destination, device, graphs, seeds, mode, study):
    """Fit both neural models with one shared checkpoint per graph and seed."""
    folder = destination / study
    args = [
        "--study",
        study,
        "--datasets",
        *graphs,
        "--seeds",
        *seeds,
        "--output",
        folder,
        "--device",
        device,
        "--no-wandb",
    ]
    if mode == "smoke":
        args.append("--smoke")
    run_module(root, "scripts.formal", *args)
    if mode == "smoke":
        folder = folder / "runs/smoke"
    else:
        run_module(
            root, "scripts.attribute_control", "--datasets", *graphs, "--output", folder
        )
        run_module(root, "scripts.formal", "--summarize", "--output", folder)
    rows = read_records(folder / "endpoints.csv")
    models = ["DFCN", "DCRN-A"]
    if mode != "smoke":
        rows += read_records(folder / "attributes.csv")
        models.insert(0, "K-Means")
    selected = [
        r
        for r in rows
        if r["dataset"] in graphs and int(r["seed"]) in seeds and r["model"] in models
    ]
    return folder, dict(
        rows=selected,
        datasets=graphs,
        models=models,
        seeds=seeds,
        references={"DCRN-A": "DFCN"},
    )


def wiki_diagnostics(folder, seeds):
    """Recover clean post-update ACC and final embedding geometry for exactly these seeds."""
    from statistics import mean, pstdev

    curves, geometry = [], []
    for model in ("DFCN", "DCRN-A"):
        records = []
        for seed in seeds:
            path = folder / "runs/wiki" / str(seed) / f"seed-{seed}" / f"{model}.json"
            records.append(json.loads(path.read_text()))
        epochs = [r["epoch"] for r in records[0]["history"]]
        if any([r["epoch"] for r in record["history"]] != epochs for record in records):
            raise ValueError("Mismatched Wiki observation times")
        for i, epoch in enumerate(epochs):
            curves.append(
                dict(
                    model=model,
                    epoch=epoch,
                    acc_pct=100 * mean(r["history"][i]["acc"] for r in records),
                )
            )
        for metric in ("silhouette", "davies_bouldin", "calinski_harabasz"):
            values = [record["internal"][metric] for record in records]
            geometry.append(
                dict(
                    model=model,
                    metric=metric,
                    n=len(values),
                    mean=mean(values),
                    sd=pstdev(values),
                )
            )
    return curves, geometry


def train_ablations(root, destination, device, study, graphs, seeds, mode):
    """Train one controlled study, with a separate pretraining cache for each comparison."""
    args = [
        "--study",
        study,
        "--datasets",
        *graphs,
        "--seeds",
        *seeds,
        "--output",
        destination,
        "--device",
        device,
    ]
    if mode == "smoke":
        args.append("--smoke")
    run_module(root, "scripts.ablation_study", *args)
    return read_records(destination / study / "scores.csv")


def train_amap(root, destination, device, mode):
    """Verify the published AMAP weights and run the seven controlled interventions."""
    from urllib.request import urlopen

    folder = destination / "amap"
    folder.mkdir(parents=True, exist_ok=True)
    weights = root / "data/weights/amap_pretrain.pkl"
    expected = "799a264d2d75624b932bdb87cdc4b90323642799b5033d53ce0c20927183defd"
    if not weights.exists():
        source = "https://raw.githubusercontent.com/yueliu1999/DCRN/189f6f389a3e4f13d4b855b0d1035560238ecbf8/model_pretrain/amap_pretrain.pkl"
        with urlopen(source, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("AMAP weight checksum mismatch")
        weights.parent.mkdir(parents=True, exist_ok=True)
        weights.write_bytes(data)
    if hashlib.sha256(weights.read_bytes()).hexdigest() != expected:
        raise ValueError("AMAP weight checksum mismatch")
    run_module(
        root,
        "scripts.amap_gap",
        "--mode",
        mode,
        "--device",
        device,
        "--weights",
        weights,
        "--out",
        folder,
    )
    results = folder / ("smoke" if mode == "smoke" else "formal")
    rows = read_records(results / "scores.csv")
    target = folder / f"amap-{mode}.zip"
    with zipfile.ZipFile(
        target.with_suffix(".partial"), "w", zipfile.ZIP_DEFLATED
    ) as archive:
        for name in ("scores.csv", "summary.csv", "environment.json"):
            archive.write(results / name, name)
        for r in rows:
            if r["stage"] == "final":
                for suffix in ("json", "npz"):
                    name = f"{r['seed']}/{r['arm']}.{suffix}"
                    archive.write(results / name, name)
    with zipfile.ZipFile(target.with_suffix(".partial")) as archive:
        if len(set(archive.namelist())) != len(rows) + 3 or archive.testzip():
            raise ValueError("Incomplete AMAP archive")
    target.with_suffix(".partial").replace(target)
    return rows


def baseline_plan(requested, all_models):
    """Expand fitting dependencies and include both readouts produced by SDCN."""
    selected = set(requested or all_models)
    if requested and set(requested) - (set(all_models) - {"SDCN-Q"}):
        raise ValueError("Select a training method. SDCN also produces SDCN-Q.")
    if selected.intersection({"DEC", "IDEC", "SDCN"}):
        selected.add("AE")
    if "SDCN" in selected:
        selected.add("SDCN-Q")
    return [m for m in all_models if m in selected]


def export_baselines(folder, dataset, seeds, models, mode, complete, dataset_hash):
    """Validate run identity and arrays, then publish only complete graph archives."""
    base = folder / mode
    rows, files = [], []
    for seed in seeds:
        for model in models:
            path = base / dataset / str(seed) / f"{model}.json"
            record = json.loads(path.read_text())
            meta = record["meta"]
            if (
                record["model"] != model
                or meta["dataset"] != dataset
                or meta["seed"] != seed
                or meta["config"]["smoke"] != (mode == "smoke")
                or meta["dataset_sha256"] != dataset_hash
                or meta["source"]
                != "0fb2ea2c87cbd5b07e5fd0e469d34c7bc3477938915e33b0928cb396cdf3614a"
            ):
                raise ValueError(f"Unexpected run at {path}")
            rows.append(
                dict(dataset=dataset, model=model, seed=seed, **record["scores"])
            )
            files.append((path, record["arrays_sha256"]))
    if complete:
        if (
            mode != "formal"
            or len(rows) != 110
            or len(set(models)) != 11
            or set(seeds) != set(range(10))
        ):
            raise ValueError("Expected 11 readouts for each of 10 seeds")
        target = folder / f"{dataset}.zip"
        partial = target.with_suffix(".partial")
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as archive:
            for path, digest in files:
                array = path.with_suffix(".npz")
                data = array.read_bytes()
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"Corrupt array at {array}")
                archive.write(path, path.relative_to(base))
                archive.writestr(array.relative_to(base).as_posix(), data)
        with zipfile.ZipFile(partial) as archive:
            if len(archive.namelist()) != 220 or archive.testzip():
                raise ValueError("Incomplete graph archive")
        partial.replace(target)
        print("Verified", len(rows), "readouts in", target)
    return rows


def train_baselines(root, folder, device, dataset, seeds, methods, mode):
    """Finish one graph before starting the next so completed archives remain available."""
    args = [
        "--offline",
        "--device",
        device,
        "--output",
        folder,
        "--datasets",
        dataset,
        "--seeds",
        *seeds,
        "--interval",
        50,
    ]
    if mode == "smoke":
        args.append("--smoke")
    if methods:
        args.extend(["--methods", *methods])
    run_module(root, "scripts.table3_run", *args)


def fit_comparison(root, destination, device, study, graphs, seeds, mode):
    """Keep predictions, histories and recalculated means together for this run."""
    folder, results = train_paired(
        root, destination, device, graphs, seeds, mode, study
    )
    rebuild({study: results}, folder / "tables")
    if study == "wiki":
        curves, geometry = wiki_diagnostics(folder, seeds)
        write_rows(folder / "accuracy_by_epoch.csv", curves)
        write_rows(folder / "cluster_geometry.csv", geometry)
        show_table("Fresh Wiki geometry", geometry)
        plot_accuracy(curves, folder)


def plot_accuracy(curves, folder):
    """Write an SVG using the actual observation epochs, including a one-step check."""
    points = []
    end = max(row["epoch"] for row in curves)
    for i, model in enumerate(("DFCN", "DCRN-A")):
        color = ("#1464ae", "#dc5800")[i]
        xy = [
            (60 + 560 * r["epoch"] / end, 320 - 3 * r["acc_pct"])
            for r in curves
            if r["model"] == model
        ]
        path = " ".join(f"{x},{y}" for x, y in xy)
        points.append(
            f'<polyline points="{path}" stroke="{color}" stroke-width="2" fill="none"/>'
        )
        points.append(
            f'<circle cx="{xy[-1][0]}" cy="{xy[-1][1]}" r="3" fill="{color}"/>'
        )
        points.append(f'<text x="{350 + 110 * i}" y="19" fill="{color}">{model}</text>')
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="660" height="365">'
        '<text x="5" y="15">ACC (%)</text><path d="M60 20V320H620" stroke="black" fill="none"/>'
        + "".join(
            f'<text x="22" y="{324 - 3 * t}">{t}</text>' for t in range(0, 101, 20)
        )
        + f'<text x="54" y="340">0</text><text x="600" y="340">{end}</text>'
        + '<text x="310" y="350">Epoch</text>'
        + "".join(points)
        + "</svg>"
    )
    (folder / "accuracy_by_epoch.svg").write_text(svg, encoding="utf-8")
    try:
        from IPython.display import SVG, display
    except ImportError:
        return

    display(SVG(svg))


def fit_components(root, destination, device, studies, selected, scope, mode):
    """Restrict each comparison to its own graphs, variants and matched seeds."""
    for name in selected:
        plan = studies[name]
        graphs = [d for d in plan["datasets"] if scope == "all" or d == scope]
        if not graphs:
            continue
        seeds = [0] if mode == "smoke" else plan["seeds"]
        rows = train_ablations(root, destination, device, name, graphs, seeds, mode)
        primary = [r for r in rows if r["model"] in plan["models"]]
        groups = {
            name: dict(
                rows=primary,
                datasets=graphs,
                seeds=seeds,
                models=plan["models"],
                references=plan["references"],
            )
        }
        if name == "propagation":
            view = studies["view"]
            paired = [d for d in graphs if d in view["datasets"]]
            if paired:
                subset = [s for s in seeds if s in view["seeds"]]
                matched = [
                    r
                    for r in rows
                    if r["dataset"] in paired
                    and r["model"] in view["models"]
                    and int(r["seed"]) in subset
                ]
                groups["view"] = dict(
                    rows=matched,
                    datasets=paired,
                    seeds=subset,
                    models=view["models"],
                    references=view["references"],
                )
            selection = [
                dict(r, model=label, acc=r[key])
                for r in rows
                if r["model"] == "DCRN-A"
                for label, key in (("final", "acc"), ("peak", "best_acc"))
            ]
            groups["selection"] = dict(
                rows=selection,
                datasets=graphs,
                seeds=seeds,
                models=["final", "peak"],
                metrics=["acc"],
                references={"peak": "final"},
            )
        rebuild(groups, destination / name / "tables")


def fit_interventions(root, destination, device, mode, plan):
    """Separate the two measurement times and recompute every matched effect."""
    rows = train_amap(root, destination, device, mode)
    seeds = list(range({"smoke": 1, "pilot": 3, "full": 10}[mode]))
    stages = {}
    for stage in ("joint", "final"):
        subset = [
            dict(r, model=r["arm"], dataset="amap") for r in rows if r["stage"] == stage
        ]
        stages[stage] = dict(
            rows=subset,
            datasets=["amap"],
            seeds=seeds,
            models=plan["models"],
            references=plan["references"],
        )
    folder = destination / "amap" / mode / "tables"
    rebuild(stages, folder)
    checkpoints = destination / "amap" / ("smoke" if mode == "smoke" else "formal")
    run_module(
        root,
        "scripts.table3_balance",
        "--new-checkpoints",
        checkpoints,
        "--seeds",
        *seeds,
        "--output",
        folder,
    )
    for name in ("branches", "fixed"):
        show_table("Fresh " + name, read_records(folder / f"{name}.csv"))


def fit_baselines(root, destination, device, graphs, seeds, methods, mode, plan):
    """Join the archived core only when the eleven new outputs are complete."""
    core = ["K-Means", "DFCN", "DCRN-A"]
    additional = [m for m in plan["models"] if m not in core]
    models = baseline_plan(methods, additional)
    complete = (
        mode == "formal" and models == additional and sorted(seeds) == list(range(10))
    )
    specs = json.loads((root / "configs/datasets.json").read_text())
    rows = []
    for graph in graphs:
        train_baselines(root, destination, device, graph, seeds, methods, mode)
        rows.extend(
            export_baselines(
                destination,
                graph,
                seeds,
                models,
                mode,
                complete,
                specs[graph]["sha256"],
            )
        )
    groups = {
        "additional": dict(rows=rows, datasets=graphs, models=models, seeds=seeds)
    }
    if complete:
        archived = [
            r for r in plan["rows"] if r["dataset"] in graphs and r["model"] in core
        ]
        groups["new_baselines_with_archived_core"] = dict(
            plan, rows=archived + rows, datasets=graphs
        )
    rebuild(groups, destination / mode / "tables")


def shared_wiki_history(folder, seeds, rows):
    """Read only fresh Wiki observations matched to the endpoints of this run."""
    from statistics import mean, pstdev

    peaks, curves, geometry = [], [], []
    endpoints = {(r["model"], int(r["seed"])): float(r["acc"]) for r in rows}
    epochs = None
    for model in ("DFCN", "DCRN-A"):
        records = []
        for seed in seeds:
            path = (
                folder / "runs/wiki" / str(seed) / f"seed-{seed}" / f"{model}.best.json"
            )
            record = json.loads(path.read_text())
            history = record["history"]
            times = [r["epoch"] for r in history]
            if epochs is None:
                epochs = times
            if (
                not times
                or times != epochs
                or record["model"] != model
                or record["seed"] != seed
                or record["dataset"] != "wiki"
                or history[-1]["acc"] != endpoints[model, seed]
            ):
                raise ValueError(f"Unexpected Wiki history in {path}")
            best = max(history, key=lambda r: r["acc"])
            peaks.append(
                dict(
                    dataset="wiki",
                    model=model,
                    seed=seed,
                    epoch=best["epoch"],
                    acc_pct=100 * best["acc"],
                )
            )
            records.append(record)
        for i, epoch in enumerate(epochs):
            curves.append(
                dict(
                    model=model,
                    epoch=epoch,
                    acc_pct=100 * mean(r["history"][i]["acc"] for r in records),
                )
            )
        for metric in ("silhouette", "davies_bouldin", "calinski_harabasz"):
            values = [r["internal"][metric] for r in records if metric in r["internal"]]
            geometry.append(
                dict(
                    model=model,
                    metric=metric,
                    n=len(values),
                    mean=mean(values) if values else None,
                    sd=pstdev(values) if values else None,
                )
            )
    return peaks, curves, geometry
