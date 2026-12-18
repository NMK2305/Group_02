"""Launch the independent Table 3 training jobs, resuming only matching checkpoints."""

import argparse
import gc
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
import torch
from threadpoolctl import threadpool_limits

from baselines.train import ALL, Trial, diffusion, plan, sparse_tensor
from src.data import load_dataset, normalize_adjacency
from src.data.download import PROJECT, atomic_output
from src.metrics import evaluate_clustering

DATASETS = ("dblp", "acm", "cite", "amap", "pubmed", "corafull")
OUTPUT = Path("runs/table3/full")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint():
    """Identify the training and evaluation code independently of the Git working tree."""
    h = hashlib.sha256()
    paths = [PROJECT / "scripts/table3_run.py", PROJECT / "configs/datasets.json"]
    for package in ("src", "baselines"):
        paths.extend((PROJECT / package).rglob("*.py"))
    for f in sorted(paths):
        h.update(f.relative_to(PROJECT).as_posix().encode())
        h.update(bytes.fromhex(digest(f)))
    return h.hexdigest()


def identity(graph, seed, name, device, smoke, source):
    return dict(
        dataset=graph.spec.name,
        dataset_sha256=graph.spec.sha256,
        seed=seed,
        training_method=name,
        config=plan(name, graph.spec.name, smoke),
        source=source,
        device=device,
        torch=str(torch.__version__),
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        python=platform.python_version(),
        gpu=torch.cuda.get_device_name() if device == "cuda" else None,
    )


def outputs(name):
    return ("SDCN", "SDCN-Q") if name == "SDCN" else (name,)


def finished(folder, name, meta):
    """Require compatible metadata, recorded embeddings and a complete loss trace."""
    for model in outputs(name):
        report = folder / f"{model}.json"
        if not report.exists():
            return False
        r = json.loads(report.read_text())
        if (
            r["meta"] != meta
            or r["model"] != model
            or digest(folder / f"{model}.npz") != r["arrays_sha256"]
        ):
            raise ValueError(f"Changed run or archive at {report}")
        if not complete(r):
            raise ValueError(f"Incomplete training: {report}")
    return True


def complete(record):
    cfg = record["meta"]["config"]
    h = record["history"]
    stopped = (
        record["model"] == "MVGRL" and len(h) > 20 and min(h[-20:]) >= min(h[:-20])
    )
    return bool(
        h
        and np.isfinite(h).all()
        and (len(h) == cfg["epochs"] or (len(h) < cfg["epochs"] and stopped))
    )


def publish(trial, graph, folder, elapsed):
    """Score once after training and publish each JSON last as a completion marker."""
    for model, (embedding, ids) in trial.results().items():
        array = folder / f"{model}.npz"
        with atomic_output(array) as tmp, tmp.open("wb") as stream:
            np.savez_compressed(stream, embedding=embedding, assignments=ids)
        record = dict(
            meta=trial.meta,
            model=model,
            history=trial.history,
            seconds=elapsed,
            arrays_sha256=digest(array),
            scores=evaluate_clustering(graph.labels, ids),
            peak_bytes=torch.cuda.max_memory_allocated()
            if trial.device.type == "cuda"
            else None,
        )
        if not complete(record):
            raise ValueError("Incomplete trial")
        with atomic_output(folder / f"{model}.json") as tmp:
            tmp.write_text(json.dumps(record, allow_nan=False) + "\n")
        print(
            graph.spec.name,
            model,
            trial.seed,
            record["scores"],
            round(elapsed, 1),
            "seconds",
            flush=True,
        )


def run_dataset(root, dataset, seeds, methods, device, smoke, offline, interval):
    """Train a graph in seed order. Share only verified AE weights and PPR within a graph."""
    graph = load_dataset(dataset, offline=offline)
    x = torch.as_tensor(graph.features.toarray(), device=device)
    source = fingerprint()
    ppr = None
    for seed in seeds:
        folder = root / dataset / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        for name in methods:
            meta = identity(graph, seed, name, device, smoke, source)
            if finished(folder, name, meta):
                continue
            print("Starting", dataset, seed, name, flush=True)
            path = folder / f"{name}.pt"
            ae = None
            if name in ("DEC", "IDEC", "SDCN"):
                saved = torch.load(
                    folder / "AE.weights.pt", map_location="cpu", weights_only=True
                )
                if saved["meta"] != identity(graph, seed, "AE", device, smoke, source):
                    raise ValueError("Unmatched AE")
                ae = saved["weights"]
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            if name == "MVGRL" and ppr is None:
                ppr = diffusion(
                    sparse_tensor(
                        normalize_adjacency(graph.adjacency, "symmetric"), device
                    ),
                    device,
                )
            trial = Trial(
                name, x, graph.adjacency, graph.spec.classes, meta, path, ae, ppr
            )
            trial.train(interval)
            if name == "AE":
                with atomic_output(folder / "AE.weights.pt") as tmp:
                    torch.save(
                        dict(meta=meta, weights=trial.net["ae"].state_dict()), tmp
                    )
            publish(trial, graph, folder, trial.elapsed)
            # Epoch recovery files contain optimizer states. Endpoints retain embeddings.
            path.unlink(missing_ok=True)
            del trial, ae
            gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(10))
    parser.add_argument("--methods", nargs="+", choices=ALL)
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--interval", type=int, default=10)
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("Interval must be positive")
    methods = set(args.methods or ALL)
    if methods.intersection({"DEC", "IDEC", "SDCN"}):
        methods.add("AE")
    root = args.output / ("smoke" if args.smoke else "formal")
    with threadpool_limits(limits=1):
        torch.set_num_threads(2)
        for dataset in args.datasets:
            run_dataset(
                root,
                dataset,
                args.seeds or ([0] if args.smoke else range(10)),
                [m for m in ALL if m in methods],
                args.device,
                args.smoke,
                args.offline,
                args.interval,
            )


if __name__ == "__main__":
    main()
