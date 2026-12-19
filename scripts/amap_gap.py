"""Controlled AMAP diagnostics. Never write to the formal experiment tree."""

import argparse
import csv
import hashlib
import json
import platform
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import sklearn
import torch
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from src.data import load_dataset
from src.data.download import PROJECT, atomic_output
from src.evaluate import cluster_embeddings
from src.metrics import METRICS, evaluate_clustering
from src.models import DFCN
from src.stopping import csv_text
from src.train import (
    graph_tensors,
    initialize_centers,
    load_pretrained,
    revised_dblp,
    train_dfcn,
)
from src.train_dcrn import DCRNConfig, train_dcrn

WEIGHT_SHA = "799a264d2d75624b932bdb87cdc4b90323642799b5033d53ce0c20927183defd"
BASE = PROJECT / "results/table3"
DEFAULT = PROJECT / "runs/amap-gap"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def author_model(path, n, device):
    """Transfer only keys actually loaded by upstream utils.load_pretrain_parameter."""
    if sha(path) != WEIGHT_SHA:
        raise ValueError("Unexpected upstream weights")
    state = torch.load(path, map_location="cpu", weights_only=True)
    _, options = revised_dblp(n)
    model = DFCN(100, 8, **options)
    mapped = {"fusion.alpha": state["a"], "fusion.graph_weight": state["b"]}
    for side, prefix, last, first in [
        ("encoder", "enc", "z_layer", 1),
        ("decoder", "dec", "x_bar_layer", 4),
    ]:
        for i in range(4):
            src = f"{prefix}_{i + 1}" if i < 3 else last
            for key in ("weight", "bias"):
                mapped[f"ae.{side}.{2 * i}.{key}"] = state[f"ae.{side}.{src}.{key}"]
        for i in range(3):
            mapped[f"igae.{side}.layers.{i}.weight"] = state[
                f"gae.{side}.gnn_{first + i}.weight"
            ]
    # Upstream ignores gamma, log_vars, cluster_layer. Its attention scalar starts at 0.
    mapped["fusion.beta"] = torch.zeros_like(model.fusion.beta)
    mapped["centers"] = torch.zeros_like(model.centers)
    model.load_state_dict(mapped, strict=True)
    return model.to(device).eval()


def features(raw, seed):
    return np.ascontiguousarray(
        PCA(n_components=100, random_state=seed).fit_transform(raw), dtype=np.float32
    )


@torch.no_grad()
def calibrate(model, x, a):
    z = model.encode(x, a)
    ratio = float(z.z_ae.norm(dim=1).mean() / z.z_igae.norm(dim=1).mean())
    if not 0 < ratio < float("inf"):
        raise ValueError("Invalid fusion scale")

    # Scale only the graph branch at fusion, keeping the original KL and decoder inputs.
    def scale(module, args):
        ae, graph, adj = args
        return ae, graph * ratio, adj

    model.fusion.register_forward_pre_hook(scale)
    return ratio


def score(z, g, seed):
    ids = cluster_embeddings(z, g.spec.classes, seed, n_init=20)
    return ids, evaluate_clustering(g.labels, ids)


def write_csv(path, rows):
    with atomic_output(path) as f:
        f.write_text(csv_text(rows))


@torch.no_grad()
def probe(g, raw, weights):
    """No optimization. Apply matched readouts to the saved weights."""
    original = PROJECT / "runs/table3/original"
    pins = json.loads((BASE / "original/manifest.json").read_text())["files"]
    with (BASE / "diagnostics/amap.csv").open() as f:
        control = {
            int(v["seed"]): v for v in csv.DictReader(f) if v["stage"] == "fused"
        }
    rows = []
    for seed in range(10):
        path = original / f"runs/amap/{seed}/seed-{seed}/joint.pt"
        digest = sha(path)
        if (
            pins[str(path.relative_to(original))] != digest
            or digest != control[seed]["checkpoint_sha256"]
        ):
            raise ValueError(path)
        pca = features(raw, seed)
        for kind, x in [("raw", raw), ("pca100", pca)]:
            _, scores = score(x, g, seed)
            rows.append(
                dict(
                    seed=seed,
                    weights="none",
                    features=kind,
                    graph="none",
                    scale=1.0,
                    checkpoint="",
                    **scores,
                )
            )
        for name, model, x, ck in [
            ("own", load_pretrained(path), raw, digest),
            ("author", author_model(weights, len(raw), "cpu"), pca, WEIGHT_SHA),
        ]:
            for mode in ("symmetric", "row"):
                xt, adj = graph_tensors(x, g.adjacency, normalization=mode)
                z = model.encode(xt, adj).z.numpy()
                _, scores = score(z, g, seed)
                if (
                    name == "own"
                    and mode == "symmetric"
                    and any(
                        abs(scores[k] - float(control[seed][k])) > 1e-7 for k in METRICS
                    )
                ):
                    raise ValueError("Fixed-weight control mismatch")
                rows.append(
                    dict(
                        seed=seed,
                        weights=name,
                        features="raw" if name == "own" else "pca100",
                        graph=mode,
                        scale=1.0,
                        checkpoint=ck,
                        **scores,
                    )
                )
        print(seed, [round(100 * r["acc"], 2) for r in rows[-6:]], flush=True)
    write_csv(BASE / "analysis/amap_probes.csv", rows)


# Each contrast is computed against an explicitly matched reference using the same seed.
# row_normalization modifies pretraining and center initialization only. Fine-tuning stays frozen.
# name: (PCA, row, balance at handoff, upstream weights, reference)
ARMS = {
    "control": (False, False, False, False, None),
    "balanced_fusion": (False, False, True, False, "control"),
    "pca": (True, False, False, False, "control"),
    "row_normalization": (False, True, False, False, "control"),
    "pca_row_normalization": (True, True, False, False, "pca"),
    "published_weights": (True, True, False, True, "pca_row_normalization"),
    "pca_row_balanced": (True, True, True, False, "pca_row_normalization"),
}


def provenance(device, g, smoke):
    code = hashlib.sha256()
    for p in sorted(
        [
            *list((PROJECT / "src").rglob("*.py")),
            Path(__file__).resolve(),
            PROJECT / "configs/datasets.json",
        ]
    ):
        code.update(p.relative_to(PROJECT).as_posix().encode())
        code.update(bytes.fromhex(sha(p)))
    return dict(
        source=code.hexdigest(),
        data=g.spec.sha256,
        smoke=smoke,
        device=device,
        gpu=torch.cuda.get_device_name() if device == "cuda" else None,
        torch=str(torch.__version__),
        python=platform.python_version(),
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        author_sha256=WEIGHT_SHA,
    )


def record(path, obj):
    with atomic_output(path) as f:
        f.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def prepare(g, x, mode, seed, device, folder, smoke):
    cfg, kwargs = revised_dblp(len(x))
    cfg = replace(cfg, normalization=mode, finetune_epochs=0)
    if smoke:
        cfg = replace(cfg, pretrain_epochs=1, joint_epochs=1)
    name = f"joint-{x.shape[1]}-{mode}"
    path = folder / (name + ".pt")
    receipt = folder / (name + ".json")
    meta = dict(
        seed=seed, config=asdict(cfg), features=hashlib.sha256(x.tobytes()).hexdigest()
    )
    if receipt.exists():
        if json.loads(receipt.read_text()) != dict(meta, sha256=sha(path)):
            raise ValueError(f"Changed checkpoint or features: {path}")
    else:
        print("Pretraining", seed, name, flush=True)
        with atomic_output(path) as tmp:
            train_dfcn(
                x,
                g.adjacency,
                g.spec.classes,
                seed=seed,
                config=cfg,
                model_kwargs=kwargs,
                device=device,
                pretrained_path=tmp,
            )
        record(receipt, dict(meta, sha256=sha(path)))
    return path


def run_arm(g, x, seed, name, weights, device, folder, smoke):
    pca, row, balance, upstream, reference = ARMS[name]
    mode = "row" if row else "symmetric"
    checkpoint = (
        weights if upstream else prepare(g, x, mode, seed, device, folder, smoke)
    )
    if upstream and sha(checkpoint) != WEIGHT_SHA:
        raise ValueError("Wrong AMAP weights")
    cfg = DCRNConfig(lr=1e-3, epochs=1 if smoke else 400)
    meta = dict(
        seed=seed,
        arm=name,
        reference=reference,
        pca100=pca,
        pretraining_normalization=mode,
        balance=balance,
        upstream=upstream,
        checkpoint=sha(checkpoint),
        config=asdict(cfg),
        features=hashlib.sha256(x.tobytes()).hexdigest(),
    )
    endpoint = folder / (name + ".json")
    archive = folder / (name + ".npz")
    if not endpoint.exists():
        model = (
            author_model(weights, len(x), device)
            if upstream
            else load_pretrained(checkpoint, device=device)
        )
        xt, a = graph_tensors(x, g.adjacency, device=device, normalization=mode)
        scale = calibrate(model, xt, a) if balance else 1.0
        # All arms initialize centers on their own uncorrupted start representation.
        if balance or upstream:
            initialize_centers(model, xt, a, revised_dblp(len(x))[0], seed=seed)
        with torch.no_grad():
            start = model.encode(xt, a).z.cpu().numpy()

        def progress(i, values):
            if i == 1 or i % 100 == 0:
                print(f"{seed} {name} epoch {i} loss {values['total']:.5g}", flush=True)

        fit = train_dcrn(
            model, x, g.adjacency, seed=seed, config=cfg, on_epoch=progress
        )
        arrays = {}
        scores = {}
        for stage, z in [("joint", start), ("final", fit.embedding)]:
            ids, scores[stage] = score(z, g, seed)
            arrays[stage] = z
            arrays[stage + "_ids"] = ids
        with atomic_output(archive) as tmp, tmp.open("wb") as f:
            np.savez_compressed(f, **arrays)
        record(
            endpoint,
            dict(
                meta=meta,
                scale=scale,
                scores=scores,
                losses=fit.loss_history,
                arrays_sha256=sha(archive),
            ),
        )
    result = json.loads(endpoint.read_text())
    if (
        result["meta"] != meta
        or result["arrays_sha256"] != sha(archive)
        or any(
            len(result["losses"][k]) != cfg.epochs
            or not np.isfinite(result["losses"][k]).all()
            for k in (
                "total",
                "sample",
                "feature",
                "propagation",
                "kl",
                "reconstruction",
            )
        )
    ):
        raise ValueError(f"Incompatible or corrupted result: {endpoint}")
    with np.load(archive, allow_pickle=False) as data:
        for stage in ("joint", "final"):
            values = evaluate_clustering(g.labels, data[stage + "_ids"])
            if (
                data[stage].shape != (len(x), 20)
                or not np.isfinite(data[stage]).all()
                or any(
                    abs(values[k] - result["scores"][stage][k]) > 1e-8 for k in METRICS
                )
            ):
                raise ValueError(f"Invalid scores: {archive}")
    print(
        f"Checked {seed} {name}: ACC {100 * result['scores']['joint']['acc']:.2f} -> {100 * result['scores']['final']['acc']:.2f}",
        flush=True,
    )
    return result


def summarize(records):
    rows = []
    for arm, (*_, ref) in ARMS.items():
        seeds = sorted(s for s, n in records if n == arm)
        if not seeds:
            continue
        for stage in ("joint", "final"):
            for metric in METRICS:

                def values(name):
                    return [
                        100 * records[s, name]["scores"][stage][metric] for s in seeds
                    ]

                scores = values(arm)
                row = dict(
                    arm=arm,
                    stage=stage,
                    metric=metric,
                    n=len(seeds),
                    mean_pct=mean(scores),
                    sd_pct=pstdev(scores),
                    reference=ref,
                    delta_pp=None,
                    wins=None,
                )
                if ref:
                    delta = [x - y for x, y in zip(scores, values(ref), strict=True)]
                    row.update(delta_pp=mean(delta), wins=sum(d > 0 for d in delta))
                rows.append(row)
    return rows


def study(g, raw, weights, root, seeds, device, smoke=False):
    root = root / ("smoke" if smoke else "formal")
    meta = provenance(device, g, smoke)
    path = root / "environment.json"
    if path.exists() and json.loads(path.read_text()) != meta:
        raise ValueError(
            "Use the original GPU and software versions or a new output folder."
        )
    record(path, meta)
    records = {}
    rows = []
    for seed in seeds:
        pca = features(raw, seed)
        for arm, settings in ARMS.items():
            r = run_arm(
                g,
                pca if settings[0] else raw,
                seed,
                arm,
                weights,
                device,
                root / str(seed),
                smoke,
            )
            records[seed, arm] = r
            for stage in ("joint", "final"):
                rows.append(
                    dict(
                        seed=seed,
                        arm=arm,
                        stage=stage,
                        scale=r["scale"],
                        **r["scores"][stage],
                    )
                )
    write_csv(root / "scores.csv", rows)
    write_csv(root / "summary.csv", summarize(records))
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT)
    p.add_argument(
        "--weights",
        type=Path,
        default=PROJECT / "data/weights/amap_pretrain.pkl",
    )
    p.add_argument(
        "--mode", choices=("probe", "pilot", "full", "smoke"), default="probe"
    )
    p.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    opts = p.parse_args()
    with threadpool_limits(limits=1):
        torch.set_num_threads(2)
        g = load_dataset("amap", offline=True)
        raw = g.features.toarray()
        if opts.mode == "probe":
            probe(g, raw, opts.weights)
            return
        seeds = range(dict(smoke=1, pilot=3, full=10)[opts.mode])
        study(g, raw, opts.weights, opts.out, seeds, opts.device, opts.mode == "smoke")


if __name__ == "__main__":
    main()
