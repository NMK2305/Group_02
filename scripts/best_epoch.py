"""Chạy scripts.formal của nhánh feat/experiments và chấm thêm theo từng mốc bước fine-tune.

Chạy thay cho `python -m scripts.formal`, cùng tham số: `python -m scripts.best_epoch --study paper ...`.
Các notebook trong notebooks/kaggle gọi nó qua scripts/notebook_kit.py.

- Không sửa src/, nên mã băm frozen giữ nguyên. Việc chấm thêm chỉ mã hoá embedding sạch ở chế độ
  eval và không dùng bộ sinh ngẫu nhiên của torch, nên huấn luyện và điểm chính thức sau bước cuối
  không đổi (đã kiểm tra: trùng điểm chính thức; embedding chỉ lệch cỡ 1e-7, bằng mức lệch giữa hai
  lần chạy thường trên CPU).
- Mỗi BEST_EVERY bước (và ở bước cuối) chấm K-means như pipeline: 20 lần khởi tạo, cùng seed.
  "Epoch tốt nhất" là mốc có ACC cao nhất, tức là dùng nhãn để chọn, như mã gốc của tác giả. Đây là
  cách báo cáo lạc quan, chỉ để so với bài báo, không phải kết quả hợp lệ cho bài toán không giám sát.
- Ở bước cuối tính thêm ba độ đo không cần nhãn trên embedding cuối: Silhouette, Davies–Bouldin,
  Calinski–Harabasz.
- Ghi <mô hình>.best.json cạnh file kết quả chính thức của từng seed, và in đúng một dòng
  "RESULT ..." cho mỗi mô hình chạy xong.
"""

import json
import os
import sys
from pathlib import Path

import torch
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.train_dcrn as td
from scripts import formal
from scripts import run_dcrn as runner
from src.data import load_dataset
from src.evaluate import cluster_embeddings, evaluate_clustering

EVERY = int(os.environ.get("BEST_EVERY", "10"))
# PUBMED và CORAFULL (khoảng 20.000 nút) chấm thưa hơn để K-means không chiếm phần lớn thời gian.
LARGE = ("pubmed", "corafull")
LARGE_EVERY = int(os.environ.get("BEST_EVERY_LARGE", "50"))


def every():
    """Return the scoring interval for the dataset being trained.

    Returns:
        BEST_EVERY_LARGE for PUBMED and CORAFULL, BEST_EVERY otherwise.
    """
    return LARGE_EVERY if state.get("dataset") in LARGE else EVERY


state = {}


def capture(name, function, keep=None):
    """Wrap a function so that its result is kept in the shared state.

    Args:
        name: Key under which the result is stored.
        function: Function used inside src.train_dcrn.
        keep: Optional predicate (args, value) deciding whether to store.

    Returns:
        Wrapper with the same signature and return value.
    """
    def wrapped(*args, **kwargs):
        value = function(*args, **kwargs)
        if keep is None or keep(args, value):
            state[name] = value
        return value
    return wrapped


# Giữ lại các tensor mà train_dcrn tạo ra để mã hoá lại giống hệt bước cuối của nó.
td.graph_tensors = capture("tensors", td.graph_tensors)
td.mask_edges = capture("reduced", td.mask_edges)
td.ppr_diffusion = capture("diffused", td.ppr_diffusion)
td.adjacency_tensor = capture("masked", td.adjacency_tensor, lambda a, v: a[0] is state.get("reduced"))
td.DCRN = capture("model", td.DCRN)
original_train, original_run, original_seed = td.train_dcrn, runner.run, formal.run_seed


def run_seed(root, dataset, seed, *args, **kwargs):
    """Record the dataset labels, then call formal.run_seed unchanged.

    Args:
        root: Output root of the study.
        dataset: Dataset key.
        seed: Seed in 0-9.
        *args: Passed through to formal.run_seed.
        **kwargs: Passed through to formal.run_seed.

    Returns:
        The value returned by formal.run_seed.
    """
    graph = load_dataset(dataset, offline=True)
    state.update(dataset=dataset, labels=graph.labels, classes=graph.spec.classes)
    return original_seed(root, dataset, seed, *args, **kwargs)


def run(args, *, checkpoint=None, experiment=None):
    """Record the model name and output folder, then call run_dcrn.run unchanged.

    Args:
        args: Runner arguments.
        checkpoint: Shared joint checkpoint.
        experiment: Pipeline model name.

    Returns:
        The value returned by run_dcrn.run.
    """
    state.update(experiment=experiment, folder=Path(args.output))
    return original_run(args, checkpoint=checkpoint, experiment=experiment)


def internal_scores(z, predictions):
    """Compute label-free cluster quality on an embedding.

    Args:
        z: Node embeddings, shape (N, k).
        predictions: K-means cluster IDs, shape (N,).

    Returns:
        Dict with "silhouette", "davies_bouldin" and "calinski_harabasz",
        or an empty dict if fewer than two clusters were found.
    """
    if len(set(predictions)) < 2:
        return {}
    return dict(silhouette=float(silhouette_score(z, predictions)),
                davies_bouldin=float(davies_bouldin_score(z, predictions)),
                calinski_harabasz=float(calinski_harabasz_score(z, predictions)))


def train_dcrn(backbone, features, adjacency, *, seed, config, on_epoch=None, **kwargs):
    """Call src.train_dcrn and also score every few steps to find the best epoch.

    Training is unchanged: scoring uses a separate no-grad forward pass with
    the same clean inputs as the final evaluation, so the official endpoint is
    identical. Labels are used only for scoring.

    Args:
        backbone: Pretrained DFCN with initialized centers.
        features: Node features.
        adjacency: Raw adjacency.
        seed: Training seed, also used for K-means.
        config: DCRNConfig of the model.
        on_epoch: Original per-epoch callback, still called.
        **kwargs: Passed through to src.train_dcrn.

    Returns:
        The TrainingResult of src.train_dcrn. Also writes <model>.best.json
        (best and final scores, label-free scores, history) and prints one
        RESULT line.
    """
    for key in ("tensors", "reduced", "diffused", "masked", "model"):
        state.pop(key, None)
    two_views = config.variant not in td.SINGLE_VIEW
    history, internal = [], {}

    def score(epoch):
        model = state["model"]
        x, original = state["tensors"]
        training = model.training
        model.eval()
        with torch.no_grad():  # giống bước mã hoá cuối của train_dcrn: embedding sạch, giữ hai view
            if two_views:
                a, b = model.encode_views(x, state["masked"], x, state["diffused"])
                z = (a.z + b.z) / 2
            else:
                z = backbone.encode(x, original).z
        model.train(training)
        z = z.cpu().numpy()
        predictions = cluster_embeddings(z, state["classes"], seed)
        history.append(dict(epoch=epoch, **evaluate_clustering(state["labels"], predictions)))
        if epoch == config.epochs:
            internal.update(internal_scores(z, predictions))

    def observe(epoch, values):
        if on_epoch is not None:
            on_epoch(epoch, values)
        if epoch % every() == 0 or epoch == config.epochs:
            score(epoch)

    fit = original_train(backbone, features, adjacency, seed=seed, config=config, on_epoch=observe, **kwargs)
    best = max(history, key=lambda r: r["acc"])
    final = history[-1]
    model = state["experiment"] or config.variant
    path = state["folder"] / f"seed-{seed}" / f"{model}.best.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(dataset=state["dataset"], seed=seed, model=model, every=every(),
                                    best=best, final=final, internal=internal, history=history)) + "\n")
    line = lambda r: " ".join(f"{k.upper().replace('MACRO_F1', 'F1')} {100 * r[k]:.2f}"
                              for k in ("acc", "nmi", "ari", "macro_f1"))
    print(f"RESULT {state['dataset']} seed {seed} {model}: {line(final)} | epoch tốt nhất {best['epoch']}: "
          f"{line(best)}", flush=True)
    return fit


runner.train_dcrn = train_dcrn
runner.run = run
formal.run_seed = run_seed

if __name__ == "__main__":
    formal.main()
