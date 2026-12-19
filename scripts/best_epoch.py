"""DCRN cho các notebook 02–05: cài theo mô tả của bài báo, chỗ bài báo im lặng thì theo mã gốc.

Chạy: `python -m scripts.best_epoch --study paper --datasets dblp --seeds 0 1 --device cuda --output OUT`.
Các notebook trong notebooks/kaggle gọi nó qua scripts/notebook_kit.py.

Notebook 01 không dùng file này. File chỉ dùng lại các khối có sẵn trong src/ (tải dữ liệu, backbone
DFCN, nhiễu, khuếch tán PPR, các hàm loss, K-means và độ đo) và không sửa src/, nên mã băm frozen mà
notebook 01 kiểm tra giữ nguyên.

Quy tắc: điểm nào bài báo nêu rõ thì làm theo bài báo (BB); điểm nào bài báo không nói thì tự viết
lại theo mã gốc của tác giả (MG, yueliu1999/DCRN và mã pretrain đi kèm).

- Đầu vào (MG): PCA 50 chiều cho DBLP, 100 chiều cho các tập khác.
- Ã = D⁻¹(A + I) chuẩn hoá theo hàng (BB), dùng cho IGAE, mục tiêu tái tạo và L_R.
- Pretrain một lần cho mỗi tập, seed 1 (MG): AE 100 epoch, batch 256, loss 10·MSE; IGAE 50 epoch trên
  A thô, MSE(Ẑ, AX) + 0.1·MSE(Â, A); pretrain chung 100 epoch (BB) với
  MSE(X̂, X) + 0.1·MSE(Ẑ, ÃX) + 0.01·MSE(Â, Ã) + 0.1·MSE(Z_AE, Z_IGAE) (hệ số theo MG).
- Mỗi seed: K-means (20 lần khởi tạo) trên embedding sạch để lấy tâm cụm.
- Bỏ cạnh: độ tương đồng cosine (BB) trên embedding IGAE sạch; với mỗi nút i bỏ liên kết tới
  round(0.1·N) nút ít tương đồng nhất (MG). Aᵐ = D^-½(A⊙M + I)D^-½ (BB).
  Random-10 bỏ đúng số liên kết đó nhưng chọn ngẫu nhiên.
- Aᵈ = PPR trên D^-½(A + I)D^-½, α = 0.2 (0.1 cho PUBMED) (BB).
- Hai view (X⊙N₁, Aᵐ) và (X⊙N₂, Aᵈ), N ~ N(1, 0.1) (BB). Mỗi view mã hoá bằng cùng một backbone;
  L_N và L_F tính trên embedding hợp nhất của từng view, Z = ½(Z^v1 + Z^v2) (BB).
- L_N, L_F = trung bình (S_ii − 1)² + trung bình S_ij² ngoài đường chéo (MG). Readout: K khối nút
  liên tiếp, khối cuối nhận phần dư (MG).
- L_R = JSD(Z, ÃZ) (BB). Decoder chạy trên Aᵈ (MG). L_REC = MSE(X̂, X) + MSE(Ẑ, ÃX) + 0.1·MSE(Â, Ã).
- L = L_N + L_F + γL_R + L_REC + λL_KL, γ = 1e3, λ = 10, Adam, 400 epoch, lr theo tập (BB).
- Điểm chính thức: K-means trên Z của lượt huấn luyện thứ 400 (BB về thời điểm, MG về embedding).
  Thêm "epoch tốt nhất": chấm mỗi BEST_EVERY epoch và lấy mốc có ACC cao nhất, như mã gốc báo cáo.
  Cách này dùng nhãn để chọn epoch, chỉ để so với bài báo.

Mỗi mô hình ghi <mô hình>.json (điểm cuối, lịch sử loss) và <mô hình>.best.json (điểm tốt nhất,
lịch sử điểm, độ đo không cần nhãn) trong runs/<tập>/<seed>/seed-<seed>/, rồi in một dòng "RESULT".
Các bảng tổng hợp (<study>.csv, pairs.csv, endpoints.csv) dùng lại scripts.formal.summarize.

Biến thể kiểm chứng DCRN-A-V (chỉ chạy khi gọi --models DCRN-A-V, mục 5 của notebook 02): giống hệt
DCRN-A, trừ L_R tính riêng cho từng view trên đồ thị của chính view đó,
½[JSD(Z^v1, AᵐZ^v1) + JSD(Z^v2, AᵈZ^v2)], thay cho JSD(Z, ÃZ) trên Z hợp nhất. Mã gốc cũng tính L_R
theo từng view với đồ thị của view (trên các lớp IGAE). Mục đích: kiểm tra giả thuyết DCRN-A sụp trên
DBLP và AMAP vì L_R trên Ã mâu thuẫn với hai view dùng Aᵐ và Aᵈ.

Ablation tự thiết kế (notebook 04): cách bỏ cạnh của mã gốc gần như không bỏ liên kết nào
(DBLP 0/7.056, ACM 1/26.256), nên DCRN-A và Random-10 trùng nhau. Hai mô hình thêm theo cách hiểu thứ
hai của câu "the lowest 10% linkage relation would be manually removed": bỏ 10% số cạnh đang có.
Edge-10 bỏ 10% số cạnh (vô hướng) có cosine thấp nhất giữa hai đầu mút; Random-E10 bỏ ngẫu nhiên đúng
số cạnh đó. Đồ thị sau khi bỏ vẫn đối xứng. Mọi thứ khác giống DCRN-A của cùng seed.
"""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import formal
from scripts import run_dcrn as runner
from src.augmentations import corrupt_features, ppr_diffusion
from src.data import DATASETS, load_dataset
from src.data.download import PROJECT, atomic_output
from src.diagnostics import _digest
from src.evaluate import cluster_embeddings, evaluate_clustering
from src.losses import soft_assignments, target_distribution, triplet_kl
from src.losses.dicr import correlation_loss, propagation_loss
from src.losses.reconstruction import graph_losses
from src.models import DFCN
from src.models.dfcn import Embeddings
from src.train import _step, adjacency_tensor, revised_dblp
from src.train_dcrn import SINGLE_VIEW, VARIANTS

PIPELINE = "aligned-v1"
# Biến thể kiểm chứng: DCRN-A với L_R theo từng view. Thêm vào bảng tên mô hình của formal trong
# tiến trình này (không sửa scripts/formal.py), nhưng không thêm vào STUDIES nên s.train() không chạy nó.
VIEW = "DCRN-A-V"
formal.MODELS[VIEW] = "Baseline-P-D"
# Ablation tự thiết kế: bỏ đúng 10% số cạnh, theo cosine (EDGE) hoặc ngẫu nhiên (EDGE_RANDOM). Thêm vào
# study custom trong tiến trình này; scripts/formal.py và notebook 01 không đổi.
EDGE, EDGE_RANDOM = "Edge-10", "Random-E10"
formal.MODELS[EDGE] = formal.MODELS[EDGE_RANDOM] = "Baseline-P-D"
formal.STUDIES["custom"] = (formal.STUDIES["custom"][0], (*formal.STUDIES["custom"][1], EDGE, EDGE_RANDOM))
SEEDS = formal.SEEDS
PRETRAIN_SEED = 1
SCHEDULE = dict(ae=100, igae=50, joint=100, finetune=400)
SMOKE = dict(ae=1, igae=1, joint=1, finetune=2)
LAMBDA, GAMMA, NOISE, EDGE_DROP = 10.0, 1e3, 0.1, 0.1
EVERY = int(os.environ.get("BEST_EVERY", "10"))
# PUBMED và CORAFULL (khoảng 20.000 nút) chấm thưa hơn để K-means không chiếm phần lớn thời gian.
LARGE = ("pubmed", "corafull")
LARGE_EVERY = int(os.environ.get("BEST_EVERY_LARGE", "50"))


def every(dataset):
    """Return the scoring interval of one dataset.

    Args:
        dataset: Dataset key.

    Returns:
        BEST_EVERY_LARGE for PUBMED and CORAFULL, BEST_EVERY otherwise.
    """
    return LARGE_EVERY if dataset in LARGE else EVERY


# ---------------------------------------------------------------------------- dữ liệu và đồ thị
def input_features(graph):
    """Project the loader's attributes with PCA, as in the authors' preprocessing.

    Args:
        graph: Loaded dataset.

    Returns:
        Float32 array of shape (N, 50) for DBLP and (N, 100) otherwise.
    """
    width = 50 if graph.spec.name == "dblp" else 100
    x = graph.features.toarray().astype("float64")
    return PCA(width, random_state=0).fit_transform(x).astype("float32")


def sparse_tensor(matrix, device):
    """Convert a SciPy matrix to a coalesced float32 sparse COO tensor.

    Args:
        matrix: SciPy sparse matrix, shape (N, N).
        device: Torch device name.

    Returns:
        Sparse COO tensor on device.
    """
    coo = sparse.coo_matrix(matrix)
    index = torch.as_tensor(np.vstack((coo.row, coo.col)), dtype=torch.long)
    values = torch.as_tensor(coo.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(index, values, coo.shape, check_invariants=False).coalesce().to(device)


def symmetric_with_loops(graph):
    """Return D^-1/2 (G + I) D^-1/2 with D from the row sums of G + I (equation 2).

    Args:
        graph: Possibly asymmetric binary adjacency without self-loops.

    Returns:
        Normalized CSR matrix.
    """
    looped = sparse.csr_matrix(graph, dtype=np.float64) + sparse.identity(graph.shape[0], format="csr")
    scale = 1 / np.sqrt(np.asarray(looped.sum(axis=1)).ravel())
    return sparse.diags(scale) @ looped @ sparse.diags(scale)


class Graphs:
    """Graph operators shared by every seed and model of one dataset.

    Attributes:
        adjacency: Raw binary adjacency (CSR, no self-loops).
        raw: Raw adjacency as a sparse tensor, used by IGAE pretraining.
        row: Ã = D⁻¹(A + I), row-normalized sparse tensor.
        diffused: Dense PPR diffusion matrix Aᵈ.
    """

    def __init__(self, adjacency, alpha, device):
        self.adjacency = sparse.csr_matrix(adjacency, dtype=np.float32)
        self.raw = sparse_tensor(self.adjacency, device)
        self.row = adjacency_tensor(self.adjacency, device=device, normalization="row")
        symmetric = adjacency_tensor(self.adjacency, device=device, normalization="symmetric")
        self.diffused = ppr_diffusion(symmetric, alpha)


def drop_edges(adjacency, z_igae, fraction, *, random=False, seed=0):
    """Remove each node's links to its least cosine-similar nodes.

    For every node i, the round(fraction * N) nodes with the lowest cosine
    similarity to i are found, and the links from i to those nodes are removed.
    With random=True the same number of links is removed uniformly instead.

    Args:
        adjacency: Raw binary adjacency (CSR), shape (N, N).
        z_igae: Clean IGAE embedding used for the similarity, shape (N, k).
        fraction: Share of nodes considered dissimilar per row.
        random: Remove the same number of links chosen at random.
        seed: Seed for the random control.

    Returns:
        Tuple (graph, removed): the masked adjacency A ⊙ M (CSR, possibly
        asymmetric) and the number of removed directed links.
    """
    n = adjacency.shape[0]
    k = int(round(fraction * n))
    rows, cols = adjacency.nonzero()
    removed = np.zeros(len(rows), dtype=bool)
    if k:
        unit = F.normalize(z_igae, dim=1)
        for start in range(0, n, 2048):
            stop = min(n, start + 2048)
            lowest = (unit[start:stop] @ unit.T).topk(k, dim=1, largest=False).indices
            flag = torch.zeros(stop - start, n, dtype=torch.bool, device=unit.device)
            flag.scatter_(1, lowest, True)
            chosen = (rows >= start) & (rows < stop)
            r = torch.as_tensor(rows[chosen] - start, device=unit.device)
            c = torch.as_tensor(cols[chosen], device=unit.device)
            removed[chosen] = flag[r, c].cpu().numpy()
    count = int(removed.sum())
    if random:
        removed[:] = False
        removed[np.random.default_rng(seed).choice(len(rows), count, replace=False)] = True
    keep = ~removed
    graph = sparse.csr_matrix((np.ones(keep.sum(), np.float32), (rows[keep], cols[keep])), shape=(n, n))
    return graph, count


def drop_edge_share(adjacency, z_igae, fraction, *, random=False, seed=0):
    """Remove a share of the existing edges: the least cosine-similar ones, or random ones.

    Each undirected edge {i, j} is scored by the cosine similarity of the
    clean IGAE embeddings of i and j, and the round(fraction * E) edges with
    the lowest score are removed in both directions. With random=True the
    same number of edges is removed uniformly instead.

    Args:
        adjacency: Raw binary symmetric adjacency (CSR, no self-loops), shape (N, N).
        z_igae: Clean IGAE embedding used for the similarity, shape (N, k).
        fraction: Share of undirected edges to remove.
        random: Remove the same number of edges at random.
        seed: Seed for the random control.

    Returns:
        Tuple (graph, removed): the symmetric masked adjacency (CSR) and the
        number of removed directed links (twice the removed edges).
    """
    n = adjacency.shape[0]
    upper = sparse.triu(adjacency, k=1).tocoo()
    rows, cols = upper.row, upper.col
    count = int(round(fraction * len(rows)))
    if random:
        drop = np.random.default_rng(seed).choice(len(rows), count, replace=False)
    else:
        unit = F.normalize(z_igae, dim=1)
        score = torch.cat([(unit[torch.as_tensor(rows[i:i + 65536], device=unit.device)]
                            * unit[torch.as_tensor(cols[i:i + 65536], device=unit.device)]).sum(1)
                           for i in range(0, len(rows), 65536)])
        drop = torch.argsort(score, stable=True)[:count].cpu().numpy()
    keep = np.ones(len(rows), dtype=bool)
    keep[drop] = False
    r, c = rows[keep], cols[keep]
    graph = sparse.csr_matrix((np.ones(2 * len(r), np.float32), (np.r_[r, c], np.r_[c, r])), shape=(n, n))
    return graph, 2 * count


def readout(z, groups):
    """Average K contiguous blocks of nodes; the last block takes the remainder.

    Args:
        z: Node embeddings, shape (N, d).
        groups: Number of blocks K, 1 <= K <= N.

    Returns:
        Cluster-level embedding, shape (d, K).
    """
    step = len(z) // groups
    blocks = [z[i * step:(i + 1) * step] for i in range(groups - 1)] + [z[(groups - 1) * step:]]
    return torch.stack([block.mean(0) for block in blocks], dim=1)


# ---------------------------------------------------------------------------- pretrain
def build_model(input_dim, classes, nodes, device):
    """Build the DFCN backbone with the authors' layer sizes.

    Args:
        input_dim: Feature width after PCA.
        classes: Number of clusters.
        nodes: Number of nodes, for node-specific fusion weights.
        device: Torch device name.

    Returns:
        DFCN with AE 128-256-512-20 (LeakyReLU 0.2), IGAE 128-256-20 (tanh) and
        per-node fusion weights.
    """
    _, options = revised_dblp(nodes)
    return DFCN(input_dim, classes, latent_dim=20, block_size=1024, **options).to(device)


def pretrain(x, graphs, classes, epochs, device):
    """Pretrain AE, then IGAE, then both jointly, as in the authors' release.

    Args:
        x: Input features on device, shape (N, d).
        graphs: Graph operators of the dataset.
        classes: Number of clusters.
        epochs: Dict with "ae", "igae" and "joint" epoch counts.
        device: Torch device name.

    Returns:
        Tuple (model, losses): the pretrained DFCN and the per-epoch loss of
        each stage.
    """
    torch.manual_seed(PRETRAIN_SEED)
    np.random.seed(PRETRAIN_SEED)
    model = build_model(x.shape[1], classes, len(x), device)
    losses = dict(ae=[], igae=[], joint=[])

    optimizer = torch.optim.Adam(model.ae.parameters(), lr=1e-3)
    order = torch.Generator().manual_seed(PRETRAIN_SEED)
    for _ in range(epochs["ae"]):
        values = []
        for batch in torch.randperm(len(x), generator=order).split(256):
            features = x[batch.to(device)]
            _, x_hat = model.ae(features)
            values.append(_step(10 * F.mse_loss(x_hat, features), optimizer))
        losses["ae"].append(float(np.mean(values)))

    optimizer = torch.optim.Adam(model.igae.parameters(), lr=1e-3)
    for _ in range(epochs["igae"]):
        z, z_hat = model.igae(x, graphs.raw)
        weighted, structure = graph_losses(z, z_hat, x, graphs.raw, mean=True, sigmoid=True)
        losses["igae"].append(_step(weighted + 0.1 * structure, optimizer))

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs["joint"]):
        out = model(x, graphs.row)
        weighted, structure = graph_losses(out.z_igae, out.z_hat, x, graphs.row, mean=True, sigmoid=True)
        loss = (F.mse_loss(out.x_hat, x) + 0.1 * weighted + 0.01 * structure
                + 0.1 * F.mse_loss(out.z_ae, out.z_igae))
        losses["joint"].append(_step(loss, optimizer))
    return model, losses


def pretrained(root, dataset, x, graphs, classes, device, smoke):
    """Load the dataset's joint checkpoint, pretraining it on first use.

    Args:
        root: Output root of the study.
        dataset: Dataset key.
        x: Input features on device.
        graphs: Graph operators of the dataset.
        classes: Number of clusters.
        device: Torch device name.
        smoke: Use the short smoke schedule.

    Returns:
        Tuple (path, digest) of joint.pt and its SHA-256.

    Raises:
        ValueError: If a saved checkpoint comes from another setup or changed.
    """
    folder = root / "pretrain" / dataset
    path, receipt = folder / "joint.pt", folder / "joint.json"
    identity = dict(pipeline=PIPELINE, dataset=dataset, dataset_sha256=DATASETS[dataset].sha256,
                    seed=PRETRAIN_SEED, device=device, torch=str(torch.__version__), smoke=smoke,
                    epochs={k: v for k, v in (SMOKE if smoke else SCHEDULE).items() if k != "finetune"})
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if {k: saved.get(k) for k in identity} != identity or saved["sha256"] != _digest(path):
            raise ValueError(f"Pretrained checkpoint or runtime changed in {folder}")
        return path, saved["sha256"]
    print("Pretraining", dataset, flush=True)
    model, losses = pretrain(x, graphs, classes, identity["epochs"], device)
    folder.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as tmp:
        torch.save(model.state_dict(), tmp)
    digest = _digest(path)
    formal.save(receipt, dict(**identity, sha256=digest, losses=losses))
    return path, digest


# ---------------------------------------------------------------------------- fine-tune
def initialize(path, x, graphs, classes, seed, device):
    """Load the joint checkpoint and set the cluster centers with K-means.

    Args:
        path: joint.pt of the dataset.
        x: Input features on device.
        graphs: Graph operators of the dataset.
        classes: Number of clusters.
        seed: K-means random state.
        device: Torch device name.

    Returns:
        Tuple (state, z_igae): the initialized state dict and the clean IGAE
        embedding used for edge removal.
    """
    model = build_model(x.shape[1], classes, len(x), device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    with torch.no_grad():
        clean = model.encode(x, graphs.row)
    z = clean.z.cpu().numpy()
    labels = cluster_embeddings(z, classes, seed)
    centers = np.stack([z[labels == c].mean(0) for c in range(classes)])
    model.centers.data.copy_(torch.as_tensor(centers, device=device))
    return {k: v.clone() for k, v in model.state_dict().items()}, clean.z_igae


def finetune(model, x, graphs, masked, *, variant, lr, epochs, classes, labels, seed, interval,
             view_propagation=False):
    """Train one variant with equation 12 and score K-means along the way.

    Args:
        model: Initialized DFCN, updated in place.
        x: Clean input features on device, shape (N, d).
        graphs: Graph operators of the dataset.
        masked: Normalized edge-masked adjacency Aᵐ (unused by single-view variants).
        variant: Key of src.train_dcrn.VARIANTS.
        lr: Adam learning rate.
        epochs: Number of fine-tuning epochs.
        classes: Number of clusters.
        labels: Ground-truth labels, used only for scoring.
        seed: Seed for the feature noise and K-means.
        interval: Score every this many epochs, and at the last epoch.
        view_propagation: Compute L_R per view on that view's own graph
            (Aᵐ and Aᵈ) instead of on the fused Z with Ã (variant DCRN-A-V).

    Returns:
        Tuple (losses, history, final_z): per-epoch loss terms, the scores at
        each scored epoch and the fused embedding of the last training pass.
    """
    torch.manual_seed(seed)
    active = VARIANTS[variant]
    two_views = variant not in SINGLE_VIEW
    noise = torch.Generator(device=x.device).manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = {k: [] for k in ("total", "reconstruction", "kl", *active)}
    history = []
    for epoch in range(1, epochs + 1):
        terms = {}
        if two_views:
            a = model.encode(corrupt_features(x, NOISE, noise), masked)
            b = model.encode(corrupt_features(x, NOISE, noise), graphs.diffused)
            fused = Embeddings((a.z_ae + b.z_ae) / 2, (a.z_igae + b.z_igae) / 2, (a.z + b.z) / 2)
            out = model.decode(fused, graphs.diffused)
            if "sample" in active:
                terms["sample"] = correlation_loss(a.z, b.z)
            if "feature" in active:
                terms["feature"] = correlation_loss(readout(a.z, classes), readout(b.z, classes))
        else:
            out = model(x, graphs.row)
        if "propagation" in active and view_propagation and two_views:
            terms["propagation"] = (propagation_loss(a.z, masked) + propagation_loss(b.z, graphs.diffused)) / 2
        elif "propagation" in active:
            terms["propagation"] = propagation_loss(out.z, graphs.row)
        weighted, structure = graph_losses(out.z_igae, out.z_hat, x, graphs.row, mean=True, sigmoid=True)
        terms["reconstruction"] = F.mse_loss(out.x_hat, x) + weighted + 0.1 * structure
        with torch.no_grad():
            target = target_distribution(soft_assignments(out.z, model.centers))
        terms["kl"] = triplet_kl(out, model.centers, target, mean=True, mode="mixture")
        loss = (terms["reconstruction"] + LAMBDA * terms["kl"] + terms.get("sample", 0)
                + terms.get("feature", 0) + GAMMA * terms.get("propagation", 0))
        z = out.z.detach()
        losses["total"].append(_step(loss, optimizer))
        for name, value in terms.items():
            losses[name].append(value.item())
        if epoch % interval == 0 or epoch == epochs:
            predictions = cluster_embeddings(z.cpu().numpy(), classes, seed)
            history.append(dict(epoch=epoch, **evaluate_clustering(labels, predictions)))
    return losses, history, z.cpu().numpy()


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


# ---------------------------------------------------------------------------- chạy và lưu
def git_head():
    """Return the current commit, or an empty string outside a git checkout."""
    found = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT, capture_output=True, text=True)
    return found.stdout.strip()


def log(record, path, online):
    """Log one finished run to W&B once per destination and store its ID.

    Args:
        record: Endpoint record, as saved in path.
        path: Endpoint JSON file, rewritten with wandb_id and wandb_mode.
        online: Upload online (needs WANDB_API_KEY) instead of offline.

    Returns:
        None.
    """
    if record.get("wandb_mode") == "online" or (not online and record.get("wandb_id")):
        return
    if record.get("wandb_id"):
        record.setdefault("offline_wandb_id", record["wandb_id"])
    record["wandb_id"] = runner.log_run(record, online=online)
    record["wandb_mode"] = "online" if online else "offline"
    formal.save(path, record)


def result_line(scores):
    """Format the four scores of one evaluation in percent."""
    return " ".join(f"{label} {100 * scores[k]:.2f}" for k, label in
                    (("acc", "ACC"), ("nmi", "NMI"), ("ari", "ARI"), ("macro_f1", "F1")))


def run_dataset_seed(root, dataset, seed, models, device, smoke, wandb, online):
    """Train every requested model of one dataset and seed; finished ones are skipped.

    Args:
        root: Output root of the study.
        dataset: Dataset key.
        seed: Seed in 0-9.
        models: Pipeline model names (see scripts.formal.MODELS).
        device: "cpu" or "cuda".
        smoke: Use the short smoke schedule.
        wandb: Log runs to W&B.
        online: Upload to W&B online.

    Returns:
        None. Writes <model>.json and <model>.best.json per model.
    """
    directory = formal.folder(root, dataset, seed)
    todo = [m for m in models if not (directory / f"{m}.json").exists()]
    if todo:
        graph = load_dataset(dataset, offline=True)
        classes = graph.spec.classes
        alpha = 0.1 if dataset == "pubmed" else 0.2
        x = torch.as_tensor(input_features(graph), device=device)
        graphs = Graphs(graph.adjacency, alpha, device)
        path, digest = pretrained(root, dataset, x, graphs, classes, device, smoke)
        state, z_igae = initialize(path, x, graphs, classes, seed, device)
        schedule = SMOKE if smoke else SCHEDULE
        lr = runner.LEARNING_RATES[dataset]
        for name in todo:
            variant = formal.MODELS[name]
            random = name in (formal.RANDOM, EDGE_RANDOM)
            if name in (EDGE, EDGE_RANDOM):
                reduced, removed = drop_edge_share(graphs.adjacency, z_igae, EDGE_DROP, random=random, seed=seed)
            else:
                reduced, removed = drop_edges(graphs.adjacency, z_igae, EDGE_DROP, random=random, seed=seed)
            masked = sparse_tensor(symmetric_with_loops(reduced), device)
            model = build_model(x.shape[1], classes, len(x), device)
            model.load_state_dict(state)
            print("Starting", dataset, seed, name, flush=True)
            losses, history, z = finetune(model, x, graphs, masked, variant=variant, lr=lr,
                                          epochs=schedule["finetune"], classes=classes, labels=graph.labels,
                                          seed=seed, interval=every(dataset), view_propagation=name == VIEW)
            final = history[-1]
            best = max(history, key=lambda r: r["acc"])
            directory.mkdir(parents=True, exist_ok=True)
            formal.save(directory / f"{name}.best.json", dict(
                dataset=dataset, seed=seed, model=name, every=every(dataset), best=best, final=final,
                internal=internal_scores(z, cluster_embeddings(z, classes, seed)), history=history))
            config = dict(epochs=schedule["finetune"], lr=lr, gamma=GAMMA, kl_weight=LAMBDA, noise_std=NOISE,
                          edge_drop=EDGE_DROP, readout_k=classes, alpha=alpha, pretraining=schedule)
            formal.save(directory / f"{name}.json", dict(
                pipeline=PIPELINE, dataset=dataset, dataset_sha256=graph.spec.sha256, seed=seed,
                experiment=name, variant=variant, smoke=smoke, epoch=schedule["finetune"],
                correlation_mode="aligned", propagation_mode="views" if name == VIEW else "fused", gamma=GAMMA,
                edge_mode="random" if random else "similarity",
                edge_rule="edges" if name in (EDGE, EDGE_RANDOM) else "nodes", links_removed=removed,
                links_total=int(graphs.adjacency.nnz), config=config,
                checkpoint_sha256=digest, device=device, torch_version=str(torch.__version__),
                git_head=git_head(), scores={k: v for k, v in final.items() if k != "epoch"}, best=best,
                losses=losses, gradients=[]))
            print(f"RESULT {dataset} seed {seed} {name}: {result_line(final)} | epoch tốt nhất "
                  f"{best['epoch']}: {result_line(best)}", flush=True)
    if wandb:
        for name in models:
            path = directory / f"{name}.json"
            log(json.loads(path.read_text()), path, online)


def check(record, dataset, seed, model, smoke):
    """Reject a record from another pipeline, schedule or dataset, or an incomplete one.

    Args:
        record: Saved endpoint JSON.
        dataset: Expected dataset key.
        seed: Expected seed.
        model: Expected pipeline model name.
        smoke: Whether the record should come from a smoke run.

    Raises:
        ValueError: If the record does not match.
    """
    epochs = (SMOKE if smoke else SCHEDULE)["finetune"]
    expected = dict(pipeline=PIPELINE, dataset=dataset, dataset_sha256=DATASETS[dataset].sha256, seed=seed,
                    experiment=model, variant=formal.MODELS[model], smoke=smoke, epoch=epochs)
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"{dataset} {seed} {model}: unexpected {key}")
    terms = {"total", "reconstruction", "kl", *VARIANTS[expected["variant"]]}
    losses = record["losses"]
    if set(losses) != terms or any(len(v) != epochs or not all(map(math.isfinite, v)) for v in losses.values()):
        raise ValueError(f"{dataset} {seed} {model}: incomplete loss history")
    if not all(math.isfinite(record["scores"][k]) for k in ("acc", "nmi", "ari", "macro_f1")):
        raise ValueError(f"{dataset} {seed} {model}: invalid scores")


def read_runs(root, smoke):
    """Load and check every endpoint under root, in the format of scripts.formal.read_runs.

    Args:
        root: Output root of the study.
        smoke: Read smoke records instead of formal ones.

    Returns:
        Dict from (dataset, model, seed) to a flat row with identity fields
        and the four fractional scores.

    Raises:
        ValueError: If a record is invalid, or one dataset mixes runtimes or
            pretrained checkpoints.
    """
    runs = {}
    for dataset in DATASETS:
        setup = None
        for seed in SEEDS:
            for model in formal.MODELS:
                path = formal.folder(root, dataset, seed) / f"{model}.json"
                if not path.exists():
                    continue
                r = json.loads(path.read_text())
                check(r, dataset, seed, model, smoke)
                setup = setup or (r["device"], r["torch_version"], r["checkpoint_sha256"])
                if setup != (r["device"], r["torch_version"], r["checkpoint_sha256"]):
                    raise ValueError(f"Mixed runtime or pretrained checkpoint at {path}")
                runs[dataset, model, seed] = dict(
                    dataset=dataset, model=model, seed=seed, dataset_sha256=r["dataset_sha256"],
                    source=PIPELINE, checkpoint_sha256=r["checkpoint_sha256"], device=r["device"],
                    torch_version=r["torch_version"], git_head=r["git_head"],
                    wandb_id=r.get("wandb_id", ""), **r["scores"])
    return runs


# scripts.formal.summarize và scripts.tracking_snapshot tra read_runs trong module formal lúc gọi,
# nên thay hàm này là đủ để chúng đọc kết quả của pipeline này. Notebook 01 chạy scripts.formal
# trong tiến trình riêng, không import file này, nên không bị ảnh hưởng.
formal.read_runs = read_runs


def main(argv=None):
    """Train a study, rebuild the summary tables, or upload them to W&B.

    Args:
        argv: Command-line arguments; None reads sys.argv.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=formal.STUDIES, default="paper")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--models", nargs="+", choices=formal.MODELS,
                        help="Train only these models (default: every model of the study)")
    logging = parser.add_mutually_exclusive_group()
    logging.add_argument("--no-wandb", action="store_true")
    logging.add_argument("--wandb-online", action="store_true")
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--summarize", action="store_true", help="Only rebuild the summary tables")
    task.add_argument("--snapshot", action="store_true", help="Upload the summary tables to W&B")
    args = parser.parse_args(argv)
    if args.snapshot:
        from scripts import tracking_snapshot
        tracking_snapshot.main(["--output", str(args.output), *(["--wandb-online"] if args.wandb_online else [])])
        return
    allowed, models = formal.STUDIES[args.study]
    datasets = args.datasets or allowed
    seeds = args.seeds or ((0,) if args.smoke else SEEDS)
    if not set(datasets) <= set(allowed) or len(set(datasets)) != len(datasets) or len(set(seeds)) != len(seeds):
        parser.error("Choose distinct datasets and seeds from this study")
    if args.wandb_online and (args.smoke or not os.environ.get("WANDB_API_KEY", "").strip()):
        parser.error("Online logging requires a formal run and WANDB_API_KEY")
    root = args.output / "runs/smoke" if args.smoke else args.output
    if not args.summarize:
        models = args.models or [m for m in models if m in formal.MODELS]
        for seed in seeds:
            for dataset in datasets:
                run_dataset_seed(root, dataset, seed, models, args.device, args.smoke,
                                 not args.no_wandb, args.wandb_online)
                formal.summarize(root, args.smoke)
    formal.summarize(root, args.smoke)
    print("Saved", root, flush=True)


if __name__ == "__main__":
    main()
