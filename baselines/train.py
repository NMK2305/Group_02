"""Seeded, label-free training of the eleven additional Table 3 readouts."""

import time

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.cluster import KMeans
from torch import nn
from torch.nn import functional as F

from baselines.models import (
    AE,
    DAEGC,
    MVGRL,
    SDCN,
    GraphEncoder,
    discriminator,
    soft,
    target,
    kl,
)
from src.data import normalize_adjacency
from src.data.download import atomic_output
from src.evaluate import cluster_embeddings

GROUPS = {
    "attributes": ["AE", "DEC", "IDEC"],
    "graph": ["GAE", "VGAE"],
    "adversarial": ["ARGA", "ARVGA"],
    "delivery": ["SDCN"],
    "attention": ["DAEGC"],
    "contrast": ["MVGRL"],
}
ALL = [m for group in GROUPS.values() for m in group]
READOUTS = ALL + ["SDCN-Q"]


def plan(name, dataset, smoke):
    """Return a fixed per-method schedule. No model selection uses labels."""
    n = 2000 if dataset == "pubmed" else 200
    lengths = {
        "AE": 30,
        "DEC": 50,
        "IDEC": 50,
        "SDCN": 50,
        "GAE": 30,
        "VGAE": 30,
        "ARGA": n,
        "ARVGA": n,
        "DAEGC": 400,
        "MVGRL": 2000,
    }
    lr = 0.01 if name in ("GAE", "VGAE") else 0.001
    if name == "SDCN" and dataset == "cite":
        lr = 0.0001
    return dict(
        epochs=(2 if name == "DAEGC" else 1) if smoke else lengths[name],
        lr=lr,
        batch_size=256,
        refresh=5 if name == "DAEGC" else 1,
        pretrain=(1 if smoke else 200) if name == "DAEGC" else 0,
        discriminator_lr=0.008 if dataset == "pubmed" else 0.001,
        n_init=20,
        smoke=smoke,
    )


def sparse_tensor(mat, device):
    """Preserve row order and normalization in a sparse COO tensor."""
    coo = mat.tocoo()
    return torch.sparse_coo_tensor(
        np.stack((coo.row, coo.col)),
        coo.data,
        coo.shape,
        dtype=torch.float32,
        device=device,
    ).coalesce()


def pairs(a, n, seed):
    """Sample as many directed nonedges as positive edges without false negatives."""
    pos = a[0].cpu().numpy() * n + a[1].cpu().numpy()
    rng = np.random.default_rng(seed)
    if len(pos) >= n * n:
        raise ValueError("No negative edges")
    chunks = []
    remaining = len(pos)
    while remaining:
        ix = rng.integers(0, n * n, size=remaining + 64)
        valid = ix[~np.isin(ix, pos, kind="sort")][:remaining]
        chunks.append(valid)
        remaining -= len(valid)
    neg = np.concatenate(chunks)
    return torch.as_tensor(np.stack((neg // n, neg % n)), device=a.device)


def reconstruction(z, edges, negative):
    """Balanced BCE over all edges (including loops) and sampled nonedges."""

    def score(idx):
        return (z[idx[0]] * z[idx[1]]).sum(1)

    return (F.softplus(-score(edges)).mean() + F.softplus(score(negative)).mean()) * 0.5


def initialize(z, c, seed):
    """Fit seeded K-means to detached codes, returning only the initial centers."""
    values = KMeans(n_clusters=c, n_init=20, random_state=seed).fit(
        z.detach().cpu().numpy()
    )
    return torch.as_tensor(values.cluster_centers_, device=z.device)


def diffusion(a, device, alpha=0.2):
    """Compute exact symmetric PPR, using a Cholesky solve in column blocks."""
    a = a.to_dense()
    a.mul_(-(1 - alpha)).diagonal().add_(1)
    chol = torch.linalg.cholesky(a)
    del a
    out = torch.empty_like(chol)
    for i in range(0, len(chol), 512):
        rhs = torch.zeros_like(out[:, i : i + 512])
        rhs[i:].diagonal().fill_(alpha)
        out[:, i : i + 512] = torch.cholesky_solve(rhs, chol)
    return out


def step(loss, optimizer):
    """Reject non-finite objectives before publishing a checkpoint."""
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return float(loss.detach())


class Trial:
    """One deterministic training job. Data arguments exclude all node labels."""

    def __init__(self, name, x, a, c, meta, path, ae=None, ppr=None):
        self.name, self.x, self.c, self.meta, self.path = name, x, c, meta, path
        cfg = self.cfg = meta["config"]
        self.seed = meta["seed"]
        torch.manual_seed(self.seed)
        d = x.shape[1]
        self.device = x.device
        self.history = []
        self.elapsed = 0.0
        self.p = None
        self.best = float("inf")
        self.wait = 0
        self.net = nn.ModuleDict()
        self.opt = {}
        self.a = sparse_tensor(normalize_adjacency(a, "symmetric"), x.device)
        self.edges = self.a.indices()
        if name in ("AE", "DEC", "IDEC", "SDCN"):
            self.net["ae"] = AE(d)
            if name != "AE":
                self.net["ae"].load_state_dict(ae)
                self.net["centers"] = nn.Embedding(c, 10)
            if name == "SDCN":
                self.net["gcn"] = SDCN(d, c)
        elif name == "DAEGC":
            self.net["model"] = DAEGC(d)
            self.net["centers"] = nn.Embedding(c, 16)
            b = normalize_adjacency(a, "row")
            i, j = self.edges.cpu().numpy()
            values = np.asarray(((b + b @ b) * 0.5).tocsr()[i, j]).ravel()
            self.transition = torch.tensor(values, dtype=x.dtype, device=x.device)
        elif name == "MVGRL":
            self.net["model"] = MVGRL(d)
            self.ppr = ppr
        else:
            adv = name in ("ARGA", "ARVGA")
            self.net["model"] = GraphEncoder(
                d, 32 if adv else 256, name in ("VGAE", "ARVGA")
            )
            if adv:
                self.net["disc"] = discriminator()
        self.net.to(x.device)
        if name in ("DEC", "IDEC", "SDCN"):
            with torch.no_grad():
                self.net["centers"].weight.copy_(
                    initialize(self.net["ae"](x), c, self.seed)
                )
        if "disc" in self.net:
            self.opt["disc"] = torch.optim.Adam(
                self.net["disc"].parameters(), lr=cfg["discriminator_lr"]
            )
        params = [
            v for k, v in self.net.named_parameters() if not k.startswith("disc.")
        ]
        self.opt["main"] = torch.optim.Adam(params, lr=cfg["lr"])

    def checkpoint(self):
        """Persist optimizer, target, epoch, RNG and early-stopping state atomically."""
        saved = dict(
            meta=self.meta,
            net=self.net.state_dict(),
            opt={k: v.state_dict() for k, v in self.opt.items()},
            history=self.history,
            elapsed=self.elapsed,
            p=self.p,
            rng=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state() if self.device.type == "cuda" else None,
            best=self.best,
            wait=self.wait,
        )
        with atomic_output(self.path) as tmp:
            torch.save(saved, tmp)

    def restore(self):
        """Reject changed settings, runtime or model identity on a restart."""
        if not self.path.exists():
            return
        obj = torch.load(self.path, map_location="cpu", weights_only=True)
        if obj["meta"] != self.meta:
            raise ValueError(f"Checkpoint incompatible: {self.path}")
        self.net.load_state_dict(obj["net"])
        for k, v in self.opt.items():
            v.load_state_dict(obj["opt"][k])
        self.history = obj["history"]
        self.elapsed = obj["elapsed"]
        self.best, self.wait = obj["best"], obj["wait"]
        self.p = obj["p"].to(self.device) if obj["p"] is not None else None
        torch.set_rng_state(obj["rng"])
        if obj["cuda"] is not None:
            torch.cuda.set_rng_state(obj["cuda"])

    def attribute_step(self):
        """Train batched reconstruction, pure DEC, or reconstruction plus IDEC."""
        ae, x = self.net["ae"], self.x
        if self.name != "AE":
            centers = self.net["centers"].weight
            with torch.no_grad():
                self.p = target(soft(ae(x), centers))
        total = 0.0
        for idx in torch.randperm(len(x), device=x.device).split(
            self.cfg["batch_size"]
        ):
            z = ae(x[idx])
            loss = 0
            if self.name != "DEC":
                loss = F.mse_loss(ae.decoder(z), x[idx])
            if self.name != "AE":
                loss = loss + (0.1 if self.name == "IDEC" else 1) * kl(
                    soft(z, centers), self.p[idx]
                )
            total += step(loss, self.opt["main"]) * len(idx)
        return total / len(x)

    def epoch(self, i):
        """Advance one epoch using the objective for the selected model."""
        name, x = self.name, self.x
        if name in ("AE", "DEC", "IDEC"):
            return self.attribute_step()
        if name == "SDCN":
            ae = self.net["ae"]
            states = ae.hidden(x)
            q = soft(states[-1], self.net["centers"].weight)
            p = target(q)
            v = self.net["gcn"](x, self.a, states)
            loss = (
                F.mse_loss(ae.decoder(states[-1]), x) + 0.1 * kl(q, p) + 0.01 * kl(v, p)
            )
        elif name == "MVGRL":
            # Match node order across sampled views. Corruption is internal to the model.
            width = min(len(x), 2000)
            indices = torch.stack(
                [torch.randperm(len(x), device=x.device)[:width] for _ in range(2)]
            )
            view = self.ppr[indices[:, :, None], indices[:, None, :]]
            ids = indices.cpu().numpy()
            sampled = np.stack([self.sparse_view[s][:, s].toarray() for s in ids])
            loss = self.net["model"](
                x[indices], torch.as_tensor(sampled, device=x.device), view
            )
        else:
            neg = pairs(self.edges, len(x), self.seed * 100000 + i)
            if name == "DAEGC":
                z = self.net["model"](x, self.edges, self.transition)
                loss = reconstruction(z, self.edges, neg)
                start = self.cfg["pretrain"]
                if i >= start:
                    centers = self.net["centers"].weight
                    if i == start:
                        with torch.no_grad():
                            centers.copy_(initialize(z, self.c, self.seed))
                    q = soft(z, centers)
                    if (i - start) % self.cfg["refresh"] == 0:
                        self.p = target(q)
                    loss = loss + 10 * kl(q, self.p)
            else:
                z, reg = self.net["model"](x, self.a)
                loss = reconstruction(z, self.edges, neg) + reg / len(x)
                if "disc" in self.net:
                    disc = self.net["disc"]
                    real = disc(torch.randn_like(z))
                    fake = disc(z.detach())
                    step(
                        F.softplus(-real).mean() + F.softplus(fake).mean(),
                        self.opt["disc"],
                    )
                    disc.requires_grad_(False)
                    loss = loss + F.softplus(-disc(z)).mean()
                    disc.requires_grad_(True)
        return step(loss, self.opt["main"])

    def train(self, interval=10, stop=None):
        """Resume at an epoch boundary. The optional stop supports restart tests."""
        self.restore()
        self.net.train()
        if self.name == "MVGRL":
            self.sparse_view = sp.csr_matrix(
                (self.a.values().cpu().numpy(), tuple(self.edges.cpu().numpy())),
                shape=self.a.shape,
            )
        start = time.monotonic()
        for i in range(len(self.history), self.cfg["epochs"]):
            if self.wait >= 20:
                break
            value = self.epoch(i)
            self.history.append(value)
            if self.name == "MVGRL":
                if value < self.best:
                    self.best, self.wait = value, 0
                else:
                    self.wait += 1
            if (
                (i + 1) % interval == 0
                or i + 1 in (stop, self.cfg["epochs"])
                or self.wait >= 20
            ):
                self.elapsed += time.monotonic() - start
                self.checkpoint()
                start = time.monotonic()
                if i + 1 == stop:
                    return

    @torch.no_grad()
    def results(self):
        """Return final node codes and assignments, including both SDCN readouts."""
        self.net.eval()
        x, name = self.x, self.name
        if "ae" in self.net:
            states = self.net["ae"].hidden(x)
            z = states[-1]
        elif name == "DAEGC":
            z = self.net["model"](x, self.edges, self.transition)
        elif name == "MVGRL":
            z = sum(self.net["model"].encode(x, self.a, self.ppr))
        else:
            z, _ = self.net["model"](x, self.a)
        if not torch.isfinite(z).all():
            raise FloatingPointError("Nonfinite embedding")
        codes = z.cpu().numpy()
        if "centers" in self.net:
            q = soft(z, self.net["centers"].weight).argmax(1).cpu().numpy()
            if name == "SDCN":
                g = self.net["gcn"](x, self.a, states)
                return {
                    "SDCN-Q": (codes, q),
                    "SDCN": (g.cpu().numpy(), g.argmax(1).cpu().numpy()),
                }
            return {name: (codes, q)}
        return {name: (codes, cluster_embeddings(codes, self.c, self.seed))}
