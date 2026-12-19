"""Independent Table 3 model definitions. See docs/table3.md for paper references."""

import torch
from torch import nn
from torch.nn import functional as F


def soft(z, centers):
    """Return row-normalized Student t assignments with one degree of freedom."""
    return F.normalize((1 + (z[:, None] - centers).square().sum(-1)).reciprocal(), p=1)


def target(q):
    """Sharpen confident predictions and divide out cluster frequency without gradients."""
    return F.normalize(q.detach().square() / q.detach().sum(0).clamp_min(1e-12), p=1)


def kl(q, p):
    """Compute mean KL of fixed targets p against predictions q."""
    return F.kl_div(q.clamp_min(1e-12).log(), p, reduction="batchmean")


class AE(nn.Module):
    """Shared attribute autoencoder with an unactivated code and linear output."""

    def __init__(self, d):
        super().__init__()
        widths = [d, 500, 500, 2000, 10]
        self.encoder = nn.ModuleList(
            nn.Linear(a, b) for a, b in zip(widths, widths[1:])
        )
        self.decoder = nn.Sequential(
            nn.Linear(10, 2000),
            nn.ReLU(),
            nn.Linear(2000, 500),
            nn.ReLU(),
            nn.Linear(500, 500),
            nn.ReLU(),
            nn.Linear(500, d),
        )

    def hidden(self, x):
        """Collect activations for the SDCN delivery operator."""
        states = []
        for i, layer in enumerate(self.encoder):
            x = layer(x)
            if i < 3:
                x = x.relu()
            states.append(x)
        return states

    def forward(self, x):
        return self.hidden(x)[-1]


class SDCN(nn.Module):
    """Predict graph clusters after delivering each AE activation into the GCN."""

    def __init__(self, d, c):
        super().__init__()
        sizes = [d, 500, 500, 2000, 10, c]
        self.layers = nn.ModuleList(
            nn.Linear(i, o, bias=False) for i, o in zip(sizes, sizes[1:])
        )

    def forward(self, x, a, states):
        for i, layer in enumerate(self.layers):
            if i:
                x = (x + states[i - 1]) * 0.5
            x = torch.sparse.mm(a, layer(x))
            if i < 4:
                x = x.relu()
        return x.softmax(1)


class GraphEncoder(nn.Module):
    """Two normalized graph convolutions, optionally with a diagonal Gaussian posterior."""

    def __init__(self, d, h, variational):
        super().__init__()
        self.hidden = nn.Linear(d, h, bias=False)
        self.mean = nn.Linear(h, 16, bias=False)
        self.scale = nn.Linear(h, 16, bias=False) if variational else None
        for layer in self.children():
            nn.init.xavier_uniform_(layer.weight)

    def forward(self, x, a):
        h = torch.sparse.mm(a, self.hidden(x)).relu()
        mu = torch.sparse.mm(a, self.mean(h))
        if self.scale is None:
            return mu, mu.new_zeros(())
        log_std = torch.sparse.mm(a, self.scale(h)).clamp(-10, 5)
        var = (2 * log_std).exp()
        penalty = 0.5 * (mu.square() + var - 1 - 2 * log_std).sum(1).mean()
        return (
            mu + torch.randn_like(mu) * log_std.exp() if self.training else mu
        ), penalty


def discriminator():
    """Return logits distinguishing a Gaussian prior from an encoded node."""
    return nn.Sequential(
        nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 1)
    )


class Attention(nn.Module):
    """DAEGC attention over graph neighbors with transition-weighted logits."""

    def __init__(self, d, h):
        super().__init__()
        self.project = nn.Linear(d, h, bias=False)
        self.score = nn.Linear(h, 2, bias=False)
        for layer in self.children():
            nn.init.xavier_uniform_(layer.weight)

    def forward(self, x, edges, transition):
        i, j = edges
        z = self.project(x)
        left, right = self.score(z).unbind(1)
        e = F.leaky_relu((left[i] + right[j]) * transition, negative_slope=0.2)
        maximum = e.new_full((len(x),), -torch.inf).scatter_reduce_(
            0, i, e.detach(), reduce="amax"
        )
        w = (e - maximum[i]).exp()
        w = w / w.new_zeros(len(x)).index_add_(0, i, w)[i]
        a = torch.sparse_coo_tensor(edges, w, (len(x), len(x)), is_coalesced=True)
        return F.elu(torch.sparse.mm(a, z))


class DAEGC(nn.Module):
    """Encode a node through two attention layers with normalized output."""

    def __init__(self, d):
        super().__init__()
        self.first = Attention(d, 256)
        self.last = Attention(256, 16)

    def forward(self, x, edges, transition):
        return F.normalize(
            self.last(self.first(x, edges, transition), edges, transition)
        )


class MVGRL(nn.Module):
    """Two view-specific GCNs and a shared bilinear cross-view discriminator."""

    def __init__(self, d, h=512):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(d, h, bias=False) for _ in range(2))
        self.act = nn.ModuleList(nn.PReLU() for _ in range(2))
        self.match = nn.Bilinear(h, h, 1)
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)

    def encode(self, x, a, b):
        """Encode one batch of induced adjacency and diffusion subgraphs."""
        return [
            act(view @ layer(x))
            for act, view, layer in zip(self.act, (a, b), self.layers)
        ]

    def forward(self, x, a, b):
        good = self.encode(x, a, b)
        bad = self.encode(x[:, torch.randperm(x.shape[1], device=x.device)], a, b)
        losses = []
        for i in range(2):
            summary = good[1 - i].mean(1, keepdim=True).sigmoid()
            # Contract the bilinear form once per graph, then score all its nodes.
            v = summary @ self.match.weight[0].T

            def logits(h):
                return (h * v).sum(-1) + self.match.bias

            losses.extend(
                [F.softplus(-logits(good[i])).mean(), F.softplus(logits(bad[i])).mean()]
            )
        return sum(losses) / 4
