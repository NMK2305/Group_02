"""Measure loss gradients before Adam without accumulating parameter gradients."""

import torch

from .train_dcrn import DCRNConfig


def gradient_snapshot(model, terms, config: DCRNConfig):
    """Use the same parameter coordinates for every active loss, including zeros.

    Norms are L2. The comparison vector sums all weighted gradients except
    propagation, so cancellation between those terms is preserved.
    """
    params = tuple(p for p in model.parameters() if p.requires_grad)
    weights = {"kl": config.kl_weight, "propagation": config.gamma}
    rest = None
    propagation = None
    stats = {}
    for name, value in terms.items():
        grads = torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
        vector = torch.cat(
            [
                (g if g is not None else torch.zeros_like(p)).flatten()
                for p, g in zip(params, grads, strict=True)
            ]
        ).double()
        stats[f"raw_{name}"] = vector.norm().item()
        vector.mul_(weights.get(name, 1.0))
        stats[f"weighted_{name}"] = vector.norm().item()
        if name == "propagation":
            propagation = vector
        elif rest is None:
            rest = vector
        else:
            rest.add_(vector)

    stats["other_norm"] = rest.norm().item()
    if propagation is None:
        stats["total_norm"] = stats["other_norm"]
    else:
        p = stats["weighted_propagation"]
        r = stats["other_norm"]
        stats["total_norm"] = (rest + propagation).norm().item()
        stats["propagation_ratio"] = p / r if r else None
        stats["propagation_cosine"] = (
            rest.dot(propagation).item() / (p * r) if p and r else None
        )
    return stats
