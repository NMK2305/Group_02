"""Evaluate Wiki every ten updates on clean inputs without changing the optimizer."""

import numpy as np
import torch

from src.augmentations import mask_edges, ppr_diffusion
from src.evaluate import cluster_embeddings
from src.metrics import evaluate_clustering
from src.models import DCRN
from src.train import adjacency_tensor, graph_tensors
from src.train_dcrn import SINGLE_VIEW


def geometry(z, labels):
    """Measure cluster separation in the embedding used for the final assignment."""
    from sklearn.metrics import (
        calinski_harabasz_score,
        davies_bouldin_score,
        silhouette_score,
    )

    if not 1 < len(np.unique(labels)) < len(z):
        raise ValueError(
            "Separation scores require at least two non-singleton partitions."
        )
    return dict(
        silhouette=float(silhouette_score(z, labels)),
        davies_bouldin=float(davies_bouldin_score(z, labels)),
        calinski_harabasz=float(calinski_harabasz_score(z, labels)),
    )


class WikiEvaluation:
    """Recreate the fixed masked and diffused operators before the first update."""

    @torch.no_grad()
    def __init__(self, backbone, features, graph, config, seed):
        self.model = DCRN(backbone)
        self.graph, self.seed, self.epochs = graph, seed, config.epochs
        device = backbone.centers.device
        self.x, self.original = graph_tensors(features, graph.adjacency, device=device)
        self.two_views = config.variant not in SINGLE_VIEW
        self.history = []
        if self.two_views:
            initial = backbone.encode(self.x, self.original).z.cpu().numpy()
            reduced = mask_edges(
                graph.adjacency,
                initial,
                config.edge_drop,
                mode=config.edge_mode,
                seed=seed,
            )
            self.masked = adjacency_tensor(reduced, device=device)
            self.diffused = ppr_diffusion(self.original, config.alpha)

    @torch.no_grad()
    def observe(self, epoch):
        """Post-update clean re-encoding, with the same K-means seed at each step."""
        if epoch % 10 and epoch != self.epochs:
            return
        training = self.model.backbone.training
        self.model.eval()
        try:
            if self.two_views:
                a, b = self.model.encode_views(
                    self.x, self.masked, self.x, self.diffused
                )
                z = (a.z + b.z) / 2
            else:
                z = self.model.backbone.encode(self.x, self.original).z
            values = z.cpu().numpy()
            labels = cluster_embeddings(values, self.graph.spec.classes, self.seed)
            scores = evaluate_clustering(self.graph.labels, labels)
            self.history.append(dict(epoch=epoch, **scores))
            if epoch == self.epochs:
                self.internal = geometry(values, labels)
        finally:
            self.model.train(training)
