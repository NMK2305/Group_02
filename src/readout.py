"""Label-free, full-graph readouts for a frozen DFCN checkpoint."""

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from torch import Tensor

from .data import graph_pca_features, normalize_adjacency


def graph_readouts(
    features: sparse.spmatrix,
    adjacency: sparse.spmatrix,
    z_ae: Tensor,
    *,
    seed: int,
    z_fused: Tensor | None = None,
) -> dict[str, np.ndarray]:
    """Return the AE + PCA candidate and matched controls in input node order.

    Pass raw features, loop-free adjacency and frozen AE vectors. Supplying
    fused vectors adds controls that require the full DFCN forward pass.
    Both blocks use two steps of row-normalized propagation with self-loops.
    Center learned directions after propagation. PCA centers the propagated
    attributes and projects them to the same width as the learned vectors.
    Unit rows give each block equal weight in the concatenated readout.

    This transductive evaluation transform is separate from DFCN training.
    """
    ae = z_ae.detach().cpu().numpy()
    if (
        ae.ndim != 2
        or (z_fused is not None and z_fused.shape != ae.shape)
        or features.shape[0] != len(ae)
        or adjacency.shape != (len(ae), len(ae))
    ):
        raise ValueError("Features, graph and DFCN embeddings must have aligned nodes")
    walk = normalize_adjacency(adjacency, mode="row")

    def smooth(rows):
        return walk @ (walk @ normalize(rows))

    def directions(rows):
        values = smooth(rows)
        return normalize(values - values.mean(axis=0))

    pca = graph_pca_features(features, adjacency, n_components=ae.shape[1], seed=seed)
    graph_ae = directions(ae)
    views = {
        "ae_l2": normalize(ae),
        "graph_ae": graph_ae,
        "graph_pca": pca,
        "ae_pca": np.hstack((graph_ae, pca)),
    }
    if z_fused is not None:
        fused = z_fused.detach().cpu().numpy()
        graph_fused = directions(fused)
        views.update(
            raw=fused,
            l2=normalize(fused),
            graph_fused=graph_fused,
            fused_pca=np.hstack((graph_fused, pca)),
        )
    return views
