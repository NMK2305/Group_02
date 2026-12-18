"""Sparse graph and feature transformations independent of class labels."""

import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize


def _copy_adjacency(matrix: sparse.spmatrix) -> sparse.csr_matrix:
    """Validate a graph before manipulating its weights or diagonal."""
    graph = sparse.csr_matrix(matrix, dtype=np.float32, copy=True)
    if graph.shape[0] != graph.shape[1]:
        raise ValueError("Adjacency must be square")
    if not np.isfinite(graph.data).all() or (graph.data < 0).any():
        raise ValueError("Adjacency must contain finite nonnegative weights")
    return graph


def canonical_adjacency(matrix: sparse.spmatrix) -> sparse.csr_matrix:
    """Return a binary undirected CSR graph without loops, preserving all node IDs.

    Nonzero positive weights in either direction denote a single edge. Negative
    weights and nonfinite values are invalid for the DCRN graph definition.

    Args:
        matrix: Square sparse adjacency with nonnegative finite weights.

    Returns:
        Binary, symmetric, loop-free float32 CSR matrix of the same shape.

    Raises:
        ValueError: If the matrix is not square or has invalid weights.
    """
    graph = _copy_adjacency(matrix)
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph = graph.maximum(graph.T).tocsr()
    graph.data.fill(1)
    graph.sort_indices()
    return graph


def normalize_adjacency(
    adjacency: sparse.spmatrix, mode: str = "row", *, self_loops: bool = True
) -> sparse.csr_matrix:
    """Return row or symmetric normalization of a nonnegative square adjacency.

    Set the diagonal to one (or zero if self_loops is false) before calculating
    degrees. Isolated nodes without loops retain zero rows. The input is unchanged.

    Args:
        adjacency: Square sparse adjacency with nonnegative weights.
        mode: "row" for D^-1 A or "symmetric" for D^-1/2 A D^-1/2.
        self_loops: Add unit self-loops before computing degrees.

    Returns:
        Normalized float32 CSR matrix of the same shape.

    Raises:
        ValueError: If mode is unknown or the adjacency is invalid.
    """
    if mode not in ("row", "symmetric"):
        raise ValueError("mode must be 'row' or 'symmetric'")
    graph = _copy_adjacency(adjacency)
    graph.setdiag(float(self_loops))
    graph.eliminate_zeros()
    degree = np.asarray(graph.sum(axis=1)).ravel()
    inverse = np.zeros_like(degree)
    np.divide(1, degree, out=inverse, where=degree > 0)
    if mode == "row":
        return graph.multiply(inverse[:, None]).tocsr()
    scale = np.sqrt(inverse)
    return graph.multiply(scale[:, None]).multiply(scale).tocsr()


def preprocess_features(
    features: sparse.spmatrix,
    *,
    row_normalize: bool = False,
    n_components: int | None = None,
    seed: int = 42,
) -> sparse.csr_matrix | np.ndarray:
    """Return float32 CSR features or a dense, centered PCA projection.

    Optionally normalize rows to unit L1 norm before projection. With a requested
    component count, use seeded ARPACK on sparse inputs, preserving node order.

    Args:
        features: Sparse node attributes, shape (N, d).
        row_normalize: Scale each row to unit L1 norm first (used for PUBMED).
        n_components: Number of PCA components, or None to skip PCA.
        seed: Random state for ARPACK.

    Returns:
        CSR features (N, d) when n_components is None, else a dense array
        (N, n_components).

    Raises:
        ValueError: If features are not finite or n_components is out of range.
    """
    x = sparse.csr_matrix(features, dtype=np.float32, copy=True)
    if not np.isfinite(x.data).all():
        raise ValueError("Features must be finite")
    if row_normalize:
        x = normalize(x, norm="l1", copy=False)
    if n_components is None:
        return x
    if not 0 < n_components < min(x.shape):
        raise ValueError("ARPACK requires 0 < n_components < min(features.shape)")
    return PCA(n_components, svd_solver="arpack", random_state=seed).fit_transform(x)


def graph_pca_features(
    features: sparse.spmatrix,
    adjacency: sparse.spmatrix,
    *,
    n_components: int = 20,
    hops: int = 2,
    seed: int = 42,
) -> np.ndarray:
    """Project L2-normalized attributes after full-graph neighbor averaging.

    Use raw adjacency in feature row order. Each step includes a self-loop.
    Zero steps gives the matched PCA control. Fit centered PCA to the whole
    graph and return unit-length rows for both encoders or direct K-means.

    Args:
        features: Sparse node attributes, shape (N, d).
        adjacency: Raw adjacency aligned with the feature rows, shape (N, N).
        n_components: PCA width.
        hops: Number of row-normalized propagation steps, zero or more.
        seed: Random state for PCA.

    Returns:
        Dense array (N, n_components) with unit-length rows.

    Raises:
        ValueError: If hops is negative or the shapes disagree.
    """
    if not isinstance(hops, int) or hops < 0:
        raise ValueError("hops must be a nonnegative integer")
    if adjacency.shape != (features.shape[0], features.shape[0]):
        raise ValueError("Adjacency shape must match feature rows")
    x = normalize(features)
    if hops:
        walk = normalize_adjacency(adjacency, mode="row")
        for _ in range(hops):
            x = walk @ x
    return normalize(preprocess_features(x, n_components=n_components, seed=seed))
