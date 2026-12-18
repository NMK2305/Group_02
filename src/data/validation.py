"""Graph invariants shared by fresh and cached dataset loads."""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .download import DatasetSpec


@dataclass(frozen=True)
class GraphDataset:
    """Node-aligned features, binary adjacency and zero-based evaluation labels."""

    spec: DatasetSpec
    features: sparse.csr_matrix
    adjacency: sparse.csr_matrix
    labels: np.ndarray

    @property
    def edges(self) -> int:
        """Count each undirected edge once on a validated graph."""
        return self.adjacency.nnz // 2


def validate_dataset(graph: GraphDataset, *, strict_paper: bool = False) -> None:
    """Validate the pinned graph and report deviations from Table 2.

    Raise ValueError for invalid data. When strict_paper is enabled, also raise
    for published edge-count discrepancies that would otherwise emit a warning.

    Args:
        graph: Decoded or cached dataset to check.
        strict_paper: Treat a Table 2 edge-count mismatch as an error.

    Returns:
        None. Emits a UserWarning for a tolerated Table 2 mismatch.

    Raises:
        ValueError: If shapes, formats, labels or the graph are invalid.
    """
    spec, x, a, y = graph.spec, graph.features, graph.adjacency, graph.labels
    if x.shape != (spec.nodes, spec.features) or a.shape != (spec.nodes, spec.nodes):
        raise ValueError(
            f"{spec.name}: unexpected feature or adjacency shape: {x.shape}, {a.shape}"
        )
    for matrix in (x, a):
        matrix.check_format(full_check=True)
        if not matrix.has_canonical_format or matrix.dtype != np.float32:
            raise ValueError("Expected canonical float32 CSR matrices")
    if not np.isfinite(x.data).all():
        raise ValueError("Nonfinite features")
    if y.shape != (spec.nodes,) or y.dtype != np.int64:
        raise ValueError("Expected an int64 label per node")
    if not np.array_equal(np.unique(y), np.arange(spec.classes)):
        raise ValueError(f"Expected {spec.classes} contiguous zero-based classes")
    if not np.all(a.data == 1) or a.diagonal().any() or (a != a.T).nnz:
        raise ValueError("Expected binary, symmetric, loop-free adjacency")
    if graph.edges != spec.edges:
        raise ValueError(
            f"{spec.name}: expected {spec.edges} edges, found {graph.edges}"
        )
    if spec.paper_edges is not None and graph.edges != spec.paper_edges:
        message = f"{spec.name}: measured {graph.edges} edges, DCRN Table 2 reports {spec.paper_edges}"
        if strict_paper:
            raise ValueError(message)
        warnings.warn(message, UserWarning, stacklevel=2)
