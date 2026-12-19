"""Decode verified archives and cache the canonical graph for each dataset."""

import io
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from scipy import sparse

from .download import DATASETS, DEFAULT_ROOT, DatasetSpec, atomic_output, download
from .preprocessing import canonical_adjacency, preprocess_features
from .validation import GraphDataset, validate_dataset

# Bump when changing decoding, graph semantics or feature preparation.
CACHE_VERSION = 1


def _read_matrix(
    archive: ZipFile, member: str, shape: tuple[int, int]
) -> sparse.csr_matrix:
    """Stream a pinned C-order NPY member of known shape into sparse row blocks."""
    with archive.open(member) as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError(f"Unsupported NPY version in {member}")
        actual, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        if actual != shape or fortran or dtype.kind not in "fiu":
            raise ValueError(f"Unexpected NPY layout in {member}")
        rows, cols = shape
        block_rows = max(1, (8 * 1024**2) // (cols * dtype.itemsize))
        blocks = []
        for start in range(0, rows, block_rows):
            count = min(rows - start, block_rows)
            raw = stream.read(count * cols * dtype.itemsize)
            block = np.frombuffer(raw, dtype=dtype).reshape(count, cols)
            blocks.append(sparse.csr_matrix(block, dtype=np.float32))
        return sparse.vstack(blocks, format="csr")


def _read_csr(arrays, prefix: str) -> sparse.csr_matrix:
    """Reconstruct a CSR matrix from named NPZ components."""
    values = tuple(arrays[f"{prefix}_{key}"] for key in ("data", "indices", "indptr"))
    matrix = sparse.csr_matrix(values, shape=arrays[f"{prefix}_shape"])
    matrix.check_format(full_check=True)
    return matrix


def _decode(spec: DatasetSpec, path: Path) -> GraphDataset:
    """Convert the registered source archive to the common node-aligned representation."""
    if spec.format == "adgc":
        prefix = "citeseer/citeseer" if spec.name == "cite" else spec.name
        with ZipFile(path) as archive:
            a = _read_matrix(archive, f"{prefix}_adj.npy", (spec.nodes, spec.nodes))
            x = _read_matrix(archive, f"{prefix}_feat.npy", (spec.nodes, spec.features))
            with archive.open(f"{prefix}_label.npy") as stream:
                y = np.load(stream, allow_pickle=False)
    elif spec.format == "gnn-benchmark":
        with np.load(path, allow_pickle=False) as arrays:
            a = _read_csr(arrays, "adj")
            x = _read_csr(arrays, "attr")
            y = arrays["labels"]
    elif spec.format == "wiki-attr":
        with ZipFile(path) as archive:
            x = sparse.load_npz(io.BytesIO(archive.read("wiki.attr/attrs.npz")))
            with archive.open("wiki.attr/edgelist.txt") as stream:
                rows, cols = np.loadtxt(stream, dtype=np.int64).T
            with archive.open("wiki.attr/labels.txt") as stream:
                ids, labels = np.loadtxt(stream, dtype=np.int64).T
        if not np.array_equal(np.sort(ids), np.arange(spec.nodes)):
            raise ValueError("Wiki labels must cover every node ID exactly once")
        y = np.empty(spec.nodes, dtype=np.int64)
        y[ids] = labels - 1
        a = sparse.csr_matrix(
            (np.ones(rows.size, dtype=np.float32), (rows, cols)),
            shape=(spec.nodes, spec.nodes),
        )
    else:
        raise ValueError(f"Unknown dataset format: {spec.format}")
    if y.dtype.kind not in "iu":
        raise ValueError("Expected integer labels")
    # Match the row-scaled features of the ADGC PubMed release.
    x = preprocess_features(x, row_normalize=spec.name == "pubmed")
    x.sum_duplicates()
    x.sort_indices()
    return GraphDataset(spec, x, canonical_adjacency(a), y.astype(np.int64))


def _save_cache(graph: GraphDataset, path: Path) -> None:
    """Write one atomic, pickle-free NPZ cache for validated graph arrays."""
    arrays = {"labels": graph.labels}
    for key, matrix in (("adj", graph.adjacency), ("attr", graph.features)):
        for field in ("data", "indices", "indptr", "shape"):
            arrays[f"{key}_{field}"] = getattr(matrix, field)
    with atomic_output(path) as partial, partial.open("wb") as out:
        np.savez_compressed(out, **arrays)


def load_dataset(
    name: str,
    *,
    root: Path = DEFAULT_ROOT,
    offline: bool = False,
    refresh: bool = False,
    strict_paper: bool = False,
) -> GraphDataset:
    """Return validated sparse features, adjacency and evaluation labels by name.

    The data root holds raw archives and a versioned processed cache. Offline
    forbids network access. Refresh rebuilds the cache from the verified source.
    Strict mode rejects any discrepancy with DCRN Table 2.

    Args:
        name: Dataset key from configs/datasets.json, e.g. "dblp" or "wiki".
        root: Data directory holding raw/ and processed/.
        offline: Fail instead of downloading a missing archive.
        refresh: Rebuild the processed cache from the raw archive.
        strict_paper: Raise instead of warning when edge counts differ from Table 2.

    Returns:
        GraphDataset with CSR features (N, d), binary symmetric CSR adjacency
        (N, N) and int64 labels (N,) in a fixed node order.

    Raises:
        ValueError: For an unknown name, an invalid cache or invalid data.
        FileNotFoundError: If offline and the archive is missing.
    """
    try:
        spec = DATASETS[name.lower()]
    except KeyError:
        raise ValueError(
            f"Unknown dataset {name!r}. Choose from {', '.join(DATASETS)}"
        ) from None
    root = Path(root)
    raw = download(spec, root, offline=offline)
    path = root / "processed" / f"{spec.name}-v{CACHE_VERSION}-{spec.sha256}.npz"
    if path.exists() and not refresh:
        try:
            with np.load(path, allow_pickle=False) as arrays:
                graph = GraphDataset(
                    spec,
                    _read_csr(arrays, "attr"),
                    _read_csr(arrays, "adj"),
                    arrays["labels"],
                )
        except (BadZipFile, EOFError, ValueError, KeyError) as exc:
            raise ValueError(
                f"Invalid cache {path}. Rebuild with refresh=True or --refresh."
            ) from exc
        validate_dataset(graph, strict_paper=strict_paper)
        return graph
    graph = _decode(spec, raw)
    validate_dataset(graph, strict_paper=strict_paper)
    _save_cache(graph, path)
    return graph
