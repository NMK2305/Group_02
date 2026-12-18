"""Seeded K-means evaluation and comparisons with published clustering results."""

from collections.abc import Iterable, Mapping
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import spmatrix
from sklearn.cluster import KMeans

from .metrics import METRICS, evaluate_clustering


def cluster_embeddings(
    embeddings: ArrayLike | spmatrix, n_clusters: int, seed: int, *, n_init: int = 20
) -> np.ndarray:
    """Return K-means IDs in row order for dense embeddings or sparse features.

    Supply the cluster count from experiment metadata and an explicit seed.
    n_init controls independent initializations within this single run.

    Args:
        embeddings: Node embeddings or features, shape (N, d).
        n_clusters: Number of clusters C.
        seed: K-means random state.
        n_init: Number of K-means initializations; the best inertia wins.

    Returns:
        Integer cluster IDs, shape (N,).
    """
    return KMeans(
        n_clusters=n_clusters, random_state=seed, n_init=n_init, algorithm="lloyd"
    ).fit_predict(embeddings)


def evaluate_embeddings(
    embeddings: ArrayLike | spmatrix,
    labels: ArrayLike,
    n_clusters: int,
    seed: int,
    *,
    n_init: int = 20,
) -> dict[str, float]:
    """Cluster rows once, then use the evaluation labels to return four scores.

    Args:
        embeddings: Node embeddings, shape (N, d).
        labels: True class labels, used only for scoring, shape (N,).
        n_clusters: Number of clusters C.
        seed: K-means random state.
        n_init: Number of K-means initializations.

    Returns:
        Dict with "acc", "nmi", "ari" and "macro_f1" as fractions.
    """
    predictions = cluster_embeddings(embeddings, n_clusters, seed, n_init=n_init)
    return evaluate_clustering(labels, predictions)


def _score(name: str, value: Real, scale: float = 1.0) -> float:
    """Validate a metric in fractions or percentages, keeping negative ARI."""
    lower = -scale if name == "ari" else 0
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not lower <= value <= scale
    ):
        raise ValueError(f"{name} must be a finite number in [{lower}, {scale}]")
    return float(value)


def aggregate_results(
    results: Iterable[Mapping], *, expected_seeds: Iterable[int] | None = None
) -> dict[str, dict[str, float | int]]:
    """Summarize one configuration's flat run records as count, mean and population std.

    Each record needs a seed and all four fractional scores. Include dataset,
    dataset_sha256, model, variant, source and config consistently when present.
    Keep seed-specific details such as run IDs outside the shared config.
    Pass expected_seeds to require an exact set, e.g. range(10) for final runs.

    Args:
        results: Run records, one per seed.
        expected_seeds: Exact set of seeds required, or None.

    Returns:
        Dict from metric name to {"n", "mean", "std"}, with std using ddof=0.

    Raises:
        ValueError: For no runs, duplicate or missing seeds, mixed
            configurations or invalid scores.
    """
    records = list(results)
    if not records:
        raise ValueError("At least one run is required")
    identity = ("dataset", "dataset_sha256", "model", "variant", "source", "config")
    seeds = set()
    scores = {name: [] for name in METRICS}
    for record in records:
        seed = record.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise ValueError("Every run must have an integer seed")
        if seed in seeds:
            raise ValueError(f"Duplicate seed: {seed}")
        seeds.add(seed)
        for key in identity:
            if record.get(key) != records[0].get(key):
                raise ValueError(f"Cannot aggregate runs with different {key}")
        for name in METRICS:
            scores[name].append(_score(name, record.get(name)))
    if expected_seeds is not None:
        expected = set(expected_seeds)
        if expected != seeds:
            raise ValueError(
                f"Seed mismatch: missing {sorted(expected - seeds)}, "
                f"unexpected {sorted(seeds - expected)}"
            )
    return {
        name: {
            "n": len(values),
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=0)),
        }
        for name, values in scores.items()
    }


def relative_error(reproduced: float, reference: float | None) -> float | None:
    """Return absolute percentage error for same-unit values, or None for no denominator.

    Args:
        reproduced: Reproduced value.
        reference: Published value in the same unit, or None.

    Returns:
        100 * |reproduced - reference| / |reference|, or None if the
        reference is missing or zero.
    """
    if reference is None or reference == 0:
        return None
    return 100 * abs(reproduced - reference) / abs(reference)


def compare_with_paper(
    summary: Mapping[str, Mapping[str, Real]], paper_percent: Mapping[str, float | None]
) -> dict[str, dict[str, float | None]]:
    """Compare aggregate means (fractions) with published means (percent scale).

    Return one row per metric. gap_pp is reproduced minus published in percentage
    points. Absent reference scores and undefined relative errors become None.

    Args:
        summary: Output of aggregate_results, with fractional means.
        paper_percent: Published means in percent, keyed by metric name.

    Returns:
        Dict from metric name to {"paper_pct", "reproduced_pct", "gap_pp",
        "relative_error_pct"}.
    """
    rows = {}
    for name in METRICS:
        reproduced = 100 * _score(name, summary[name]["mean"])
        reference = paper_percent.get(name)
        if reference is not None:
            reference = _score(name, reference, scale=100)
        rows[name] = {
            "paper_pct": reference,
            "reproduced_pct": reproduced,
            "gap_pp": None if reference is None else reproduced - reference,
            "relative_error_pct": relative_error(reproduced, reference),
        }
    return rows
