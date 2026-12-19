"""Permutation-invariant external clustering scores for the DCRN experiments."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

METRICS = ("acc", "nmi", "ari", "macro_f1")


def _encode(labels: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Encode integer IDs in first-appearance order so renaming IDs preserves ties."""
    values = np.asarray(labels)
    if values.ndim != 1 or not values.size or values.dtype.kind not in "iu":
        raise ValueError("Labels must be a nonempty 1D array of integer IDs")
    ids, first, codes = np.unique(values, return_index=True, return_inverse=True)
    order = first.argsort()
    return ids[order], order.argsort()[codes]


def _match(y_true: ArrayLike, y_pred: ArrayLike):
    """Return compact label codes and the optimal class-by-cluster assignment."""
    classes, true = _encode(y_true)
    clusters, pred = _encode(y_pred)
    if true.size != pred.size:
        raise ValueError("True and predicted labels must have equal lengths")

    counts = np.zeros((len(classes), len(clusters)), dtype=np.int64)
    np.add.at(counts, (true, pred), 1)
    rows, cols = linear_sum_assignment(counts, maximize=True)
    mapping = dict(zip(clusters[cols].tolist(), classes[rows].tolist()))
    # -1 is outside the compact true class IDs, even when raw IDs are negative.
    aligned = np.full(len(clusters), -1, dtype=np.intp)
    aligned[cols] = rows
    return true, pred, aligned[pred], mapping


def hungarian_matching(y_true: ArrayLike, y_pred: ArrayLike) -> dict[int, int]:
    """Map predicted IDs to true IDs to maximize matches, omitting surplus clusters.

    Args:
        y_true: Integer class labels, shape (N,).
        y_pred: Integer cluster IDs, shape (N,).

    Returns:
        Dict from predicted cluster ID to its assigned class ID.
    """
    return _match(y_true, y_pred)[3]


def evaluate_clustering(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """Score two node-aligned vectors of integer labels without modifying either.

    Return unrounded ACC, arithmetic NMI, adjusted Rand index and macro F1.
    ACC and F1 share a single Hungarian assignment. Surplus clusters count as
    errors and all true classes enter the macro average. NMI and ARI use the
    original partitions, including any unmatched clusters.

    Args:
        y_true: Integer class labels, shape (N,).
        y_pred: Integer cluster IDs, shape (N,).

    Returns:
        Dict with fractions in [0, 1] (ARI in [-1, 1]) under the keys
        "acc", "nmi", "ari" and "macro_f1".

    Raises:
        ValueError: If the inputs are not equal-length 1D integer arrays.
    """
    true, pred, aligned, _ = _match(y_true, y_pred)
    correct = true == aligned
    # Per-class F1 = 2 TP / (true support + predicted support).
    support = np.bincount(true)
    tp = np.bincount(true[correct], minlength=len(support))
    predicted = np.bincount(aligned[aligned >= 0], minlength=len(support))
    return {
        "acc": float(correct.mean()),
        "nmi": float(
            normalized_mutual_info_score(true, pred, average_method="arithmetic")
        ),
        "ari": float(adjusted_rand_score(true, pred)),
        "macro_f1": float(np.mean(2 * tp / (support + predicted))),
    }
