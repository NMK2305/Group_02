"""Clustering metrics: ACC and macro F1 after Hungarian matching, NMI, ARI."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn import metrics

METRICS = ("ACC", "NMI", "ARI", "F1")


def match_clusters(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Map cluster IDs to class IDs with the Kuhn-Munkres algorithm.

    Args:
        y_true: class labels (N,).
        y_pred: cluster labels (N,).

    Returns:
        Cluster labels relabelled to maximize agreement with y_true.
    """
    k = int(max(y_true.max(), y_pred.max()) + 1)
    counts = np.zeros((k, k), dtype=np.int64)
    np.add.at(counts, (y_pred, y_true), 1)
    rows, cols = linear_sum_assignment(-counts)
    mapping = np.empty(k, dtype=np.int64)
    mapping[rows] = cols
    return mapping[y_pred]


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return ACC, NMI, ARI and macro F1 as percentages.

    Args:
        y_true: class labels (N,), used for evaluation only.
        y_pred: cluster labels (N,).

    Returns:
        Dict with keys "ACC", "NMI", "ARI", "F1".
    """
    mapped = match_clusters(y_true, y_pred)
    return {
        "ACC": 100 * metrics.accuracy_score(y_true, mapped),
        "NMI": 100 * metrics.normalized_mutual_info_score(y_true, y_pred),
        "ARI": 100 * metrics.adjusted_rand_score(y_true, y_pred),
        "F1": 100 * metrics.f1_score(y_true, mapped, average="macro"),
    }


def summarize(results: list, which: str = "final") -> dict:
    """Mean and standard deviation of each metric across runs.

    Args:
        results: outputs of `train`.
        which: "final" or "best".

    Returns:
        Dict {metric: (mean, std)}.
    """
    return {
        m: (float(np.mean([r[which][m] for r in results])), float(np.std([r[which][m] for r in results])))
        for m in METRICS
    }
