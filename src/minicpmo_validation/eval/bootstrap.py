from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def bootstrap_mean_ci(
    values: Iterable[float],
    replicates: int = 10000,
    seed: int = 20260716,
    confidence: float = 0.95,
) -> dict[str, float | int | None]:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    mean = float(array.mean())
    if len(array) == 1 or replicates <= 0:
        return {"mean": mean, "ci_low": mean, "ci_high": mean, "n": int(len(array))}
    rng = np.random.default_rng(seed)
    # Chunk to bound peak memory for large replicate counts.
    means = np.empty(replicates, dtype=np.float64)
    chunk = 2048
    for start in range(0, replicates, chunk):
        end = min(replicates, start + chunk)
        indices = rng.integers(0, len(array), size=(end - start, len(array)))
        means[start:end] = array[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return {
        "mean": mean,
        "ci_low": float(np.quantile(means, alpha)),
        "ci_high": float(np.quantile(means, 1.0 - alpha)),
        "n": int(len(array)),
    }


def paired_bootstrap_difference(
    left: Iterable[float],
    right: Iterable[float],
    replicates: int = 10000,
    seed: int = 20260716,
) -> dict[str, float | int | None]:
    a = np.asarray(list(left), dtype=np.float64)
    b = np.asarray(list(right), dtype=np.float64)
    if len(a) != len(b):
        raise ValueError("Paired arrays must have equal length")
    valid = np.isfinite(a) & np.isfinite(b)
    return bootstrap_mean_ci((b - a)[valid], replicates=replicates, seed=seed)
