"""Pure-NumPy diagnostics for JEPA latent geometry, rollout drift, and CEM planning shortcuts."""

from __future__ import annotations

from typing import Any

import numpy as np

_TRAPZ = getattr(np, "trapezoid", None) or np.trapz


def to_numpy(x: Any) -> np.ndarray:
    """Convert an array-like object or PyTorch tensor into a float64 NumPy array."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    arr = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input array contains non-finite values (NaN or Inf).")
    return arr


def _validate_embeddings_2d(embeddings: Any) -> np.ndarray:
    arr = to_numpy(embeddings)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D array (N, D), got shape {arr.shape}.")
    return arr


def effective_rank(embeddings: Any, eps: float = 1e-12) -> float:
    """Compute RankMe effective rank exp(-sum p_i log p_i) over centered singular values."""
    x = _validate_embeddings_2d(embeddings)
    x_centered = x - np.mean(x, axis=0, keepdims=True)
    singular_values = np.linalg.svd(x_centered, compute_uv=False)
    total = float(np.sum(singular_values))
    if total <= eps:
        return 0.0
    probs = singular_values / total
    probs = probs[probs > eps]
    entropy = -float(np.sum(probs * np.log(probs)))
    return float(np.exp(entropy))


def isotropy_metrics(embeddings: Any, eps: float = 1e-12) -> dict[str, float]:
    """Compute effective rank, rank ratio, per-dimension std summary, and off-diag covariance norm."""
    x = _validate_embeddings_2d(embeddings)
    n, d = x.shape
    erank = effective_rank(x, eps=eps)
    ddof = 1 if n > 1 else 0
    stds = np.std(x, axis=0, ddof=ddof)
    cov = np.atleast_2d(np.cov(x, rowvar=False, ddof=ddof))
    off_diag = cov - np.diag(np.diag(cov))
    return {
        "effective_rank": erank,
        "rank_ratio": float(erank / float(d)),
        "std_mean": float(np.mean(stds)),
        "std_min": float(np.min(stds)),
        "std_max": float(np.max(stds)),
        "off_diag_cov_norm": float(np.linalg.norm(off_diag, ord="fro")),
    }


def epps_pulley_1d(z: Any, t_grid: Any | None = None) -> float:
    """Compute the univariate Epps-Pulley test statistic against N(0, 1)."""
    z_1d = to_numpy(z).reshape(-1)
    if z_1d.size == 0:
        raise ValueError("Input z must be non-empty.")

    grid = np.linspace(-5.0, 5.0, 41) if t_grid is None else to_numpy(t_grid).reshape(-1)
    if grid.size < 2:
        raise ValueError("t_grid must contain at least 2 points.")

    # Accumulate the empirical characteristic function in chunks to bound peak memory.
    n = z_1d.size
    ecf_real = np.zeros_like(grid)
    ecf_imag = np.zeros_like(grid)
    chunk_size = 8192
    for start in range(0, n, chunk_size):
        angles = np.outer(z_1d[start : start + chunk_size], grid)
        ecf_real += np.sum(np.cos(angles), axis=0)
        ecf_imag += np.sum(np.sin(angles), axis=0)
    ecf_real /= float(n)
    ecf_imag /= float(n)

    weight = np.exp(-0.5 * grid**2)
    integrand = ((ecf_real - weight) ** 2 + ecf_imag**2) * weight
    return float(_TRAPZ(integrand, grid))


def sliced_gaussianity(
    embeddings: Any,
    num_random_slices: int = 64,
    top_k: int = 4,
    seed: int = 0,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Compare Epps-Pulley statistics on random slices vs. SVD principal and minor axes."""
    x = _validate_embeddings_2d(embeddings)
    n, d = x.shape
    if num_random_slices < 1:
        raise ValueError("num_random_slices must be >= 1.")
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    rng = np.random.default_rng(seed)
    raw_dirs = rng.normal(size=(num_random_slices, d))
    norms = np.linalg.norm(raw_dirs, axis=1, keepdims=True)
    # Re-draw rare near-zero vectors deterministically via safe fallback unit basis.
    norms = np.maximum(norms, eps)
    rand_dirs = raw_dirs / norms
    rand_scores = np.array([epps_pulley_1d(x @ u) for u in rand_dirs], dtype=np.float64)

    x_centered = x - np.mean(x, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x_centered, full_matrices=(n < d))
    k_eff = min(top_k, d)
    principal_scores = [epps_pulley_1d(x @ v) for v in vt[:k_eff]]
    minor_scores = [epps_pulley_1d(x @ v) for v in vt[-k_eff:]]

    random_mean = float(np.mean(rand_scores))
    random_max = float(np.max(rand_scores))
    principal_max = float(np.max(principal_scores))
    minor_max = float(np.max(minor_scores))
    blind_spot_gap = float(max(principal_max, minor_max) - random_mean)

    return {
        "random_mean": random_mean,
        "random_max": random_max,
        "principal_max": principal_max,
        "minor_max": minor_max,
        "blind_spot_gap": blind_spot_gap,
    }


def rollout_drift_metrics(
    pred_latents: Any,
    true_latents: Any,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Measure multi-step latent rollout error and cosine alignment across (B, T, D)."""
    pred = to_numpy(pred_latents)
    true = to_numpy(true_latents)
    if pred.ndim != 3 or true.shape != pred.shape:
        raise ValueError(
            f"Expected matching 3D arrays (B, T, D), got {pred.shape} and {true.shape}."
        )
    if min(pred.shape) == 0:
        raise ValueError(f"Rollout arrays must be non-empty, got shape {pred.shape}.")

    per_step_mse = np.mean((pred - true) ** 2, axis=(0, 2))
    dot = np.sum(pred * true, axis=-1)
    pred_norm = np.linalg.norm(pred, axis=-1)
    true_norm = np.linalg.norm(true, axis=-1)
    denom = np.maximum(pred_norm * true_norm, eps)
    per_step_cosine = np.mean(dot / denom, axis=0)

    mean_mse = float(np.mean(per_step_mse))
    terminal_mse = float(per_step_mse[-1])
    drift_ratio = float(per_step_mse[-1] / max(float(per_step_mse[0]), eps))

    return {
        "per_step_mse": [float(v) for v in per_step_mse],
        "per_step_cosine": [float(v) for v in per_step_cosine],
        "mean_mse": mean_mse,
        "terminal_mse": terminal_mse,
        "drift_ratio": drift_ratio,
    }


def planning_shortcut_metrics(
    planned_latents: Any,
    support_latents: Any,
    k: int = 5,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Detect off-manifold intermediate shortcuts along a planned trajectory (H, D)."""
    planned = _validate_embeddings_2d(planned_latents)
    support = _validate_embeddings_2d(support_latents)
    if planned.shape[1] != support.shape[1]:
        raise ValueError(
            f"Embedding dim mismatch: planned D={planned.shape[1]} vs support D={support.shape[1]}."
        )
    if k < 1:
        raise ValueError("k must be >= 1.")

    h = planned.shape[0]
    k_eff = min(k, support.shape[0])
    per_step_nn = np.empty(h, dtype=np.float64)

    for step in range(h):
        dists = np.linalg.norm(support - planned[step], axis=1)
        nearest_k = np.partition(dists, k_eff - 1)[:k_eff]
        per_step_nn[step] = float(np.mean(nearest_k))

    max_nn_dist = float(np.max(per_step_nn))
    terminal_nn_dist = float(per_step_nn[-1])
    if h >= 3:
        intermediate_max = float(np.max(per_step_nn[1:-1]))
        shortcut_ratio = float(intermediate_max / max(terminal_nn_dist, eps))
    else:
        shortcut_ratio = 1.0

    return {
        "per_step_nn_dist": [float(v) for v in per_step_nn],
        "max_nn_dist": max_nn_dist,
        "terminal_nn_dist": terminal_nn_dist,
        "shortcut_ratio": shortcut_ratio,
    }
