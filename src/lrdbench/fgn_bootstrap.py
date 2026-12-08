"""Exact Durbin-Levinson unknown-mean fGn MLE and parametric bootstrap sampler."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from lrdbench.generators._signal import fgn_autocovariance, sample_fgn_batch


def profiled_fgn_unknown_mean_nll(x: np.ndarray, hurst: float) -> tuple[float, float, float]:
    """Evaluate exact twice negative log-likelihood for unknown-mean Gaussian fGn.

    Uses the :math:`O(n^2)` Durbin-Levinson recursion to whiten ``[x, 1]`` against
    the stationary Toeplitz unit-variance fGn correlation matrix ``R(H)``, profiling
    the GLS mean ``mu`` and marginal innovation variance ``sigma^2 = Q(H) / n``.

    Args:
        x: 1-D finite observation vector of length at least 2.
        hurst: Candidate Hurst parameter strictly in ``(0, 1)``.

    Returns:
        Tuple ``(twice_neg_loglik, profiled_variance, gls_mean)``.

    Raises:
        ValueError: If inputs are invalid, ``hurst`` is out of range, or the
            Toeplitz predictor variance/GLS quadratic form becomes non-positive.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2 or not np.isfinite(arr).all():
        raise ValueError("profiled_fgn_unknown_mean_nll requires finite 1-D vector of length >= 2")
    h_f = float(hurst)
    if not math.isfinite(h_f) or not (0.0 < h_f < 1.0):
        raise ValueError("hurst must lie in (0, 1)")
    n = int(arr.size)
    r = fgn_autocovariance(h_f, n)
    phi = np.empty(n, dtype=np.float64)
    v = float(r[0])
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError("non-positive initial Toeplitz variance")
    logdet = math.log(v)
    ex0 = float(arr[0])
    inv_v0 = 1.0 / v
    yy = ex0 * ex0 * inv_v0
    y1 = ex0 * inv_v0
    s11 = inv_v0
    x_rev = arr[::-1]
    for k in range(1, n):
        acc = (
            float(r[1])
            if k == 1
            else float(r[k]) - float(np.dot(phi[: k - 1], r[k - 1 : 0 : -1]))
        )
        kap = acc / v
        if k > 1:
            old = phi[: k - 1].copy()
            phi[: k - 1] = old - kap * old[::-1]
        phi[k - 1] = kap
        v *= 1.0 - kap * kap
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError("non-positive Durbin-Levinson conditional variance")
        logdet += math.log(v)
        px = float(np.dot(phi[:k], x_rev[n - k :]))
        ex = float(arr[k]) - px
        e1 = 1.0 - float(np.sum(phi[:k]))
        inv_v = 1.0 / v
        yy += ex * ex * inv_v
        y1 += ex * e1 * inv_v
        s11 += e1 * e1 * inv_v
    if not math.isfinite(s11) or s11 <= 0.0:
        raise ValueError("non-positive GLS intercept precision")
    mu = float(y1 / s11)
    q = float(yy - mu * y1)
    var = float(q / n)
    if not math.isfinite(var) or var <= 0.0:
        raise ValueError("non-positive profiled variance")
    obj = float(n * math.log(var) + logdet)
    return obj, var, mu


def fit_unknown_mean_fgn(
    x: np.ndarray,
    *,
    bounds: tuple[float, float] = (0.01, 0.99),
    grid_points: int = 11,
    xatol: float = 1e-5,
    boundary_tol: float = 1e-3,
) -> dict[str, Any]:
    """Fit unknown-mean stationary Gaussian fGn by coarse-bracketed profiled MLE.

    Args:
        x: 1-D non-constant finite series of length at least 64.
        bounds: Closed optimization box ``(low, high)`` within ``(0, 1)``.
        grid_points: Number of coarse initial grid points across ``bounds``.
        xatol: Absolute Hurst tolerance passed to Brent bounded optimization.
        boundary_tol: Distance from either bound flagging ``boundary_hit``.

    Returns:
        Dictionary containing fitted parameters ``H``, ``sigma``, ``mean``,
        ``objective``, ``bounds``, ``boundary_hit``, ``optimizer_success``,
        and ``covariance_diagonal_jitter``.

    Raises:
        ValueError: If series or optimization bounds are invalid or optimizer fails.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 64 or not np.isfinite(arr).all() or np.ptp(arr) == 0.0:
        raise ValueError("fit_unknown_mean_fgn requires a finite non-constant 1-D vector of length >= 64")
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (0.0 < lo < hi < 1.0):
        raise ValueError("bounds must satisfy 0 < low < high < 1")
    if grid_points < 3:
        raise ValueError("grid_points must be at least 3")
    loc = float(np.mean(arr))
    scale = float(np.max(np.abs(arr - loc)))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("series must have positive scale")
    z = (arr - loc) / scale
    grid = np.linspace(lo, hi, int(grid_points))
    objectives = [profiled_fgn_unknown_mean_nll(z, float(h))[0] for h in grid]
    idx = int(np.argmin(objectives))
    bracket = (float(grid[max(0, idx - 1)]), float(grid[min(len(grid) - 1, idx + 1)]))
    result = minimize_scalar(
        lambda h: profiled_fgn_unknown_mean_nll(z, float(h))[0],
        bounds=bracket,
        method="bounded",
        options={"xatol": float(xatol), "maxiter": 100},
    )
    if not result.success or not math.isfinite(result.fun):
        raise ValueError("fGn likelihood optimizer failed")
    h_hat = float(result.x) if float(result.fun) <= objectives[idx] else float(grid[idx])
    obj_z, var_z, mu_z = profiled_fgn_unknown_mean_nll(z, h_hat)
    return {
        "model": "stationary_gaussian_fgn_unknown_mean",
        "H": h_hat,
        "sigma": math.sqrt(var_z) * scale,
        "mean": loc + scale * mu_z,
        "objective": obj_z + 2.0 * float(arr.size) * math.log(scale),
        "bounds": (lo, hi),
        "boundary_hit": min(h_hat - lo, hi - h_hat) <= float(boundary_tol),
        "optimizer_success": True,
        "covariance_diagonal_jitter": 0.0,
    }


def sample_fitted_fgn(
    model: Mapping[str, Any],
    n: int,
    draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw ``draws`` independent length-``n`` series from a fitted unknown-mean fGn model.

    Adds back the fitted GLS ``model['mean']`` so uncentered increment-path
    estimators see realistic offset trajectories without leaking benchmark truth.

    Args:
        model: Dictionary returned by :func:`fit_unknown_mean_fgn`.
        n: Target series length (``n >= 2``).
        draws: Number of independent bootstrap series to generate (``draws >= 1``).
        rng: NumPy random generator instance.

    Returns:
        2-D ``float64`` array of shape ``(draws, n)``.
    """
    h = float(model["H"])
    sigma = float(model["sigma"])
    mean = float(model["mean"])
    centered = sample_fgn_batch(n, h, draws, rng, sigma=sigma)
    return np.asarray(mean + centered, dtype=np.float64)
