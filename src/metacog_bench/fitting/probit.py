"""Bounded no-intercept probit, adapted from the experiment's solver."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr


@dataclass
class ProbitResult:
    beta: np.ndarray
    loglike: float
    bic: float
    converged: bool
    iterations: int
    hit_bound: bool = False


def _loglike_grad(
    beta: np.ndarray, x: np.ndarray, y: np.ndarray, ridge: float
) -> tuple[float, np.ndarray]:
    eta = np.clip(x @ beta, -8.0, 8.0)
    phi = np.exp(-0.5 * eta * eta) / math.sqrt(2.0 * math.pi)
    p = np.clip(ndtr(eta), 1e-9, 1.0 - 1e-9)
    ll = float(
        np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)) - 0.5 * ridge * np.sum(beta * beta)
    )
    score = phi * (y / p - (1.0 - y) / (1.0 - p))
    return ll, x.T @ score - ridge * beta


def fit_probit_bounded(
    x: np.ndarray,
    y: np.ndarray,
    beta_bound: float = 10.0,
    ridge: float = 0.0,
    max_iter: int = 300,
) -> ProbitResult:
    """Fit after dropping nonfinite feature rows; retain finite boundary fits."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("Expected x shape (n,k) and y shape (n,).")
    if not np.isfinite(beta_bound) or beta_bound <= 0 or not np.isfinite(ridge) or ridge < 0:
        raise ValueError("beta_bound must be positive and ridge nonnegative, both finite.")
    if not np.isin(y[np.isfinite(y)], [0.0, 1.0]).all():
        raise ValueError("Probit outcomes must be binary 0/1.")
    mask = np.isfinite(x).all(axis=1) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n, k = x.shape
    if n == 0 or k == 0 or np.unique(y).size < 2:
        return ProbitResult(np.full(k, np.nan), float("nan"), float("nan"), False, 0)
    bound = float(beta_bound)

    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        ll, grad = _loglike_grad(beta, x, y, ridge)
        return -ll, -grad

    result = minimize(
        objective,
        np.zeros(k),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-bound, bound)] * k,
        options={"maxiter": max_iter, "ftol": 1e-9, "gtol": 1e-6},
    )
    beta = np.asarray(result.x, dtype=float)
    ll, _ = _loglike_grad(beta, x, y, 0.0)
    bic = -2.0 * ll + k * math.log(n)
    hit_bound = bool(np.any(np.isclose(np.abs(beta), bound, rtol=0.0, atol=1e-6)))
    return ProbitResult(beta, ll, bic, bool(result.success), int(result.nit), hit_bound)
