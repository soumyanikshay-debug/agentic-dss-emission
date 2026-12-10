"""Phases 4-6: forecasting, anomaly/violation detection, exact Shapley explainability."""
from itertools import combinations
from math import factorial
import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

from .features import fourier_terms


# ---------------------------------------------------------------- Phase 4
def make_forecast_target(y: np.ndarray, horizon: int):
    """Return (index of usable rows, target y(t + horizon))."""
    idx = np.arange(len(y) - horizon)
    return idx, y[idx + horizon]


def fit_forecaster(F, y_target, alpha: float = 1.0, sample_weight=None) -> Ridge:
    """Ridge regression: a lightweight, fully reproducible surrogate for the
    LSTM / Transformer core of Section V.D (Eqs. 7-12)."""
    return Ridge(alpha=alpha).fit(F, y_target, sample_weight=sample_weight)


def rmse(y_hat, y):
    return float(np.sqrt(np.mean((np.asarray(y_hat) - np.asarray(y)) ** 2)))   # Eq. (13)


def mape(y_hat, y):
    y = np.asarray(y)
    return float(100 * np.mean(np.abs((y - np.asarray(y_hat)) / y)))           # Eq. (14)


# ---------------------------------------------------------------- Phase 5
def deseasonalise(x: np.ndarray, t: np.ndarray, fit_rows: np.ndarray):
    """Remove the deterministic diurnal/weekly pattern (Fourier regression fitted
    on `fit_rows`). The control chart then watches the residual, because the
    daily cycle itself is expected behaviour, not an anomaly."""
    B = np.column_stack([np.ones_like(t, dtype=float), t / 1000.0, fourier_terms(t)])
    coef, *_ = np.linalg.lstsq(B[fit_rows], x[fit_rows], rcond=None)
    return x - B @ coef


def ewma(x: np.ndarray, lam: float = 0.2, L: float = 3.0, mu0=None, sigma=None):
    """Eq. (16): S_t = lam x_t + (1 - lam) S_{t-1};
    UCL/LCL = mu0 +/- L sigma sqrt(lam / (2 - lam))."""
    mu0 = float(np.mean(x)) if mu0 is None else mu0
    sigma = float(np.std(x)) if sigma is None else sigma
    S = np.empty_like(x, dtype=float)
    S[0] = mu0
    for i in range(1, len(x)):
        S[i] = lam * x[i] + (1 - lam) * S[i - 1]
    half = L * sigma * np.sqrt(lam / (2 - lam))
    return S, mu0 + half, mu0 - half


def pca_reconstruction_error(Z, pca):
    """Eq. (15): e_t = || x_t - x_hat_t ||^2 using the PCA projection."""
    Z_hat = pca.inverse_transform(pca.transform(Z))
    return np.sum((Z - Z_hat) ** 2, axis=1)


def fit_violation_model(X, labels) -> LogisticRegression:
    """Eq. (17): P(violation_t = 1 | f_t) = sigmoid(w . f_t + b)."""
    return LogisticRegression(class_weight="balanced", max_iter=2000).fit(X, labels)


def auroc(labels, scores):
    """Eq. (18)."""
    fpr, tpr, _ = roc_curve(labels, scores)
    return float(roc_auc_score(labels, scores)), fpr, tpr


# ---------------------------------------------------------------- Phase 6
def exact_shapley(f, x: np.ndarray, background: np.ndarray):
    """Eq. (19), exact, by enumerating all 2^|F| coalitions.

    f(S) is the model output with features in S taken from `x` and the rest held
    at `background` (interventional value function). Returns (phi, f(F), f(empty)).
    Tractable only for small feature sets (here 5 features -> 32 coalitions).
    """
    n = len(x)

    def value(S):
        z = background.copy()
        z[list(S)] = x[list(S)]
        return float(f(z[None, :])[0])

    phi = np.zeros(n)
    for i in range(n):
        others = [j for j in range(n) if j != i]
        for r in range(n):
            for S in combinations(others, r):
                w = factorial(len(S)) * factorial(n - len(S) - 1) / factorial(n)
                phi[i] += w * (value(S + (i,)) - value(S))
    return phi, value(tuple(range(n))), value(())
