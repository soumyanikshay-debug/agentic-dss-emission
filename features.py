"""Phase 3 (Feature engineering): PCA, truncated Fourier terms, lag features."""
import numpy as np
from sklearn.decomposition import PCA


def fit_pca(Z_train: np.ndarray, var_target: float = 0.95) -> PCA:
    """Eq. (5): Cov(Z) v = lambda v, Y = Z V. Keep the fewest components that
    explain at least `var_target` of the variance."""
    full = PCA().fit(Z_train)
    n = int(np.searchsorted(np.cumsum(full.explained_variance_ratio_), var_target) + 1)
    return PCA(n_components=n).fit(Z_train)


def fourier_terms(t: np.ndarray, periods=(24.0, 168.0), order: int = 2) -> np.ndarray:
    """Eq. (6): sin/cos pairs up to `order` for each seasonal period."""
    cols = []
    for P in periods:
        for k in range(1, order + 1):
            cols.append(np.sin(2 * np.pi * k * t / P))
            cols.append(np.cos(2 * np.pi * k * t / P))
    return np.column_stack(cols)


def lag(x: np.ndarray, k: int) -> np.ndarray:
    out = np.empty_like(x, dtype=float)
    out[:k] = x[0]
    out[k:] = x[:-k]
    return out


def build_feature_matrix(Z, pcs, t, target_col=0, lags=(1, 2, 3, 24)):
    """F(t) = [PC scores | Fourier(24h, 168h) | lags of the target channel |
    rolling 24 h mean and sd of the target channel]."""
    y = Z[:, target_col]
    lag_cols = np.column_stack([lag(y, k) for k in lags])
    roll_mean = np.array([y[max(0, i - 23):i + 1].mean() for i in range(len(y))])
    roll_sd = np.array([y[max(0, i - 23):i + 1].std() for i in range(len(y))])
    F = np.column_stack([pcs, fourier_terms(t), Z, lag_cols, roll_mean, roll_sd])
    return F
