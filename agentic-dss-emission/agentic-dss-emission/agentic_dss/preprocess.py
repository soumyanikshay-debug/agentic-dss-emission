"""Phase 2 (Pre-processing): KNN imputation, z-score normalisation, IQR outlier screen."""
import numpy as np
from sklearn.impute import KNNImputer


def knn_impute(X_obs: np.ndarray, k: int = 5) -> np.ndarray:
    """Eq. (3): fill each missing reading from the k nearest time points,
    measured on the other (correlated) sensor channels."""
    return KNNImputer(n_neighbors=k, weights="distance").fit_transform(X_obs)


def imputation_rmse(X_imp, X_true, mask) -> float:
    return float(np.sqrt(np.mean((X_imp[mask] - X_true[mask]) ** 2)))


class ZScaler:
    """Eq. (4): z_i(t) = (x_i(t) - mu_i) / sigma_i. Statistics (mu, sigma) are
    owned by the Perception layer and refreshed by the self-reflection phase."""

    def fit(self, X):
        self.mu = X.mean(axis=0)
        self.sigma = X.std(axis=0) + 1e-12
        return self

    def transform(self, X):
        return (X - self.mu) / self.sigma

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def iqr_outliers(X: np.ndarray) -> np.ndarray:
    """Flag x < Q1 - 1.5 IQR or x > Q3 + 1.5 IQR, per channel."""
    q1, q3 = np.percentile(X, [25, 75], axis=0)
    iqr = q3 - q1
    return (X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)
