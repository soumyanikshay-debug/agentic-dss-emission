"""Phase 7 (Decision & recommendation): composite risk index and threshold policy."""
import numpy as np

MONITOR, MITIGATE, ALERT = "MONITOR", "MITIGATE", "ALERT"


def minmax(x, lo=None, hi=None):
    lo = np.min(x) if lo is None else lo
    hi = np.max(x) if hi is None else hi
    return np.clip((x - lo) / (hi - lo + 1e-12), 0.0, 1.0)


def risk_index(p_violation, anomaly_score, forecast_dev, alpha=0.5, beta=0.3, gamma=0.2):
    """Eq. (20): R_t = alpha P_viol + beta s(t) + gamma |y_hat - y_target|,
    with every term scaled to [0, 1] and alpha + beta + gamma = 1."""
    assert abs(alpha + beta + gamma - 1.0) < 1e-9
    return alpha * p_violation + beta * anomaly_score + gamma * forecast_dev


def policy(R, tau_mitigate=0.16, tau_alert=0.30):
    """Eq. (21): three-tier threshold policy pi(R_t)."""
    R = np.asarray(R)
    a = np.full(R.shape, MONITOR, dtype=object)
    a[(R > tau_mitigate) & (R <= tau_alert)] = MITIGATE
    a[R > tau_alert] = ALERT
    return a
