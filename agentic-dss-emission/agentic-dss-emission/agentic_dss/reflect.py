"""Phase 8 (Self-reflection): CUSUM drift detection and recalibration."""
import numpy as np


def cusum(x, mu0: float, k: float, h: float, freeze=None):
    """Eq. (24): C_t = max(0, C_{t-1} + (x_t - mu0 - k)); drift when C_t > h.

    `freeze` (bool array) pauses accumulation during confirmed violation windows,
    so the statistic isolates slow baseline drift rather than re-triggering on
    transient events already caught by the anomaly detector.
    Returns (C, first index where C > h or None).
    """
    C = np.zeros(len(x))
    alarm = None
    for i in range(1, len(x)):
        if freeze is not None and freeze[i]:
            C[i] = C[i - 1]
            continue
        C[i] = max(0.0, C[i - 1] + (x[i] - mu0 - k))
        if alarm is None and C[i] > h:
            alarm = i
    return C, alarm


def online_update(theta, grad, eta: float):
    """Eq. (23): theta_{t+1} = theta_t - eta * grad L(theta_t)."""
    return theta - eta * grad
