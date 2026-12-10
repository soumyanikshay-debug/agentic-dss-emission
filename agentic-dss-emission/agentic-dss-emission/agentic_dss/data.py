"""Phase 1 (Perception) input: seeded synthetic multi-sensor emission stream.

Generates N = 5 correlated channels (CO2, SO2, NOx stack readings, ambient PM2.5,
fugitive CH4) at hourly resolution, with:
  * baseline level + slow linear trend (plant-load creep)
  * diurnal (24 h) and weekly (168 h) Fourier components
  * Gaussian sensor noise and a shared latent "plant load" factor (correlation)
  * three correlated multi-channel violation episodes (Hann-windowed spikes)
  * a discrete baseline step on CO2 and NOx (concept drift)
  * random sensor dropouts (missingness) to exercise imputation
"""
from dataclasses import dataclass, field
import numpy as np

CHANNELS = ["CO2", "SO2", "NOx", "PM2.5", "CH4"]


@dataclass
class SimConfig:
    seed: int = 42
    T: int = 2400                       # hours (100 days)
    baseline: tuple = (420.0, 20.0, 40.0, 35.0, 2.0)
    trend_per_1000h: tuple = (4.0, 0.3, 0.6, 0.4, 0.02)
    diurnal_amp: tuple = (12.0, 2.0, 4.0, 5.0, 0.10)
    weekly_amp: tuple = (4.0, 0.8, 1.5, 2.0, 0.04)
    noise_sd: tuple = (3.0, 0.6, 1.2, 2.0, 0.05)
    load_loading: tuple = (4.0, 0.8, 1.6, 1.5, 0.06)   # shared latent factor
    episode_centers: tuple = (310, 775, 1220)
    episode_width: int = 36                             # hours (Hann window)
    episode_amp: tuple = (35.0, 4.0, 12.0, 6.0, 0.15)   # largest on CO2/NOx
    drift_t: int = 1500
    drift_step: tuple = (10.0, 0.0, 3.0, 0.0, 0.0)      # CO2 and NOx only
    missing_rate: float = 0.02


@dataclass
class SimData:
    X_true: np.ndarray            # (T, N) ground truth, no missing values
    X_obs: np.ndarray             # (T, N) with NaNs (sensor dropouts)
    mask: np.ndarray              # (T, N) True where a value was dropped
    labels: np.ndarray            # (T,) 1 inside an injected violation episode
    t: np.ndarray                 # (T,) hour index
    channels: list = field(default_factory=lambda: list(CHANNELS))
    config: SimConfig = None


def generate(cfg: SimConfig = SimConfig()) -> SimData:
    rng = np.random.default_rng(cfg.seed)
    T, N = cfg.T, len(CHANNELS)
    t = np.arange(T)

    # shared latent plant-load factor: smooth AR(1) process -> channel correlation
    load = np.zeros(T)
    eps = rng.normal(0, 1, T)
    for i in range(1, T):
        load[i] = 0.95 * load[i - 1] + np.sqrt(1 - 0.95 ** 2) * eps[i]

    X = np.zeros((T, N))
    for j in range(N):
        X[:, j] = (
            cfg.baseline[j]
            + cfg.trend_per_1000h[j] * t / 1000.0
            + cfg.diurnal_amp[j] * np.sin(2 * np.pi * t / 24.0)
            + 0.4 * cfg.diurnal_amp[j] * np.cos(2 * np.pi * 2 * t / 24.0)
            + cfg.weekly_amp[j] * np.sin(2 * np.pi * t / 168.0)
            + cfg.load_loading[j] * load
            + rng.normal(0, cfg.noise_sd[j], T)
        )

    # (i) violation episodes: Hann-windowed correlated spikes
    labels = np.zeros(T, dtype=int)
    w = cfg.episode_width
    hann = np.hanning(w)
    for c in cfg.episode_centers:
        s = c - w // 2
        for j in range(N):
            X[s:s + w, j] += cfg.episode_amp[j] * hann
        core = hann > 0.25                     # label the visible part of the spike
        labels[s:s + w][core] = 1

    # (ii) concept drift: discrete baseline step on CO2 and NOx
    for j in range(N):
        X[cfg.drift_t:, j] += cfg.drift_step[j]

    # (iii) random sensor dropouts
    mask = rng.random((T, N)) < cfg.missing_rate
    X_obs = X.copy()
    X_obs[mask] = np.nan

    return SimData(X_true=X, X_obs=X_obs, mask=mask, labels=labels, t=t, config=cfg)
