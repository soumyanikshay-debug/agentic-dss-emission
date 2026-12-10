"""Streamlit dashboard for the Agentic DSS emission-monitoring pipeline.

    pip install -r requirements.txt
    streamlit run app.py

Runs the full pipeline (run_pipeline.main) for the chosen seed, then shows
the KPIs, the sensor stream, forecast, EWMA chart, risk index and decisions,
Shapley attribution, CUSUM drift detection and the per-hour decision log.
"""
import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


# --------------------------------------------------------------------------- #
# Self-contained fallback: if the agentic_dss package / run_pipeline.py are not
# next to this file (e.g. only app.py + requirements.txt were uploaded), load an
# embedded copy so the dashboard still runs.
# --------------------------------------------------------------------------- #
import sys as _sys, types as _types
try:
    import run_pipeline  # noqa: F401
    from agentic_dss import data  # noqa: F401
except ImportError:
    _EMBEDDED = {'__init__': '"""Agentic Decision Support System for industrial emission monitoring."""\n', 'features': '"""Phase 3 (Feature engineering): PCA, truncated Fourier terms, lag features."""\nimport numpy as np\nfrom sklearn.decomposition import PCA\n\n\ndef fit_pca(Z_train: np.ndarray, var_target: float = 0.95) -> PCA:\n    """Eq. (5): Cov(Z) v = lambda v, Y = Z V. Keep the fewest components that\n    explain at least `var_target` of the variance."""\n    full = PCA().fit(Z_train)\n    n = int(np.searchsorted(np.cumsum(full.explained_variance_ratio_), var_target) + 1)\n    return PCA(n_components=n).fit(Z_train)\n\n\ndef fourier_terms(t: np.ndarray, periods=(24.0, 168.0), order: int = 2) -> np.ndarray:\n    """Eq. (6): sin/cos pairs up to `order` for each seasonal period."""\n    cols = []\n    for P in periods:\n        for k in range(1, order + 1):\n            cols.append(np.sin(2 * np.pi * k * t / P))\n            cols.append(np.cos(2 * np.pi * k * t / P))\n    return np.column_stack(cols)\n\n\ndef lag(x: np.ndarray, k: int) -> np.ndarray:\n    out = np.empty_like(x, dtype=float)\n    out[:k] = x[0]\n    out[k:] = x[:-k]\n    return out\n\n\ndef build_feature_matrix(Z, pcs, t, target_col=0, lags=(1, 2, 3, 24)):\n    """F(t) = [PC scores | Fourier(24h, 168h) | lags of the target channel |\n    rolling 24 h mean and sd of the target channel]."""\n    y = Z[:, target_col]\n    lag_cols = np.column_stack([lag(y, k) for k in lags])\n    roll_mean = np.array([y[max(0, i - 23):i + 1].mean() for i in range(len(y))])\n    roll_sd = np.array([y[max(0, i - 23):i + 1].std() for i in range(len(y))])\n    F = np.column_stack([pcs, fourier_terms(t), Z, lag_cols, roll_mean, roll_sd])\n    return F\n', 'data': '"""Phase 1 (Perception) input: seeded synthetic multi-sensor emission stream.\n\nGenerates N = 5 correlated channels (CO2, SO2, NOx stack readings, ambient PM2.5,\nfugitive CH4) at hourly resolution, with:\n  * baseline level + slow linear trend (plant-load creep)\n  * diurnal (24 h) and weekly (168 h) Fourier components\n  * Gaussian sensor noise and a shared latent "plant load" factor (correlation)\n  * three correlated multi-channel violation episodes (Hann-windowed spikes)\n  * a discrete baseline step on CO2 and NOx (concept drift)\n  * random sensor dropouts (missingness) to exercise imputation\n"""\nfrom dataclasses import dataclass, field\nimport numpy as np\n\nCHANNELS = ["CO2", "SO2", "NOx", "PM2.5", "CH4"]\n\n\n@dataclass\nclass SimConfig:\n    seed: int = 42\n    T: int = 2400                       # hours (100 days)\n    baseline: tuple = (420.0, 20.0, 40.0, 35.0, 2.0)\n    trend_per_1000h: tuple = (4.0, 0.3, 0.6, 0.4, 0.02)\n    diurnal_amp: tuple = (12.0, 2.0, 4.0, 5.0, 0.10)\n    weekly_amp: tuple = (4.0, 0.8, 1.5, 2.0, 0.04)\n    noise_sd: tuple = (3.0, 0.6, 1.2, 2.0, 0.05)\n    load_loading: tuple = (4.0, 0.8, 1.6, 1.5, 0.06)   # shared latent factor\n    episode_centers: tuple = (310, 775, 1220)\n    episode_width: int = 36                             # hours (Hann window)\n    episode_amp: tuple = (35.0, 4.0, 12.0, 6.0, 0.15)   # largest on CO2/NOx\n    drift_t: int = 1500\n    drift_step: tuple = (10.0, 0.0, 3.0, 0.0, 0.0)      # CO2 and NOx only\n    missing_rate: float = 0.02\n\n\n@dataclass\nclass SimData:\n    X_true: np.ndarray            # (T, N) ground truth, no missing values\n    X_obs: np.ndarray             # (T, N) with NaNs (sensor dropouts)\n    mask: np.ndarray              # (T, N) True where a value was dropped\n    labels: np.ndarray            # (T,) 1 inside an injected violation episode\n    t: np.ndarray                 # (T,) hour index\n    channels: list = field(default_factory=lambda: list(CHANNELS))\n    config: SimConfig = None\n\n\ndef generate(cfg: SimConfig = SimConfig()) -> SimData:\n    rng = np.random.default_rng(cfg.seed)\n    T, N = cfg.T, len(CHANNELS)\n    t = np.arange(T)\n\n    # shared latent plant-load factor: smooth AR(1) process -> channel correlation\n    load = np.zeros(T)\n    eps = rng.normal(0, 1, T)\n    for i in range(1, T):\n        load[i] = 0.95 * load[i - 1] + np.sqrt(1 - 0.95 ** 2) * eps[i]\n\n    X = np.zeros((T, N))\n    for j in range(N):\n        X[:, j] = (\n            cfg.baseline[j]\n            + cfg.trend_per_1000h[j] * t / 1000.0\n            + cfg.diurnal_amp[j] * np.sin(2 * np.pi * t / 24.0)\n            + 0.4 * cfg.diurnal_amp[j] * np.cos(2 * np.pi * 2 * t / 24.0)\n            + cfg.weekly_amp[j] * np.sin(2 * np.pi * t / 168.0)\n            + cfg.load_loading[j] * load\n            + rng.normal(0, cfg.noise_sd[j], T)\n        )\n\n    # (i) violation episodes: Hann-windowed correlated spikes\n    labels = np.zeros(T, dtype=int)\n    w = cfg.episode_width\n    hann = np.hanning(w)\n    for c in cfg.episode_centers:\n        s = c - w // 2\n        for j in range(N):\n            X[s:s + w, j] += cfg.episode_amp[j] * hann\n        core = hann > 0.25                     # label the visible part of the spike\n        labels[s:s + w][core] = 1\n\n    # (ii) concept drift: discrete baseline step on CO2 and NOx\n    for j in range(N):\n        X[cfg.drift_t:, j] += cfg.drift_step[j]\n\n    # (iii) random sensor dropouts\n    mask = rng.random((T, N)) < cfg.missing_rate\n    X_obs = X.copy()\n    X_obs[mask] = np.nan\n\n    return SimData(X_true=X, X_obs=X_obs, mask=mask, labels=labels, t=t, config=cfg)\n', 'preprocess': '"""Phase 2 (Pre-processing): KNN imputation, z-score normalisation, IQR outlier screen."""\nimport numpy as np\nfrom sklearn.impute import KNNImputer\n\n\ndef knn_impute(X_obs: np.ndarray, k: int = 5) -> np.ndarray:\n    """Eq. (3): fill each missing reading from the k nearest time points,\n    measured on the other (correlated) sensor channels."""\n    return KNNImputer(n_neighbors=k, weights="distance").fit_transform(X_obs)\n\n\ndef imputation_rmse(X_imp, X_true, mask) -> float:\n    return float(np.sqrt(np.mean((X_imp[mask] - X_true[mask]) ** 2)))\n\n\nclass ZScaler:\n    """Eq. (4): z_i(t) = (x_i(t) - mu_i) / sigma_i. Statistics (mu, sigma) are\n    owned by the Perception layer and refreshed by the self-reflection phase."""\n\n    def fit(self, X):\n        self.mu = X.mean(axis=0)\n        self.sigma = X.std(axis=0) + 1e-12\n        return self\n\n    def transform(self, X):\n        return (X - self.mu) / self.sigma\n\n    def fit_transform(self, X):\n        return self.fit(X).transform(X)\n\n\ndef iqr_outliers(X: np.ndarray) -> np.ndarray:\n    """Flag x < Q1 - 1.5 IQR or x > Q3 + 1.5 IQR, per channel."""\n    q1, q3 = np.percentile(X, [25, 75], axis=0)\n    iqr = q3 - q1\n    return (X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)\n', 'models': '"""Phases 4-6: forecasting, anomaly/violation detection, exact Shapley explainability."""\nfrom itertools import combinations\nfrom math import factorial\nimport numpy as np\nfrom sklearn.linear_model import Ridge, LogisticRegression\nfrom sklearn.metrics import roc_auc_score, roc_curve\n\nfrom .features import fourier_terms\n\n\n# ---------------------------------------------------------------- Phase 4\ndef make_forecast_target(y: np.ndarray, horizon: int):\n    """Return (index of usable rows, target y(t + horizon))."""\n    idx = np.arange(len(y) - horizon)\n    return idx, y[idx + horizon]\n\n\ndef fit_forecaster(F, y_target, alpha: float = 1.0, sample_weight=None) -> Ridge:\n    """Ridge regression: a lightweight, fully reproducible surrogate for the\n    LSTM / Transformer core of Section V.D (Eqs. 7-12)."""\n    return Ridge(alpha=alpha).fit(F, y_target, sample_weight=sample_weight)\n\n\ndef rmse(y_hat, y):\n    return float(np.sqrt(np.mean((np.asarray(y_hat) - np.asarray(y)) ** 2)))   # Eq. (13)\n\n\ndef mape(y_hat, y):\n    y = np.asarray(y)\n    return float(100 * np.mean(np.abs((y - np.asarray(y_hat)) / y)))           # Eq. (14)\n\n\n# ---------------------------------------------------------------- Phase 5\ndef deseasonalise(x: np.ndarray, t: np.ndarray, fit_rows: np.ndarray):\n    """Remove the deterministic diurnal/weekly pattern (Fourier regression fitted\n    on `fit_rows`). The control chart then watches the residual, because the\n    daily cycle itself is expected behaviour, not an anomaly."""\n    B = np.column_stack([np.ones_like(t, dtype=float), t / 1000.0, fourier_terms(t)])\n    coef, *_ = np.linalg.lstsq(B[fit_rows], x[fit_rows], rcond=None)\n    return x - B @ coef\n\n\ndef ewma(x: np.ndarray, lam: float = 0.2, L: float = 3.0, mu0=None, sigma=None):\n    """Eq. (16): S_t = lam x_t + (1 - lam) S_{t-1};\n    UCL/LCL = mu0 +/- L sigma sqrt(lam / (2 - lam))."""\n    mu0 = float(np.mean(x)) if mu0 is None else mu0\n    sigma = float(np.std(x)) if sigma is None else sigma\n    S = np.empty_like(x, dtype=float)\n    S[0] = mu0\n    for i in range(1, len(x)):\n        S[i] = lam * x[i] + (1 - lam) * S[i - 1]\n    half = L * sigma * np.sqrt(lam / (2 - lam))\n    return S, mu0 + half, mu0 - half\n\n\ndef pca_reconstruction_error(Z, pca):\n    """Eq. (15): e_t = || x_t - x_hat_t ||^2 using the PCA projection."""\n    Z_hat = pca.inverse_transform(pca.transform(Z))\n    return np.sum((Z - Z_hat) ** 2, axis=1)\n\n\ndef fit_violation_model(X, labels) -> LogisticRegression:\n    """Eq. (17): P(violation_t = 1 | f_t) = sigmoid(w . f_t + b)."""\n    return LogisticRegression(class_weight="balanced", max_iter=2000).fit(X, labels)\n\n\ndef auroc(labels, scores):\n    """Eq. (18)."""\n    fpr, tpr, _ = roc_curve(labels, scores)\n    return float(roc_auc_score(labels, scores)), fpr, tpr\n\n\n# ---------------------------------------------------------------- Phase 6\ndef exact_shapley(f, x: np.ndarray, background: np.ndarray):\n    """Eq. (19), exact, by enumerating all 2^|F| coalitions.\n\n    f(S) is the model output with features in S taken from `x` and the rest held\n    at `background` (interventional value function). Returns (phi, f(F), f(empty)).\n    Tractable only for small feature sets (here 5 features -> 32 coalitions).\n    """\n    n = len(x)\n\n    def value(S):\n        z = background.copy()\n        z[list(S)] = x[list(S)]\n        return float(f(z[None, :])[0])\n\n    phi = np.zeros(n)\n    for i in range(n):\n        others = [j for j in range(n) if j != i]\n        for r in range(n):\n            for S in combinations(others, r):\n                w = factorial(len(S)) * factorial(n - len(S) - 1) / factorial(n)\n                phi[i] += w * (value(S + (i,)) - value(S))\n    return phi, value(tuple(range(n))), value(())\n', 'decision': '"""Phase 7 (Decision & recommendation): composite risk index and threshold policy."""\nimport numpy as np\n\nMONITOR, MITIGATE, ALERT = "MONITOR", "MITIGATE", "ALERT"\n\n\ndef minmax(x, lo=None, hi=None):\n    lo = np.min(x) if lo is None else lo\n    hi = np.max(x) if hi is None else hi\n    return np.clip((x - lo) / (hi - lo + 1e-12), 0.0, 1.0)\n\n\ndef risk_index(p_violation, anomaly_score, forecast_dev, alpha=0.5, beta=0.3, gamma=0.2):\n    """Eq. (20): R_t = alpha P_viol + beta s(t) + gamma |y_hat - y_target|,\n    with every term scaled to [0, 1] and alpha + beta + gamma = 1."""\n    assert abs(alpha + beta + gamma - 1.0) < 1e-9\n    return alpha * p_violation + beta * anomaly_score + gamma * forecast_dev\n\n\ndef policy(R, tau_mitigate=0.16, tau_alert=0.30):\n    """Eq. (21): three-tier threshold policy pi(R_t)."""\n    R = np.asarray(R)\n    a = np.full(R.shape, MONITOR, dtype=object)\n    a[(R > tau_mitigate) & (R <= tau_alert)] = MITIGATE\n    a[R > tau_alert] = ALERT\n    return a\n', 'reflect': '"""Phase 8 (Self-reflection): CUSUM drift detection and recalibration."""\nimport numpy as np\n\n\ndef cusum(x, mu0: float, k: float, h: float, freeze=None):\n    """Eq. (24): C_t = max(0, C_{t-1} + (x_t - mu0 - k)); drift when C_t > h.\n\n    `freeze` (bool array) pauses accumulation during confirmed violation windows,\n    so the statistic isolates slow baseline drift rather than re-triggering on\n    transient events already caught by the anomaly detector.\n    Returns (C, first index where C > h or None).\n    """\n    C = np.zeros(len(x))\n    alarm = None\n    for i in range(1, len(x)):\n        if freeze is not None and freeze[i]:\n            C[i] = C[i - 1]\n            continue\n        C[i] = max(0.0, C[i - 1] + (x[i] - mu0 - k))\n        if alarm is None and C[i] > h:\n            alarm = i\n    return C, alarm\n\n\ndef online_update(theta, grad, eta: float):\n    """Eq. (23): theta_{t+1} = theta_t - eta * grad L(theta_t)."""\n    return theta - eta * grad\n', 'plots': '"""Figures 2-6 of the case study."""\nimport matplotlib\nmatplotlib.use("Agg")\nimport matplotlib.pyplot as plt\nimport numpy as np\n\nNAVY, ORANGE, RED, PURPLE, GREEN = "#1f3b5a", "#e8892b", "#c0392b", "#8e44ad", "#27ae60"\n\n\ndef _shade(ax, labels, t, color="#e6a0a0"):\n    on = False\n    for i in range(len(labels)):\n        if labels[i] and not on:\n            start, on = t[i], True\n        if on and (not labels[i] or i == len(labels) - 1):\n            ax.axvspan(start, t[i], color=color, alpha=0.5, lw=0)\n            on = False\n\n\ndef fig_stream_and_forecast(path, t, co2, labels, drift_t, test_t, y_test, y_hat, rmse_val):\n    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)\n    a1.plot(t, co2, color=NAVY, lw=0.7, label="CO$_2$ stack (raw)")\n    _shade(a1, labels, t)\n    a1.axvline(drift_t, color=PURPLE, ls="--", label="Injected regime shift")\n    a1.set_ylabel("ppm"); a1.legend(loc="upper left", fontsize=8)\n    a1.set_title("Synthetic Sensor Stream with Injected Violations and Drift")\n    a2.plot(test_t, y_test, color=NAVY, lw=0.8, label="True")\n    a2.plot(test_t, y_hat, color=ORANGE, ls="--", lw=0.8, label=f"6-step forecast (RMSE={rmse_val:.2f})")\n    a2.set_ylabel("ppm"); a2.set_xlabel("Time (hours)"); a2.legend(loc="upper left", fontsize=8)\n    for a in (a1, a2):\n        a.grid(alpha=0.3)\n    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)\n\n\ndef fig_ewma(path, t, S, ucl, lcl, labels):\n    fig, ax = plt.subplots(figsize=(10, 3.6))\n    ax.plot(t, S, color=NAVY, lw=0.9, label="EWMA statistic $S_t$")\n    ax.axhline(ucl, color=RED, ls="--", lw=1, label="UCL")\n    ax.axhline(lcl, color=RED, ls="--", lw=1, label="LCL")\n    _shade(ax, labels, t)\n    ax.set_title("EWMA Control Chart on Deseasonalised CO$_2$ Residual")\n    ax.set_xlabel("Time (hours)"); ax.set_ylabel("$S_t$ (z-score units)")\n    ax.legend(loc="upper left", fontsize=8, ncol=3); ax.grid(alpha=0.3)\n    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)\n\n\ndef fig_roc(path, fpr, tpr, auc):\n    fig, ax = plt.subplots(figsize=(4.6, 4.2))\n    ax.plot(fpr, tpr, color=NAVY, lw=1.5, label=f"AUROC = {auc:.3f}")\n    ax.plot([0, 1], [0, 1], color="grey", ls=":", lw=1)\n    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")\n    ax.set_title("Violation-Risk Detector ROC"); ax.legend(loc="lower right", fontsize=8)\n    ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)\n\n\ndef fig_shapley(path, names, phi, t_event):\n    order = np.argsort(np.abs(phi))\n    fig, ax = plt.subplots(figsize=(4.8, 4.2))\n    colors = [RED if phi[i] > 0 else "#2e86c1" for i in order]\n    ax.barh([names[i] for i in order], phi[order], color=colors)\n    ax.axvline(0, color="black", lw=0.8)\n    ax.set_xlabel(r"Shapley value $\\phi_i$ (contribution to risk)")\n    ax.set_title(f"Feature Attribution, Flagged Event t={t_event}")\n    ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)\n\n\ndef fig_cusum(path, t, C, h, drift_t, alarm_t):\n    fig, ax = plt.subplots(figsize=(10, 3.4))\n    ax.plot(t, C, color=NAVY, lw=1, label="CUSUM $C_t$")\n    ax.axhline(h, color=RED, ls="--", lw=1, label="Control limit $h$")\n    ax.axvline(drift_t, color=PURPLE, ls="--", lw=1, label="True drift onset")\n    if alarm_t is not None:\n        ax.axvline(alarm_t, color=GREEN, ls="-.", lw=1.2, label="Detected drift")\n    ax.set_title("CUSUM Drift Statistic and Self-Reflective Recalibration Trigger")\n    ax.set_xlabel("Time (hours)"); ax.set_ylabel("$C_t$")\n    ax.legend(loc="upper left", fontsize=8, ncol=2); ax.grid(alpha=0.3)\n    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)\n'}
    _RUN_PIPELINE = '"""End-to-end simulated case study (Section VII of the paper).\n\n    python run_pipeline.py                # default seed 42\n    python run_pipeline.py --seed 7       # any other seed\n\nWrites figures to results/figures/, metrics to results/metrics.json and the\nper-hour decision log to results/decision_log.csv.\n"""\nimport argparse\nimport json\nfrom pathlib import Path\n\nimport numpy as np\nimport pandas as pd\nfrom sklearn.model_selection import KFold, cross_val_predict\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.linear_model import LogisticRegression\n\nfrom agentic_dss import data, preprocess, features, models, decision, reflect, plots\n\n\ndef main(seed: int, out: Path):\n    figs = out / "figures"\n    figs.mkdir(parents=True, exist_ok=True)\n    cfg = data.SimConfig(seed=seed)\n    sim = data.generate(cfg)\n    t, labels, T = sim.t, sim.labels, cfg.T\n    m = {"seed": seed}\n\n    # ---- Phase 1-2: perception + pre-processing ----------------------------\n    X = preprocess.knn_impute(sim.X_obs, k=5)\n    m["imputation_rmse"] = preprocess.imputation_rmse(X, sim.X_true, sim.mask)\n    m["iqr_outlier_rate"] = float(preprocess.iqr_outliers(X).mean())\n\n    split = int(0.7 * T)                         # 70 / 30 temporal split\n    train = t < split\n    scaler = preprocess.ZScaler().fit(X[train])\n    Z = scaler.transform(X)\n\n    # ---- Phase 3: feature engineering --------------------------------------\n    pca = features.fit_pca(Z[train], 0.95)\n    pcs = pca.transform(Z)\n    m["pca_components"] = int(pca.n_components_)\n    m["pca_explained_variance"] = [float(v) for v in pca.explained_variance_ratio_]\n    m["pca_cumulative_variance"] = float(np.sum(pca.explained_variance_ratio_))\n    F = features.build_feature_matrix(Z, pcs, t, target_col=0)\n\n    # ---- Phase 4: forecasting (CO2, 6 h ahead) ------------------------------\n    H = 6\n    co2 = X[:, 0]\n    idx, y_fut = models.make_forecast_target(co2, H)\n    tr = idx[idx + H < split]\n    te = idx[idx >= split]\n    fc = models.fit_forecaster(F[tr], y_fut[tr])\n    y_hat_te = fc.predict(F[te])\n    m["forecast_rmse_ppm"] = models.rmse(y_hat_te, y_fut[te])\n    m["forecast_mape_pct"] = models.mape(y_hat_te, y_fut[te])\n    plots.fig_stream_and_forecast(figs / "fig2_stream_forecast.png", t, co2, labels,\n                                  cfg.drift_t, te + H, y_fut[te], y_hat_te,\n                                  m["forecast_rmse_ppm"])\n\n    # ---- Phase 5: anomaly & violation detection -----------------------------\n    clean_pre = (t < cfg.drift_t) & (labels == 0)\n    resid = models.deseasonalise(Z[:, 0], t, clean_pre)\n    resid = (resid - resid[clean_pre].mean()) / resid[clean_pre].std()\n    S, ucl, lcl = models.ewma(resid, lam=0.2, L=3.0, mu0=0.0, sigma=1.0)\n    ep_hits = []\n    for c in cfg.episode_centers:\n        w = slice(c - cfg.episode_width // 2, c + cfg.episode_width // 2)\n        ep_hits.append(bool(np.any(S[w] > ucl)))\n    m["ewma_episodes_crossing_ucl"] = f"{sum(ep_hits)}/{len(ep_hits)}"\n    plots.fig_ewma(figs / "fig3_ewma.png", t, S, ucl, lcl, labels)\n    recon = models.pca_reconstruction_error(Z, pca)\n\n    # detector feature subset (kept small so Shapley can be computed exactly)\n    det_names = ["PC1", "PC2", "PC3", "lag1", "lag2"]\n    pcs3 = np.column_stack([pcs[:, i] if i < pcs.shape[1] else np.zeros(T) for i in range(3)])\n    Xd = np.column_stack([pcs3, features.lag(Z[:, 0], 1), features.lag(Z[:, 0], 2)])\n    det = make_pipeline(StandardScaler(),\n                        LogisticRegression(max_iter=2000))\n    # out-of-fold probabilities from contiguous time blocks (no shuffling)\n    p_viol = cross_val_predict(det, Xd, labels, cv=KFold(5, shuffle=False),\n                               method="predict_proba")[:, 1]\n    auc, fpr, tpr = models.auroc(labels, p_viol)\n    m["violation_rate"] = float(labels.mean())\n    m["detector_auroc"] = auc\n    plots.fig_roc(figs / "fig4_roc.png", fpr, tpr, auc)\n\n    # ---- Phase 6: exact Shapley at the peak of the 2nd episode --------------\n    det.fit(Xd, labels)\n    t_ev = cfg.episode_centers[1]\n    background = Xd[labels == 0].mean(axis=0)\n    f = lambda A: det.predict_proba(A)[:, 1]\n    phi, f_full, f_empty = models.exact_shapley(f, Xd[t_ev].copy(), background)\n    m["shapley_event_t"] = int(t_ev)\n    m["shapley_values"] = dict(zip(det_names, map(float, phi)))\n    m["shapley_efficiency_gap"] = float(abs(phi.sum() - (f_full - f_empty)))\n    plots.fig_shapley(figs / "fig5_shapley.png", det_names, phi, t_ev)\n\n    # ---- Phase 7: composite risk index + threshold policy -------------------\n    y_hat_all = np.r_[co2[:H], fc.predict(F[: T - H])]      # forecast for time t\n    y_target = co2[clean_pre].mean()\n    s_t = decision.minmax(np.abs(S))\n    dev = decision.minmax(np.abs(y_hat_all - y_target))\n    R = decision.risk_index(p_viol, s_t, dev, alpha=0.5, beta=0.3, gamma=0.2)\n    actions = decision.policy(R, tau_mitigate=0.16, tau_alert=0.30)\n    counts = pd.Series(actions).value_counts().to_dict()\n    m["decision_counts"] = {k: int(counts.get(k, 0)) for k in\n                            (decision.ALERT, decision.MITIGATE, decision.MONITOR)}\n\n    # ---- Phase 8: self-reflection (CUSUM drift + recalibration) -------------\n    C, alarm = reflect.cusum(resid, mu0=0.0, k=1.0, h=20.0, freeze=labels.astype(bool))\n    m["cusum_alarm_t"] = None if alarm is None else int(alarm)\n    m["cusum_delay_after_drift_h"] = None if alarm is None else int(alarm - cfg.drift_t)\n    plots.fig_cusum(figs / "fig6_cusum.png", t, C, 20.0, cfg.drift_t, alarm)\n\n    n_new = 50\n    eval_rows = idx[idx >= cfg.drift_t + n_new]\n    pre = idx[idx + H < cfg.drift_t]\n    stale = models.fit_forecaster(F[pre], y_fut[pre])\n    new = idx[(idx >= cfg.drift_t) & (idx + H < cfg.drift_t + n_new)]\n    rows = np.r_[pre, new]\n    wts = np.r_[np.ones(len(pre)), np.full(len(new), 10.0)]   # emphasise fresh outcomes\n    recal = models.fit_forecaster(F[rows], y_fut[rows], sample_weight=wts)\n    m["post_drift_rmse_stale"] = models.rmse(stale.predict(F[eval_rows]), y_fut[eval_rows])\n    m["post_drift_rmse_recalibrated"] = models.rmse(recal.predict(F[eval_rows]), y_fut[eval_rows])\n    m["recalibration_error_reduction_pct"] = float(\n        100 * (1 - m["post_drift_rmse_recalibrated"] / m["post_drift_rmse_stale"]))\n\n    # ---- outputs ------------------------------------------------------------\n    pd.DataFrame({"t": t, "co2_ppm": co2, "forecast_ppm": y_hat_all, "p_violation": p_viol,\n                  "ewma": S, "recon_error": recon, "risk_index": R, "action": actions,\n                  "cusum": C, "label": labels}).to_csv(out / "decision_log.csv", index=False)\n    (out / "metrics.json").write_text(json.dumps(m, indent=2))\n    print_summary(m)\n    return m\n\n\ndef print_summary(m):\n    d = m["decision_counts"]\n    rows = [\n        ("Pre-processing", "Imputation RMSE", f"{m[\'imputation_rmse\']:.2f}"),\n        ("Feature engineering", f"PCA cum. var. ({m[\'pca_components\']} comp.)",\n         f"{100 * m[\'pca_cumulative_variance\']:.1f}%"),\n        ("Forecasting", "RMSE / MAPE (6 h ahead)",\n         f"{m[\'forecast_rmse_ppm\']:.2f} ppm / {m[\'forecast_mape_pct\']:.2f}%"),\n        ("Anomaly detection", "EWMA episodes > UCL", m["ewma_episodes_crossing_ucl"]),\n        ("Anomaly detection", "AUROC", f"{m[\'detector_auroc\']:.3f}"),\n        ("Explainability", "Shapley efficiency gap", f"{m[\'shapley_efficiency_gap\']:.1e}"),\n        ("Decision layer", "Alert / Mitigate / Monitor",\n         f"{d[\'ALERT\']} / {d[\'MITIGATE\']} / {d[\'MONITOR\']}"),\n        ("Self-reflection", "CUSUM alarm (drift at 1500 h)", f"t = {m[\'cusum_alarm_t\']} h"),\n        ("Self-reflection", "Post-drift RMSE stale -> recal.",\n         f"{m[\'post_drift_rmse_stale\']:.2f} -> {m[\'post_drift_rmse_recalibrated\']:.2f} ppm "\n         f"({m[\'recalibration_error_reduction_pct\']:.1f}% lower)"),\n    ]\n    w = max(len(r[1]) for r in rows)\n    print(f"\\nCase-study results (seed {m[\'seed\']})\\n" + "-" * (w + 45))\n    for p, k, v in rows:\n        print(f"{p:<20} {k:<{w}}  {v}")\n\n\nif __name__ == "__main__":\n    ap = argparse.ArgumentParser()\n    ap.add_argument("--seed", type=int, default=42)\n    ap.add_argument("--out", type=Path, default=Path("results"))\n    a = ap.parse_args()\n    main(a.seed, a.out)\n'
    _pkg = _types.ModuleType("agentic_dss"); _pkg.__path__ = []
    _sys.modules["agentic_dss"] = _pkg
    for _name in ['__init__', 'features', 'data', 'preprocess', 'models', 'decision', 'reflect', 'plots']:
        if _name == "__init__":
            continue
        _m = _types.ModuleType("agentic_dss." + _name); _m.__package__ = "agentic_dss"
        _sys.modules["agentic_dss." + _name] = _m
        exec(compile(_EMBEDDED[_name], "agentic_dss/" + _name + ".py", "exec"), _m.__dict__)
        setattr(_pkg, _name, _m)
    _rp = _types.ModuleType("run_pipeline")
    _sys.modules["run_pipeline"] = _rp
    exec(compile(_RUN_PIPELINE, "run_pipeline.py", "exec"), _rp.__dict__)
import run_pipeline
from agentic_dss import data

st.set_page_config(page_title="Agentic DSS – Emission Monitoring", page_icon="🏭",
                   layout="wide")

ACTION_COLORS = {"MONITOR": "#2e9d5b", "MITIGATE": "#e0a021", "ALERT": "#d64545"}
TAU_MITIGATE, TAU_ALERT = 0.16, 0.30
CUSUM_H = 20.0


# --------------------------------------------------------------------------- #
# Run the pipeline (cached per seed)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Running the 9-phase pipeline…")
def run(seed: int):
    out = Path(tempfile.mkdtemp(prefix=f"dss_seed{seed}_"))
    with contextlib.redirect_stdout(io.StringIO()):
        run_pipeline.main(seed, out)
    metrics = json.loads((out / "metrics.json").read_text())
    log = pd.read_csv(out / "decision_log.csv")
    cfg = data.SimConfig(seed=seed)
    sim = data.generate(cfg)
    sensors = pd.DataFrame(sim.X_obs, columns=sim.channels)
    sensors.insert(0, "t", sim.t)
    return metrics, log, sensors, cfg


def shade_episodes(fig, labels, row=None, col=None):
    """Light red bands where an injected violation episode is active."""
    lab = np.asarray(labels)
    edges = np.flatnonzero(np.diff(np.r_[0, lab, 0]))
    for start, end in zip(edges[::2], edges[1::2]):
        kw = dict(x0=start, x1=end, fillcolor="rgba(214,69,69,0.15)", line_width=0,
                  layer="below")
        if row is not None:
            kw.update(row=row, col=col)
        fig.add_vrect(**kw)


def drift_line(fig, drift_t, row=None, col=None):
    kw = dict(x=drift_t, line_dash="dash", line_color="#7b4fc9",
              annotation_text="drift", annotation_position="top left")
    if row is not None:
        kw.update(row=row, col=col)
    fig.add_vline(**kw)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("🏭 Agentic DSS")
st.sidebar.caption("Industrial emission monitoring — simulated case study")
seed = st.sidebar.number_input("Random seed", min_value=0, max_value=10_000, value=42, step=1)
metrics, log, sensors, cfg = run(int(seed))
T = len(log)

st.sidebar.markdown("### Replay the stream")
hour = st.sidebar.slider("Current hour", min_value=24, max_value=T - 1, value=T - 1, step=1,
                         help="Shows the agent's state as if the stream had only reached this hour.")
window = st.sidebar.select_slider("Chart window (hours)",
                                  options=[168, 336, 720, 1440, T], value=T,
                                  format_func=lambda v: "All" if v == T else f"{v} h")
st.sidebar.markdown("---")
st.sidebar.markdown(
    f"**Policy:** MITIGATE if R > {TAU_MITIGATE}, ALERT if R > {TAU_ALERT}  \n"
    f"**Risk weights:** α=0.5, β=0.3, γ=0.2  \n"
    f"**CUSUM:** k=1.0, h={CUSUM_H:g}  \n"
    f"**Drift injected at:** {cfg.drift_t} h")

lo = max(0, hour - window + 1)
view = log.iloc[lo:hour + 1]
sview = sensors.iloc[lo:hour + 1]

# --------------------------------------------------------------------------- #
# Header + current state
# --------------------------------------------------------------------------- #
st.title("Agentic Decision Support System for Industrial Emission Monitoring")
st.caption("Perceive → reason → decide → self-reflect, over a seeded 5-sensor stream "
           f"({T:,} hours). Seed **{seed}**.")

now = log.iloc[hour]
action = now["action"]
c1, c2, c3, c4, c5 = st.columns(5)
c1.markdown(
    f"<div style='padding:14px;border-radius:10px;background:{ACTION_COLORS[action]};"
    f"color:white;text-align:center'><div style='font-size:13px'>Action at t = {hour} h</div>"
    f"<div style='font-size:28px;font-weight:700'>{action}</div></div>",
    unsafe_allow_html=True)
c2.metric("CO₂ now", f"{now['co2_ppm']:.1f} ppm",
          f"{now['co2_ppm'] - log.iloc[hour - 1]['co2_ppm']:+.1f}")
c3.metric("6 h-ahead forecast", f"{now['forecast_ppm']:.1f} ppm")
c4.metric("Risk index R(t)", f"{now['risk_index']:.3f}")
c5.metric("P(violation)", f"{now['p_violation']:.1%}")

alarm = metrics.get("cusum_alarm_t")
if alarm is not None and hour >= alarm:
    st.warning(f"🔁 Self-reflection: CUSUM drift alarm raised at t = {alarm} h "
               f"({metrics['cusum_delay_after_drift_h']} h after the true drift). "
               f"Forecaster recalibrated — post-drift RMSE "
               f"{metrics['post_drift_rmse_stale']:.2f} → {metrics['post_drift_rmse_recalibrated']:.2f} ppm.")

# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
tab_over, tab_stream, tab_anom, tab_dec, tab_xai, tab_reflect, tab_log = st.tabs(
    ["📊 Overview", "📡 Sensors & forecast", "🚨 Anomaly detection", "⚖️ Decisions",
     "🔍 Explainability", "🔁 Self-reflection", "📄 Decision log"])

# ---- Overview --------------------------------------------------------------
with tab_over:
    d = metrics["decision_counts"]
    k = st.columns(4)
    k[0].metric("Imputation RMSE", f"{metrics['imputation_rmse']:.2f}")
    k[1].metric(f"PCA variance ({metrics['pca_components']} comp.)",
                f"{100 * metrics['pca_cumulative_variance']:.1f}%")
    k[2].metric("Forecast RMSE (6 h)", f"{metrics['forecast_rmse_ppm']:.2f} ppm",
                f"MAPE {metrics['forecast_mape_pct']:.2f}%", delta_color="off")
    k[3].metric("Detector AUROC", f"{metrics['detector_auroc']:.3f}")
    k = st.columns(4)
    k[0].metric("EWMA episodes > UCL", metrics["ewma_episodes_crossing_ucl"])
    k[1].metric("Shapley efficiency gap", f"{metrics['shapley_efficiency_gap']:.1e}")
    k[2].metric("CUSUM alarm", f"{alarm} h" if alarm is not None else "none",
                f"drift at {cfg.drift_t} h", delta_color="off")
    k[3].metric("Recalibration gain", f"{metrics['recalibration_error_reduction_pct']:.1f}%",
                f"{metrics['post_drift_rmse_stale']:.2f} → "
                f"{metrics['post_drift_rmse_recalibrated']:.2f} ppm", delta_color="off")

    st.subheader("Results table")
    st.dataframe(pd.DataFrame([
        ("Pre-processing", "Imputation RMSE (masked entries)", f"{metrics['imputation_rmse']:.2f}"),
        ("Feature engineering", f"PCA cumulative variance, {metrics['pca_components']} components",
         f"{100 * metrics['pca_cumulative_variance']:.1f}%"),
        ("Forecasting", "RMSE / MAPE, 6 h ahead, held-out 30%",
         f"{metrics['forecast_rmse_ppm']:.2f} ppm / {metrics['forecast_mape_pct']:.2f}%"),
        ("Anomaly detection", "Violation episodes crossing EWMA UCL",
         metrics["ewma_episodes_crossing_ucl"]),
        ("Anomaly detection", "AUROC (out-of-fold, 5 contiguous time blocks)",
         f"{metrics['detector_auroc']:.3f}"),
        ("Explainability", "Shapley efficiency gap", f"{metrics['shapley_efficiency_gap']:.1e}"),
        ("Decision layer", "Alert / Mitigate / Monitor hours",
         f"{d['ALERT']} / {d['MITIGATE']} / {d['MONITOR']:,}"),
        ("Self-reflection", f"CUSUM drift alarm (true step at {cfg.drift_t:,} h)",
         f"{alarm:,} h" if alarm is not None else "none"),
        ("Self-reflection", "Post-drift RMSE, stale → recalibrated with 50 new hours",
         f"{metrics['post_drift_rmse_stale']:.2f} → {metrics['post_drift_rmse_recalibrated']:.2f} ppm "
         f"(−{metrics['recalibration_error_reduction_pct']:.1f}%)"),
    ], columns=["Phase", "Metric", "Value"]), hide_index=True, width="stretch")

    pie = go.Figure(go.Pie(labels=list(d.keys()), values=list(d.values()), hole=0.55,
                           marker_colors=[ACTION_COLORS[a] for a in d]))
    pie.update_layout(title="Hours per action (full run)", height=320,
                      margin=dict(t=50, b=10, l=10, r=10))
    st.plotly_chart(pie, width="stretch")

# ---- Sensors & forecast ------------------------------------------------------
with tab_stream:
    chans = st.multiselect("Sensors", list(sensors.columns[1:]),
                           default=list(sensors.columns[1:]))
    if chans:
        fig = make_subplots(rows=len(chans), cols=1, shared_xaxes=True,
                            vertical_spacing=0.03, subplot_titles=chans)
        for i, c in enumerate(chans, 1):
            fig.add_trace(go.Scatter(x=sview["t"], y=sview[c], mode="lines", name=c,
                                     line=dict(width=1)), row=i, col=1)
        fig.update_layout(height=170 * len(chans), showlegend=False,
                          margin=dict(t=30, b=10, l=10, r=10))
        fig.update_xaxes(title_text="hour", row=len(chans), col=1)
        st.caption("Gaps are sensor dropouts (filled by KNN imputation in the pipeline).")
        st.plotly_chart(fig, width="stretch")

    st.subheader("CO₂: observed vs 6 h-ahead forecast")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=view["t"], y=view["co2_ppm"], name="Observed",
                             line=dict(color="#555", width=1)))
    fig.add_trace(go.Scatter(x=view["t"], y=view["forecast_ppm"], name="Forecast",
                             line=dict(color="#1f77b4", width=1.4)))
    ep = view[view["label"] == 1]
    fig.add_trace(go.Scatter(x=ep["t"], y=ep["co2_ppm"], mode="markers", name="Violation hours",
                             marker=dict(color="#d64545", size=4)))
    if lo <= cfg.drift_t <= hour:
        drift_line(fig, cfg.drift_t)
    split = int(0.7 * T)
    if lo <= split <= hour:
        fig.add_vline(x=split, line_dash="dot", line_color="#999",
                      annotation_text="train | test", annotation_position="bottom right")
    fig.update_layout(height=420, yaxis_title="ppm", xaxis_title="hour",
                      margin=dict(t=30, b=10, l=10, r=10), legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")

# ---- Anomaly detection -----------------------------------------------------
with tab_anom:
    lam, L = 0.2, 3.0
    ucl = L * np.sqrt(lam / (2 - lam))
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=("EWMA of deseasonalised CO₂ residual",
                                        "P(violation) — out-of-fold logistic detector",
                                        "PCA reconstruction error"))
    fig.add_trace(go.Scatter(x=view["t"], y=view["ewma"], name="EWMA",
                             line=dict(color="#1f77b4", width=1)), row=1, col=1)
    fig.add_hline(y=ucl, line_dash="dash", line_color="#d64545", row=1, col=1,
                  annotation_text="UCL")
    fig.add_hline(y=-ucl, line_dash="dash", line_color="#d64545", row=1, col=1,
                  annotation_text="LCL")
    fig.add_trace(go.Scatter(x=view["t"], y=view["p_violation"], name="P(violation)",
                             line=dict(color="#d64545", width=1)), row=2, col=1)
    fig.add_trace(go.Scatter(x=view["t"], y=view["recon_error"], name="Recon. error",
                             line=dict(color="#7b4fc9", width=1)), row=3, col=1)
    for r in (1, 2, 3):
        shade_episodes(fig, log["label"].values[: hour + 1], row=r, col=1)
    fig.update_layout(height=720, showlegend=False, margin=dict(t=40, b=10, l=10, r=10))
    fig.update_xaxes(range=[lo, hour])
    st.caption("Red bands = injected violation episodes (ground truth).")
    st.plotly_chart(fig, width="stretch")
    st.metric("Detector AUROC", f"{metrics['detector_auroc']:.3f}")

# ---- Decisions -------------------------------------------------------------
with tab_dec:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25],
                        vertical_spacing=0.05)
    fig.add_trace(go.Scatter(x=view["t"], y=view["risk_index"], name="R(t)",
                             line=dict(color="#333", width=1)), row=1, col=1)
    fig.add_hline(y=TAU_MITIGATE, line_dash="dash", line_color=ACTION_COLORS["MITIGATE"],
                  annotation_text="τ mitigate", annotation_position="top left", row=1, col=1)
    fig.add_hline(y=TAU_ALERT, line_dash="dash", line_color=ACTION_COLORS["ALERT"],
                  annotation_text="τ alert", annotation_position="top left", row=1, col=1)
    for a, colr in ACTION_COLORS.items():
        sub = view[view["action"] == a]
        fig.add_trace(go.Bar(x=sub["t"], y=np.ones(len(sub)), name=a, marker_color=colr,
                             marker_line_width=0), row=2, col=1)
    fig.update_layout(height=520, barmode="stack", bargap=0,
                      margin=dict(t=30, b=10, l=10, r=10), legend=dict(orientation="h"))
    fig.update_yaxes(title_text="risk index", row=1, col=1)
    fig.update_yaxes(showticklabels=False, row=2, col=1)
    fig.update_xaxes(title_text="hour", row=2, col=1)
    st.plotly_chart(fig, width="stretch")

    vc = view["action"].value_counts()
    cols = st.columns(3)
    for c, a in zip(cols, ["ALERT", "MITIGATE", "MONITOR"]):
        c.metric(f"{a} hours (in window)", f"{int(vc.get(a, 0)):,}")
    st.caption("R(t) = 0.5·P(violation) + 0.3·|EWMA| + 0.2·|forecast deviation|, "
               "each term min–max scaled to [0, 1].")

# ---- Explainability ---------------------------------------------------------
with tab_xai:
    sv = pd.Series(metrics["shapley_values"]).sort_values()
    fig = go.Figure(go.Bar(x=sv.values, y=sv.index, orientation="h",
                           marker_color=["#d64545" if v > 0 else "#1f77b4" for v in sv.values]))
    fig.update_layout(title=f"Exact Shapley values for P(violation) at t = "
                            f"{metrics['shapley_event_t']} h (peak of episode 2)",
                      xaxis_title="contribution to P(violation)", height=380,
                      margin=dict(t=50, b=10, l=10, r=10))
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        f"Computed over all 2⁵ = 32 feature coalitions. Efficiency check: "
        f"|Σφ − (f(x) − f(∅))| = **{metrics['shapley_efficiency_gap']:.1e}**. "
        "Red bars push the violation probability up, blue bars push it down.")

# ---- Self-reflection --------------------------------------------------------
with tab_reflect:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=view["t"], y=view["cusum"], name="CUSUM C⁺",
                             line=dict(color="#7b4fc9", width=1.3)))
    fig.add_hline(y=CUSUM_H, line_dash="dash", line_color="#d64545", annotation_text="h = 20")
    if lo <= cfg.drift_t <= hour:
        drift_line(fig, cfg.drift_t)
    if alarm is not None and lo <= alarm <= hour:
        fig.add_vline(x=alarm, line_color="#d64545",
                      annotation_text=f"alarm {alarm} h", annotation_position="top right")
    fig.update_layout(height=420, xaxis_title="hour", yaxis_title="CUSUM statistic",
                      margin=dict(t=30, b=10, l=10, r=10))
    st.plotly_chart(fig, width="stretch")
    c = st.columns(3)
    c[0].metric("Detection delay", f"{metrics['cusum_delay_after_drift_h']} h"
                if alarm is not None else "—")
    c[1].metric("Post-drift RMSE (stale)", f"{metrics['post_drift_rmse_stale']:.2f} ppm")
    c[2].metric("Post-drift RMSE (recalibrated)",
                f"{metrics['post_drift_rmse_recalibrated']:.2f} ppm",
                f"-{metrics['recalibration_error_reduction_pct']:.1f}%", delta_color="inverse")

# ---- Decision log -------------------------------------------------------------
with tab_log:
    pick = st.multiselect("Filter by action", list(ACTION_COLORS), default=list(ACTION_COLORS))
    shown = view[view["action"].isin(pick)]
    st.dataframe(shown, hide_index=True, width="stretch", height=460)
    st.download_button("⬇️ Download decision_log.csv", log.to_csv(index=False),
                       file_name=f"decision_log_seed{seed}.csv", mime="text/csv")
    st.download_button("⬇️ Download metrics.json", json.dumps(metrics, indent=2),
                       file_name=f"metrics_seed{seed}.json", mime="application/json")
