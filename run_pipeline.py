"""End-to-end simulated case study (Section VII of the paper).

    python run_pipeline.py                # default seed 42
    python run_pipeline.py --seed 7       # any other seed

Writes figures to results/figures/, metrics to results/metrics.json and the
per-hour decision log to results/decision_log.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

from agentic_dss import data, preprocess, features, models, decision, reflect, plots


def main(seed: int, out: Path):
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    cfg = data.SimConfig(seed=seed)
    sim = data.generate(cfg)
    t, labels, T = sim.t, sim.labels, cfg.T
    m = {"seed": seed}

    # ---- Phase 1-2: perception + pre-processing ----------------------------
    X = preprocess.knn_impute(sim.X_obs, k=5)
    m["imputation_rmse"] = preprocess.imputation_rmse(X, sim.X_true, sim.mask)
    m["iqr_outlier_rate"] = float(preprocess.iqr_outliers(X).mean())

    split = int(0.7 * T)                         # 70 / 30 temporal split
    train = t < split
    scaler = preprocess.ZScaler().fit(X[train])
    Z = scaler.transform(X)

    # ---- Phase 3: feature engineering --------------------------------------
    pca = features.fit_pca(Z[train], 0.95)
    pcs = pca.transform(Z)
    m["pca_components"] = int(pca.n_components_)
    m["pca_explained_variance"] = [float(v) for v in pca.explained_variance_ratio_]
    m["pca_cumulative_variance"] = float(np.sum(pca.explained_variance_ratio_))
    F = features.build_feature_matrix(Z, pcs, t, target_col=0)

    # ---- Phase 4: forecasting (CO2, 6 h ahead) ------------------------------
    H = 6
    co2 = X[:, 0]
    idx, y_fut = models.make_forecast_target(co2, H)
    tr = idx[idx + H < split]
    te = idx[idx >= split]
    fc = models.fit_forecaster(F[tr], y_fut[tr])
    y_hat_te = fc.predict(F[te])
    m["forecast_rmse_ppm"] = models.rmse(y_hat_te, y_fut[te])
    m["forecast_mape_pct"] = models.mape(y_hat_te, y_fut[te])
    plots.fig_stream_and_forecast(figs / "fig2_stream_forecast.png", t, co2, labels,
                                  cfg.drift_t, te + H, y_fut[te], y_hat_te,
                                  m["forecast_rmse_ppm"])

    # ---- Phase 5: anomaly & violation detection -----------------------------
    clean_pre = (t < cfg.drift_t) & (labels == 0)
    resid = models.deseasonalise(Z[:, 0], t, clean_pre)
    resid = (resid - resid[clean_pre].mean()) / resid[clean_pre].std()
    S, ucl, lcl = models.ewma(resid, lam=0.2, L=3.0, mu0=0.0, sigma=1.0)
    ep_hits = []
    for c in cfg.episode_centers:
        w = slice(c - cfg.episode_width // 2, c + cfg.episode_width // 2)
        ep_hits.append(bool(np.any(S[w] > ucl)))
    m["ewma_episodes_crossing_ucl"] = f"{sum(ep_hits)}/{len(ep_hits)}"
    plots.fig_ewma(figs / "fig3_ewma.png", t, S, ucl, lcl, labels)
    recon = models.pca_reconstruction_error(Z, pca)

    # detector feature subset (kept small so Shapley can be computed exactly)
    det_names = ["PC1", "PC2", "PC3", "lag1", "lag2"]
    pcs3 = np.column_stack([pcs[:, i] if i < pcs.shape[1] else np.zeros(T) for i in range(3)])
    Xd = np.column_stack([pcs3, features.lag(Z[:, 0], 1), features.lag(Z[:, 0], 2)])
    det = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=2000))
    # out-of-fold probabilities from contiguous time blocks (no shuffling)
    p_viol = cross_val_predict(det, Xd, labels, cv=KFold(5, shuffle=False),
                               method="predict_proba")[:, 1]
    auc, fpr, tpr = models.auroc(labels, p_viol)
    m["violation_rate"] = float(labels.mean())
    m["detector_auroc"] = auc
    plots.fig_roc(figs / "fig4_roc.png", fpr, tpr, auc)

    # ---- Phase 6: exact Shapley at the peak of the 2nd episode --------------
    det.fit(Xd, labels)
    t_ev = cfg.episode_centers[1]
    background = Xd[labels == 0].mean(axis=0)
    f = lambda A: det.predict_proba(A)[:, 1]
    phi, f_full, f_empty = models.exact_shapley(f, Xd[t_ev].copy(), background)
    m["shapley_event_t"] = int(t_ev)
    m["shapley_values"] = dict(zip(det_names, map(float, phi)))
    m["shapley_efficiency_gap"] = float(abs(phi.sum() - (f_full - f_empty)))
    plots.fig_shapley(figs / "fig5_shapley.png", det_names, phi, t_ev)

    # ---- Phase 7: composite risk index + threshold policy -------------------
    y_hat_all = np.r_[co2[:H], fc.predict(F[: T - H])]      # forecast for time t
    y_target = co2[clean_pre].mean()
    s_t = decision.minmax(np.abs(S))
    dev = decision.minmax(np.abs(y_hat_all - y_target))
    R = decision.risk_index(p_viol, s_t, dev, alpha=0.5, beta=0.3, gamma=0.2)
    actions = decision.policy(R, tau_mitigate=0.16, tau_alert=0.30)
    counts = pd.Series(actions).value_counts().to_dict()
    m["decision_counts"] = {k: int(counts.get(k, 0)) for k in
                            (decision.ALERT, decision.MITIGATE, decision.MONITOR)}

    # ---- Phase 8: self-reflection (CUSUM drift + recalibration) -------------
    C, alarm = reflect.cusum(resid, mu0=0.0, k=1.0, h=20.0, freeze=labels.astype(bool))
    m["cusum_alarm_t"] = None if alarm is None else int(alarm)
    m["cusum_delay_after_drift_h"] = None if alarm is None else int(alarm - cfg.drift_t)
    plots.fig_cusum(figs / "fig6_cusum.png", t, C, 20.0, cfg.drift_t, alarm)

    n_new = 50
    eval_rows = idx[idx >= cfg.drift_t + n_new]
    pre = idx[idx + H < cfg.drift_t]
    stale = models.fit_forecaster(F[pre], y_fut[pre])
    new = idx[(idx >= cfg.drift_t) & (idx + H < cfg.drift_t + n_new)]
    rows = np.r_[pre, new]
    wts = np.r_[np.ones(len(pre)), np.full(len(new), 10.0)]   # emphasise fresh outcomes
    recal = models.fit_forecaster(F[rows], y_fut[rows], sample_weight=wts)
    m["post_drift_rmse_stale"] = models.rmse(stale.predict(F[eval_rows]), y_fut[eval_rows])
    m["post_drift_rmse_recalibrated"] = models.rmse(recal.predict(F[eval_rows]), y_fut[eval_rows])
    m["recalibration_error_reduction_pct"] = float(
        100 * (1 - m["post_drift_rmse_recalibrated"] / m["post_drift_rmse_stale"]))

    # ---- outputs ------------------------------------------------------------
    pd.DataFrame({"t": t, "co2_ppm": co2, "forecast_ppm": y_hat_all, "p_violation": p_viol,
                  "ewma": S, "recon_error": recon, "risk_index": R, "action": actions,
                  "cusum": C, "label": labels}).to_csv(out / "decision_log.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    print_summary(m)
    return m


def print_summary(m):
    d = m["decision_counts"]
    rows = [
        ("Pre-processing", "Imputation RMSE", f"{m['imputation_rmse']:.2f}"),
        ("Feature engineering", f"PCA cum. var. ({m['pca_components']} comp.)",
         f"{100 * m['pca_cumulative_variance']:.1f}%"),
        ("Forecasting", "RMSE / MAPE (6 h ahead)",
         f"{m['forecast_rmse_ppm']:.2f} ppm / {m['forecast_mape_pct']:.2f}%"),
        ("Anomaly detection", "EWMA episodes > UCL", m["ewma_episodes_crossing_ucl"]),
        ("Anomaly detection", "AUROC", f"{m['detector_auroc']:.3f}"),
        ("Explainability", "Shapley efficiency gap", f"{m['shapley_efficiency_gap']:.1e}"),
        ("Decision layer", "Alert / Mitigate / Monitor",
         f"{d['ALERT']} / {d['MITIGATE']} / {d['MONITOR']}"),
        ("Self-reflection", "CUSUM alarm (drift at 1500 h)", f"t = {m['cusum_alarm_t']} h"),
        ("Self-reflection", "Post-drift RMSE stale -> recal.",
         f"{m['post_drift_rmse_stale']:.2f} -> {m['post_drift_rmse_recalibrated']:.2f} ppm "
         f"({m['recalibration_error_reduction_pct']:.1f}% lower)"),
    ]
    w = max(len(r[1]) for r in rows)
    print(f"\nCase-study results (seed {m['seed']})\n" + "-" * (w + 45))
    for p, k, v in rows:
        print(f"{p:<20} {k:<{w}}  {v}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    main(a.seed, a.out)
