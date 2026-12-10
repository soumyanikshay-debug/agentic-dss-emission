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
