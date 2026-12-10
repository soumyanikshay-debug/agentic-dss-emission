"""Figures 2-6 of the case study."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY, ORANGE, RED, PURPLE, GREEN = "#1f3b5a", "#e8892b", "#c0392b", "#8e44ad", "#27ae60"


def _shade(ax, labels, t, color="#e6a0a0"):
    on = False
    for i in range(len(labels)):
        if labels[i] and not on:
            start, on = t[i], True
        if on and (not labels[i] or i == len(labels) - 1):
            ax.axvspan(start, t[i], color=color, alpha=0.5, lw=0)
            on = False


def fig_stream_and_forecast(path, t, co2, labels, drift_t, test_t, y_test, y_hat, rmse_val):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    a1.plot(t, co2, color=NAVY, lw=0.7, label="CO$_2$ stack (raw)")
    _shade(a1, labels, t)
    a1.axvline(drift_t, color=PURPLE, ls="--", label="Injected regime shift")
    a1.set_ylabel("ppm"); a1.legend(loc="upper left", fontsize=8)
    a1.set_title("Synthetic Sensor Stream with Injected Violations and Drift")
    a2.plot(test_t, y_test, color=NAVY, lw=0.8, label="True")
    a2.plot(test_t, y_hat, color=ORANGE, ls="--", lw=0.8, label=f"6-step forecast (RMSE={rmse_val:.2f})")
    a2.set_ylabel("ppm"); a2.set_xlabel("Time (hours)"); a2.legend(loc="upper left", fontsize=8)
    for a in (a1, a2):
        a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_ewma(path, t, S, ucl, lcl, labels):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(t, S, color=NAVY, lw=0.9, label="EWMA statistic $S_t$")
    ax.axhline(ucl, color=RED, ls="--", lw=1, label="UCL")
    ax.axhline(lcl, color=RED, ls="--", lw=1, label="LCL")
    _shade(ax, labels, t)
    ax.set_title("EWMA Control Chart on Deseasonalised CO$_2$ Residual")
    ax.set_xlabel("Time (hours)"); ax.set_ylabel("$S_t$ (z-score units)")
    ax.legend(loc="upper left", fontsize=8, ncol=3); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_roc(path, fpr, tpr, auc):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot(fpr, tpr, color=NAVY, lw=1.5, label=f"AUROC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="grey", ls=":", lw=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("Violation-Risk Detector ROC"); ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_shapley(path, names, phi, t_event):
    order = np.argsort(np.abs(phi))
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    colors = [RED if phi[i] > 0 else "#2e86c1" for i in order]
    ax.barh([names[i] for i in order], phi[order], color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(r"Shapley value $\phi_i$ (contribution to risk)")
    ax.set_title(f"Feature Attribution, Flagged Event t={t_event}")
    ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_cusum(path, t, C, h, drift_t, alarm_t):
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(t, C, color=NAVY, lw=1, label="CUSUM $C_t$")
    ax.axhline(h, color=RED, ls="--", lw=1, label="Control limit $h$")
    ax.axvline(drift_t, color=PURPLE, ls="--", lw=1, label="True drift onset")
    if alarm_t is not None:
        ax.axvline(alarm_t, color=GREEN, ls="-.", lw=1.2, label="Detected drift")
    ax.set_title("CUSUM Drift Statistic and Self-Reflective Recalibration Trigger")
    ax.set_xlabel("Time (hours)"); ax.set_ylabel("$C_t$")
    ax.legend(loc="upper left", fontsize=8, ncol=2); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
