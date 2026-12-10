# Agentic Decision Support System for Industrial Emission Monitoring

Reference implementation of the paper:

> **An Agentic Decision Support System for Industrial Emission Monitoring: Architecture, Mathematical Formulation, and a Simulated Case Study**
> Soumya T, K. Vidhya, A. Jenefa (Karunya Institute of Technology and Sciences, India) and Vasile Palade (Coventry University, UK)

The system maps a multivariate emission tensor to a forecast, a risk score and an action:

```
G : X(t) ∈ R^(N×W)  →  { ŷ(t+k),  s(t) ∈ [0,1],  a* ∈ {MONITOR, ALERT, MITIGATE, REPORT} }
```

It runs as a continuous agentic loop (perceive → reason → decide → self-reflect) over nine phases.

## Quick start

```bash
git clone https://github.com/<your-username>/agentic-dss-emission.git
cd agentic-dss-emission
pip install -r requirements.txt
python run_pipeline.py            # seed 42, about 3 seconds on a laptop
pytest -q                         # 4 unit tests
```

Results are written to `results/`: `metrics.json`, `decision_log.csv` (one row per hour with forecast, risk index and action) and the figures in `results/figures/`. Use `--seed N` to run another seed.

## Phases and where they live

| Phase | What it does | Paper | Code |
| --- | --- | --- | --- |
| 1 Perception | Seeded 5-sensor stream (CO2, SO2, NOx, PM2.5, CH4), 2,400 h | §V.A, §VII.A | `agentic_dss/data.py` |
| 2 Pre-processing | KNN imputation, z-score, IQR outlier screen | Eqs. 3–4 | `agentic_dss/preprocess.py` |
| 3 Feature engineering | PCA (≥ 95% variance), Fourier terms, lags, rolling stats | Eqs. 5–6 | `agentic_dss/features.py` |
| 4 Forecasting | 6 h-ahead CO2; ridge regression as LSTM/Transformer surrogate; RMSE, MAPE | Eqs. 13–14 | `agentic_dss/models.py` |
| 5 Anomaly detection | Deseasonalised residual, EWMA chart, PCA reconstruction error, logistic P(violation), AUROC | Eqs. 15–18 | `agentic_dss/models.py` |
| 6 Explainability | Exact Shapley values over 2^5 coalitions, efficiency check | Eq. 19 | `agentic_dss/models.py` |
| 7 Decision | Composite risk index R(t) and three-tier policy | Eqs. 20–21 | `agentic_dss/decision.py` |
| 8 Self-reflection | CUSUM drift detection and recalibration | Eqs. 23–24 | `agentic_dss/reflect.py` |
| — | End-to-end case study and figures | §VII | `run_pipeline.py`, `agentic_dss/plots.py` |

## Results (seed 42)

| Phase | Metric | Value |
| --- | --- | --- |
| Pre-processing | Imputation RMSE (masked entries) | 3.17 |
| Feature engineering | PCA cumulative variance, 3 components | 96.2% |
| Forecasting | RMSE / MAPE, 6 h ahead, held-out 30% | 5.38 ppm / 0.98% |
| Anomaly detection | Violation episodes crossing EWMA UCL | 3 / 3 |
| Anomaly detection | AUROC (out-of-fold, 5 contiguous time blocks) | 0.801 |
| Explainability | Shapley efficiency gap | 1.1 × 10⁻¹⁶ |
| Decision layer | Alert / Mitigate / Monitor hours | 157 / 312 / 1,931 |
| Self-reflection | CUSUM drift alarm (true step at 1,500 h) | 1,627 h |
| Self-reflection | Post-drift RMSE, stale → recalibrated with 50 new hours | 6.93 → 5.29 ppm (−23.6%) |

| Stream and forecast | EWMA control chart |
| --- | --- |
| ![](results/figures/fig2_stream_forecast.png) | ![](results/figures/fig3_ewma.png) |

| ROC | Shapley attribution | CUSUM drift |
| --- | --- | --- |
| ![](results/figures/fig4_roc.png) | ![](results/figures/fig5_shapley.png) | ![](results/figures/fig6_cusum.png) |

## Implementation choices

- **Temporal split.** Scaler, PCA and forecaster are fitted on the first 70% of hours and evaluated on the last 30%.
- **Detector evaluation.** P(violation) comes from out-of-fold predictions over five contiguous time blocks, with no shuffling, so no future data leaks into a prediction.
- **Shapley values.** Interventional value function: features outside a coalition are held at their mean over normal hours.
- **Risk index.** α, β, γ = 0.5, 0.3, 0.2 and τ_mitigate = 0.16, τ_alert = 0.30. Each term is min–max scaled to [0, 1].
- **CUSUM.** Runs on the standardised deseasonalised CO2 residual with k = 1.0 and h = 20, frozen during labelled violation windows. The residual is autocorrelated (lag-1 ≈ 0.5), so a smaller k or h raises false alarms before the drift.
- **Recalibration.** The forecaster is refitted with the 50 newest post-drift hours weighted 10×. This is a batch stand-in for the online update in Eq. 23.

## Limitations

This is synthetic validation only. It shows the pipeline is consistent and executable, not that it works on a real facility. Thresholds (τ, λ, k, h) must be retuned on real data. Ridge regression stands in for the LSTM/Transformer core. Exact Shapley is tractable only for small feature sets; deep models need kernel or Deep SHAP.

## Citation

```bibtex
@inproceedings{soumya2026agenticdss,
  title  = {An Agentic Decision Support System for Industrial Emission Monitoring:
            Architecture, Mathematical Formulation, and a Simulated Case Study},
  author = {Soumya T and Vidhya, K. and Jenefa, A. and Palade, Vasile},
  year   = {2026}
}
```

## License

MIT, see `LICENSE`.
