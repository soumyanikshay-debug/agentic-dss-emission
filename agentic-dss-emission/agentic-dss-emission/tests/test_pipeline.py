import numpy as np

from agentic_dss import data, models, decision, reflect


def test_shapley_efficiency_and_linear_case():
    w = np.array([0.5, -1.0, 2.0, 0.0, 0.3])
    f = lambda A: A @ w
    x = np.array([1.0, 2.0, -1.0, 4.0, 0.5])
    bg = np.zeros(5)
    phi, f_full, f_empty = models.exact_shapley(f, x, bg)
    assert abs(phi.sum() - (f_full - f_empty)) < 1e-12      # efficiency
    assert np.allclose(phi, w * (x - bg))                    # exact for linear models
    assert phi[3] == 0.0                                     # null player


def test_policy_tiers():
    a = decision.policy([0.05, 0.2, 0.5], tau_mitigate=0.16, tau_alert=0.30)
    assert list(a) == ["MONITOR", "MITIGATE", "ALERT"]


def test_cusum_detects_step_after_onset():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 1000)
    x[600:] += 2.0
    _, alarm = reflect.cusum(x, mu0=0.0, k=1.0, h=20.0)
    assert alarm is not None and 600 <= alarm < 700


def test_simulation_is_seeded():
    a = data.generate(data.SimConfig(seed=3))
    b = data.generate(data.SimConfig(seed=3))
    assert np.array_equal(a.X_true, b.X_true)
    assert 0 < a.labels.mean() < 0.05                        # violations are rare
    assert abs(a.mask.mean() - 0.02) < 0.01                  # ~2% missing
