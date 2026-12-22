"""Tests for scripts/kuramoto_validation.py. All data are simulated fixtures with known ground truth."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import kuramoto_validation as kv

def test_auroc_basic():
    assert kv.auroc(np.array([.9, .8, .2, .1]), np.array([1, 1, 0, 0])) == 1.0
    assert kv.auroc(np.array([.1, .2, .8, .9]), np.array([1, 1, 0, 0])) == 0.0
    assert abs(kv.auroc(np.array([.5, .5, .5, .5]), np.array([1, 1, 0, 0])) - 0.5) < 1e-12

def test_estimator_recovers_coupling_from_true_phases():
    rng = np.random.default_rng(0); n, fs = 12, 250.0
    K = kv.make_network(n, 0.15, 0.5, 2.0, rng); omega = 2 * np.pi * (10 + 0.4 * rng.standard_normal(n))
    th = kv.simulate(K, omega, 1.0, fs, 60, rng)
    Kh = kv.estimate_K(np.exp(1j * th), fs, 1e-3); off = ~np.eye(n, dtype=bool)
    assert kv.auroc(np.abs(Kh)[off], (K > 0)[off].astype(int)) > 0.9       # correctness on noiseless true phases

def test_zero_coupling_gives_near_zero_estimates():
    rng = np.random.default_rng(1); n, fs = 8, 250.0
    K = np.zeros((n, n)); omega = 2 * np.pi * (10 + 0.4 * rng.standard_normal(n))
    th = kv.simulate(K, omega, 1.0, fs, 60, rng); Kh = kv.estimate_K(np.exp(1j * th), fs, 1e-2)
    assert np.abs(Kh).max() < 1.0                                           # no spurious large couplings (true values are 0.5-2)

def test_wpli_symmetric_and_bounded():
    rng = np.random.default_rng(2); x = rng.standard_normal((2500, 5))
    W = kv.wpli_epochs(x, 250.0, (7.0, 13.0))
    assert np.allclose(W, W.T) and W.min() >= 0 and W.max() <= 1 and np.allclose(np.diag(W), 0)
