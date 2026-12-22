#!/usr/bin/env python3
"""Simulation study: can a phase-model regression recover known Kuramoto coupling, and how does it compare
with standard synchrony measures (PLV, wPLI)?  ALL DATA HERE ARE SIMULATED (ground truth known by construction);
nothing in this file is, or may be presented as, real recordings.

Generative model (Euler-Maruyama, N oscillators, sampling rate fs):
    d theta_i = [ omega_i + sum_j K_ij sin(theta_j - theta_i) ] dt + sigma dW_i
Observation: x_i(t) = cos(theta_i(t)) + c * g(t) + eta_i(t)
    eta_i : white Gaussian measurement noise at a given SNR (dB, relative to signal power 0.5)
    g(t)  : a COMMON noise term shared by all channels (crude stand-in for shared reference / volume conduction),
            amplitude c (relative to the signal std). c=0 means no common term.
Estimator (per channel i): band-pass (zero-phase Butterworth, order 4) -> Hilbert phase -> regress the
    instantaneous frequency on sin(theta_j - theta_i) for j != i (ridge, intercept = omega_i)  =>  K_hat_ij.
Baselines: PLV = |<exp(i(theta_i-theta_j))>| on band-passed phases; wPLI = standard epoch-based form (1 s Hann epochs,
    per-bin |sum Im S| / sum |Im S|, averaged over the band) on the broadband signal.
Metrics (reported as mean +- SD over seeds):
    edge AUROC  : separates true edges from non-edges (pairs symmetrised for the symmetric baselines),
    node rho    : Spearman correlation between estimated and true node strength (sum_j |K_ij| + |K_ji|).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.stats import rankdata, spearmanr


def make_network(n, density, k_lo, k_hi, rng):
    K = (rng.random((n, n)) < density) * rng.uniform(k_lo, k_hi, (n, n))
    np.fill_diagonal(K, 0.0)
    return K


def simulate(K, omega, sigma, fs, seconds, rng, burn=2.0):
    n = K.shape[0]; steps = int((seconds + burn) * fs); dt = 1.0 / fs
    th = np.empty((steps, n)); th[0] = rng.uniform(0, 2 * np.pi, n)
    for t in range(1, steps):
        d = th[t - 1][None, :] - th[t - 1][:, None]            # d[i, j] = theta_j - theta_i
        th[t] = th[t - 1] + (omega + (K * np.sin(d)).sum(1)) * dt + sigma * np.sqrt(dt) * rng.standard_normal(n)
    return th[int(burn * fs):]


def observe(theta, snr_db, common, rng):
    x = np.cos(theta)
    noise_sd = np.sqrt(0.5 / 10 ** (snr_db / 10))
    x = x + noise_sd * rng.standard_normal(x.shape)
    if common > 0:
        x = x + common * np.std(np.cos(theta)) * rng.standard_normal((x.shape[0], 1))
    return x


def analytic(x, fs, band, trim_s=1.0):
    sos = butter(4, band, btype="band", fs=fs, output="sos")
    z = hilbert(sosfiltfilt(sos, x, axis=0), axis=0)
    k = int(trim_s * fs)
    return z[k:-k]


def estimate_K(z, fs, ridge):
    th = np.angle(z); n = th.shape[1]
    dth = np.angle(np.exp(1j * np.diff(th, axis=0))) * fs      # instantaneous frequency, rad/s
    th0 = th[:-1]; Kh = np.zeros((n, n))
    for i in range(n):
        idx = [j for j in range(n) if j != i]
        X = np.sin(th0[:, idx] - th0[:, [i]])
        X = np.column_stack([X, np.ones(len(X))])
        A = X.T @ X; lam = ridge * np.trace(A[:-1, :-1]) / (n - 1)
        reg = lam * np.eye(n); reg[-1, -1] = 0.0
        beta = np.linalg.solve(A + reg, X.T @ dth[:, i])
        Kh[i, idx] = beta[:-1]
    return Kh


def plv_pairs(z):
    n = z.shape[1]; th = np.angle(z); P = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            P[i, j] = P[j, i] = np.abs(np.mean(np.exp(1j * (th[:, i] - th[:, j]))))
    return P


def wpli_epochs(x, fs, band, epoch_s=1.0):
    """Standard epoch-based wPLI: for each frequency bin, |sum_e Im S_e| / sum_e |Im S_e| (cross-spectra over
    Hann-windowed epochs), then averaged over the bins inside `band`. Uses the broadband signal x."""
    m = int(epoch_s * fs); ne = x.shape[0] // m
    ep = x[: ne * m].reshape(ne, m, -1) * np.hanning(m)[None, :, None]
    F = np.fft.rfft(ep, axis=1); f = np.fft.rfftfreq(m, 1.0 / fs)
    sel = (f >= band[0]) & (f <= band[1]); F = F[:, sel, :]            # (epochs, bins, N)
    n = x.shape[1]; W = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            im = np.imag(F[:, :, i] * np.conj(F[:, :, j]))             # (epochs, bins)
            den = np.abs(im).sum(0); num = np.abs(im.sum(0))
            W[i, j] = W[j, i] = np.mean(np.where(den > 0, num / np.where(den > 0, den, 1), 0.0))
    return W


def auroc(scores, labels):
    r = rankdata(scores); n1 = labels.sum(); n0 = len(labels) - n1
    return (r[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def node_strength(M):
    A = np.abs(M); return A.sum(0) + A.sum(1)


def one_run(seed, n, seconds, snr_db, common, fs, band, ridge, density, k_lo, k_hi, sigma):
    rng = np.random.default_rng(seed)
    K = make_network(n, density, k_lo, k_hi, rng)
    omega = 2 * np.pi * (10.0 + 0.4 * rng.standard_normal(n))
    th = simulate(K, omega, sigma=sigma, fs=fs, seconds=seconds, rng=rng)
    x = observe(th, snr_db, common, rng)
    z = analytic(x, fs, band)
    Kh = estimate_K(z, fs, ridge); P = plv_pairs(z); W = wpli_epochs(x[int(1.0 * fs):-int(1.0 * fs)], fs, band)
    off = ~np.eye(n, dtype=bool)
    true_dir = (K > 0)[off].astype(int)                       # directed edges
    sym = ((K > 0) | (K.T > 0))[off].astype(int)              # undirected edges
    ts = node_strength(K)
    Ksym = (np.abs(Kh) + np.abs(Kh).T)[off]
    return dict(
        auc_K_dir=auroc(np.abs(Kh)[off], true_dir), auc_K_sym=auroc(Ksym, sym),
        auc_PLV=auroc(P[off], sym), auc_wPLI=auroc(W[off], sym),
        rho_K=spearmanr(node_strength(Kh), ts)[0], rho_PLV=spearmanr(P.sum(0), ts)[0], rho_wPLI=spearmanr(W.sum(0), ts)[0],
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--fs", type=float, default=250.0); ap.add_argument("--ridge", type=float, default=1e-2)
    ap.add_argument("--density", type=float, default=0.15)
    ap.add_argument("--k-lo", type=float, default=0.5); ap.add_argument("--k-hi", type=float, default=2.0)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--seconds", type=float, nargs="+", default=[5, 20, 60])
    ap.add_argument("--snr", type=float, nargs="+", default=[20, 10, 0])
    ap.add_argument("--common", type=float, nargs="+", default=[0.0, 1.0])
    a = ap.parse_args(argv)
    rows = []
    for sec in a.seconds:
        for snr in a.snr:
            for c in a.common:
                for s in range(a.seeds):
                    r = one_run(1000 + s, a.n, sec, snr, c, a.fs, (7.0, 13.0), a.ridge, a.density, a.k_lo, a.k_hi, a.sigma)
                    rows.append(dict(seconds=sec, snr_db=snr, common=c, seed=1000 + s, **r))
    df = pd.DataFrame(rows); a.out.parent.mkdir(parents=True, exist_ok=True); df.to_csv(a.out, sep="\t", index=False)
    cols = ["auc_K_sym", "auc_PLV", "auc_wPLI", "rho_K", "rho_PLV", "rho_wPLI"]
    g = df.groupby(["seconds", "snr_db", "common"])[cols]
    summ = g.mean().round(2).astype(str) + "+-" + g.std().round(2).astype(str)
    print(f"SIMULATED data. n={a.n} oscillators, fs={a.fs} Hz, band 7-13 Hz, ridge={a.ridge}, density={a.density}, K~U({a.k_lo},{a.k_hi}), sigma={a.sigma}, seeds={a.seeds}")
    print(summ.to_string()); print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
