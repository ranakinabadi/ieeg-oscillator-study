#!/usr/bin/env python3
"""Figures from the evaluate_soz.py outputs (one folder per analysis under --eval).

fig1_features_primary.png      primary analysis (success patients): oriented AUROC with 95% CI and raw direction per feature
fig2_patients_total_power.png  per-patient raw AUROC of total / theta power by center, success vs failure patients
fig3_sensitivity.png           total-power direction across analyses; coupling-minus-wPLI contrast by band and analysis
Every number plotted is read from the TSV files; nothing is typed in by hand.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FAMILY = {"logpow": "power", "relpow": "relative power", "line": "line length", "plv": "synchrony (PLV)", "wpli": "synchrony (wPLI)", "coupling": "oscillator coupling"}
COLORS = {"power": "#1f77b4", "relative power": "#7fb7e6", "line length": "#6b6b6b", "synchrony (PLV)": "#2ca02c", "synchrony (wPLI)": "#98df8a", "oscillator coupling": "#d62728"}
ORDER_BAND = ["total", "theta", "alpha", "beta", "gamma"]


def family(f):
    return FAMILY["line" if f.startswith("line") else f.split("_")[0]]


def feat_order(feats):
    key = lambda f: (list(FAMILY.values()).index(family(f)), ORDER_BAND.index(f.split("_")[-1]) if f.split("_")[-1] in ORDER_BAND else 9)
    return sorted(feats, key=key)


def fig1(ev: Path, out: Path):
    f = pd.read_csv(ev / "primary_S" / "soz_eval_features.tsv", sep="\t").set_index("feature")
    feats = feat_order(list(f.index)); y = np.arange(len(feats))[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 7.5), sharey=True, gridspec_kw={"width_ratios": [1.5, 1]})
    for yi, ft in zip(y, feats):
        r = f.loc[ft]; c = COLORS[family(ft)]
        ax[0].plot([r.ci_low, r.ci_high], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax[0].plot(r.mean_oriented_auroc, yi, "o", color=c, ms=7)
        if r.q_bh < 0.05: ax[0].text(0.985, yi, "*", ha="center", va="center", fontsize=15, color="black", transform=ax[0].get_yaxis_transform())
        ax[1].barh(yi, r.mean_raw_auroc - 0.5, left=0.5, color=c, height=0.62)
        ax[1].text(0.995, yi, f"{int(r.n_raw_above_half)}/{int(r.n_patients)}", ha="right", va="center", fontsize=8, transform=ax[1].get_yaxis_transform())
    for a in ax: a.axvline(0.5, color="black", lw=0.8, ls="--")
    ax[0].set_yticks(y); ax[0].set_yticklabels(feats); ax[0].set_xlim(0.1, 1.0)
    ax[0].set_xlabel("mean oriented patient AUROC (95% bootstrap CI)\n* BH q < 0.05")
    ax[1].set_xlim(0.1, 0.95); ax[1].set_xlabel("raw mean AUROC (> 0.5: higher in SOZ)\nlabel: patients above 0.5")
    h = [plt.Line2D([0], [0], marker="o", color=c, lw=2, label=k) for k, c in COLORS.items()]
    ax[0].legend(handles=h, loc="lower left", fontsize=8, frameon=False)
    fig.suptitle("Within-group SOZ vs non-SOZ discrimination, baseline window, success-outcome patients (n = 17; coupling n = 14)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(out / "fig1_features_primary.png", dpi=200); plt.close(fig)


def fig2(ev: Path, out: Path):
    S = pd.read_csv(ev / "primary_S" / "soz_eval_patients_raw.tsv", sep="\t", index_col=0).assign(outcome="success (S)")
    F = pd.read_csv(ev / "F_primary" / "soz_eval_patients_raw.tsv", sep="\t", index_col=0).assign(outcome="failure (F)")
    d = pd.concat([S, F]); d["center"] = d.index.str.extract(r"sub-([a-z]+)")[0].values
    centers = ["jh", "pt", "umf", "ummc"]; col = {"success (S)": "#1f77b4", "failure (F)": "#ff7f0e"}; rng = np.random.default_rng(0)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for a, feat in zip(ax, ["logpow_total", "logpow_theta"]):
        for oc, off in [("success (S)", -0.13), ("failure (F)", 0.13)]:
            for i, c in enumerate(centers):
                v = d[(d.center == c) & (d.outcome == oc)][feat].dropna().values
                a.scatter(i + off + rng.uniform(-0.05, 0.05, len(v)), v, color=col[oc], s=38, alpha=0.85, edgecolor="white", lw=0.5, label=oc if i == 0 else None)
            m = d[d.outcome == oc][feat].dropna(); a.axhline(m.mean(), color=col[oc], lw=1, ls=":")
        a.axhline(0.5, color="black", lw=0.8, ls="--"); a.set_xticks(range(4)); a.set_xticklabels([f"{c.upper()}\n(S {int(((d.center==c)&(d.outcome=='success (S)')&d[feat].notna()).sum())}, F {int(((d.center==c)&(d.outcome=='failure (F)')&d[feat].notna()).sum())})" for c in centers])
        a.set_title(feat); a.set_ylim(-0.03, 1.03)
    ax[0].set_ylabel("per-patient raw AUROC\n(> 0.5: higher in SOZ than non-SOZ, same group)")
    h, l = ax[0].get_legend_handles_labels(); ax[0].legend(h[:2], l[:2], loc="lower left", fontsize=8, frameon=False)
    fig.suptitle("Per-patient direction of the power difference (dotted lines: mean per outcome group)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(out / "fig2_patients_total_power.png", dpi=200); plt.close(fig)


def fig3(ev: Path, out: Path):
    order = ["primary_S", "S_carglobal", "S_cargroup", "S_status_good", "S_without_ummc", "S_ummc_only", "S_pt_only", "S_min3", "labelled_primary", "F_primary"]
    nice = {"primary_S": "primary (S, raw ref.)", "S_carglobal": "global CAR", "S_cargroup": "group CAR", "S_status_good": "dataset bad flags", "S_without_ummc": "without UMMC",
            "S_ummc_only": "UMMC only", "S_pt_only": "NIH only", "S_min3": ">= 3 per class (exploratory)", "labelled_primary": "all labelled", "F_primary": "failure (F)"}
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1, 1.15]})
    y = np.arange(len(order))[::-1]
    for yi, n in zip(y, order):
        f = pd.read_csv(ev / n / "soz_eval_features.tsv", sep="\t").set_index("feature").loc["logpow_total"]
        c = "#ff7f0e" if n == "F_primary" else "#1f77b4"
        ax[0].plot(f.mean_raw_auroc, yi, "o", color=c, ms=8)
        ax[0].text(1.0, yi, f"{int(f.n_raw_above_half)}/{int(f.n_patients)}", va="center", ha="right", fontsize=8, transform=ax[0].get_yaxis_transform())
    ax[0].axvline(0.5, color="black", ls="--", lw=0.8); ax[0].set_yticks(y); ax[0].set_yticklabels([nice[n] for n in order]); ax[0].set_xlim(0.35, 0.85)
    ax[0].set_xlabel("raw mean AUROC, total log power\nlabel: patients above 0.5"); ax[0].set_title("Direction of the power difference")
    bands = ["theta", "alpha", "beta", "gamma"]; M = np.full((len(order), 4), np.nan); star = np.zeros((len(order), 4), bool)
    for i, n in enumerate(order):
        t = pd.read_csv(ev / n / "soz_eval_primary.tsv", sep="\t")
        if "delta" not in t: continue
        for r in t.itertuples():
            if r.band in bands: M[i, bands.index(r.band)] = r.delta; star[i, bands.index(r.band)] = r.p_holm < 0.05
    im = ax[1].imshow(M, cmap="RdBu_r", vmin=-0.4, vmax=0.4, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(4):
            if np.isnan(M[i, j]): ax[1].text(j, i, "n/a", ha="center", va="center", fontsize=8, color="gray")
            else: ax[1].text(j, i, f"{M[i, j]:+.2f}" + ("*" if star[i, j] else ""), ha="center", va="center", fontsize=9, fontweight="bold" if star[i, j] else "normal")
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(bands); ax[1].set_yticks(range(len(order))); ax[1].set_yticklabels([nice[n] for n in order])
    ax[1].set_title("Coupling minus wPLI (oriented AUROC)\n* Holm p < 0.05 within that analysis"); fig.colorbar(im, ax=ax[1], shrink=0.8)
    fig.tight_layout(); fig.savefig(out / "fig3_sensitivity.png", dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig1(a.eval, a.out); fig2(a.eval, a.out); fig3(a.eval, a.out); print("wrote 3 figures to", a.out)


if __name__ == "__main__":
    main()
