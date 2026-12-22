#!/usr/bin/env python3
"""Within-group SOZ-vs-rest evaluation of per-channel features (see docs/analysis_plan.md; fixed BEFORE any result).

Definitions
  unit        one (subject, run, group) with >= min_per_class SOZ and >= min_per_class non-SOZ retained channels.
  unit AUROC  P(feature of a random SOZ channel > feature of a random non-SOZ channel in the same group), ties = 1/2.
  patient     weighted mean of its unit AUROCs, weight = n_soz * n_nonsoz (so every SOZ/non-SOZ pair counts once per run).
  orientation feature direction is unknown in advance: for each patient the sign comes from the OTHER patients
              (leave-one-patient-out): oriented = 0.5 + s * (AUROC - 0.5), s = sign of the sum over other patients of (AUROC - 0.5).
  statistic   mean oriented patient AUROC (null expectation 0.5; one-sided p for > 0.5). CI: percentile bootstrap over
              patients of the oriented values (approximate: orientation is not recomputed inside each resample).
  null        contiguity-preserving: within each (subject, group) the SOZ labels, ordered by contact number, are circularly
              shifted by one random fraction (shared across that group's runs); the full procedure incl. orientation is repeated.
  paired      coupling_b vs wpli_b: restricted to units where BOTH are available; statistic = mean over patients of
              (oriented coupling - oriented wPLI); two-sided shift-null p; Holm correction across bands.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ID_COLS = {"subject", "run", "group", "channel", "status_tsv", "n_group", "soz", "scheme", "channel_filter", "window_start_s", "window_end_s"}
BANDS = ["theta", "alpha", "beta", "gamma"]


def contact_number(name: str) -> int:
    m = re.search(r"(\d+)$", name); return int(m.group(1)) if m else 0


def build_units(df: pd.DataFrame, feats: list[str], min_per_class: int):
    units = []
    for (sub, run, grp), g in df.groupby(["subject", "run", "group"], sort=False):
        y = g.soz.values.astype(int); n1 = int(y.sum()); n0 = len(y) - n1
        if n1 < min_per_class or n0 < min_per_class: continue
        order = np.argsort([contact_number(c) for c in g.channel.values], kind="stable")
        g = g.iloc[order]; y = g.soz.values.astype(int)
        X = g[feats].values.astype(float)
        avail = np.isfinite(X).all(axis=0)
        R = np.zeros((len(feats), len(g)))
        for j in range(len(feats)):
            if avail[j]: R[j] = rankdata(X[:, j])
        units.append(dict(subject=sub, run=run, group=grp, n=len(g), n1=n1, n0=n0, y=y, R=R, avail=avail, w=float(n1 * n0)))
    return units


def unit_auc(u, y):
    return (u["R"] @ y - u["n1"] * (u["n1"] + 1) / 2.0) / (u["n1"] * u["n0"])


def patient_matrix(units, patients, F, aucs):
    num = np.zeros((len(patients), F)); den = np.zeros((len(patients), F)); pidx = {p: i for i, p in enumerate(patients)}
    for u, a in zip(units, aucs):
        i = pidx[u["subject"]]; m = u["avail"]
        num[i, m] += u["w"] * a[m]; den[i, m] += u["w"]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def orient(P):
    """leave-one-patient-out orientation; P is patients x features (NaN = unavailable)."""
    dev = P - 0.5; valid = np.isfinite(dev); tot = np.nansum(dev, axis=0, keepdims=True)
    others = tot - np.where(valid, dev, 0.0); n_valid = valid.sum(0, keepdims=True)
    s = np.where(others >= 0, 1.0, -1.0)
    out = 0.5 + s * dev
    out[~valid | (n_valid < 2)] = np.nan
    return out


def engine(units, F, n_perm, rng, return_raw=False):
    patients = sorted({u["subject"] for u in units})
    raw = patient_matrix(units, patients, F, [unit_auc(u, u["y"]) for u in units])
    obs = orient(raw)
    keys = sorted({(u["subject"], u["group"]) for u in units}); kidx = {k: i for i, k in enumerate(keys)}
    null = np.zeros((n_perm, len(patients), F))
    for b in range(n_perm):
        frac = rng.random(len(keys)); aucs = []
        for u in units:
            k = 1 + int(frac[kidx[(u["subject"], u["group"])]] * (u["n"] - 1)); k = min(max(k, 1), u["n"] - 1)
            aucs.append(unit_auc(u, np.roll(u["y"], k)))
        null[b] = orient(patient_matrix(units, patients, F, aucs))
    return (patients, obs, null, raw) if return_raw else (patients, obs, null)


def boot_ci(vals, rng, B=5000):
    v = vals[np.isfinite(vals)]
    if len(v) < 2: return (np.nan, np.nan)
    m = np.array([rng.choice(v, len(v), replace=True).mean() for _ in range(B)]); return tuple(np.percentile(m, [2.5, 97.5]))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def bh(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty_like(p); prev = 1.0
    for r in range(m - 1, -1, -1):
        i = o[r]; prev = min(prev, p[i] * m / (r + 1)); adj[i] = prev
    return adj


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True, type=Path); ap.add_argument("--participants", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--population", choices=["S", "F", "NR", "labelled"], default="S")
    ap.add_argument("--min-per-class", type=int, default=2); ap.add_argument("--min-patients", type=int, default=5)
    ap.add_argument("--n-perm", type=int, default=2000); ap.add_argument("--n-boot", type=int, default=5000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-qc", type=Path, help="run_qc.tsv; with --drop-line-flag, runs flagged for line noise are dropped")
    ap.add_argument("--drop-line-flag", action="store_true"); ap.add_argument("--drop-gamma", action="store_true")
    ap.add_argument("--exclude-centers", nargs="*", default=[]); ap.add_argument("--only-centers", nargs="*", default=[])
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)

    df = pd.read_csv(a.features, sep="\t"); df = df[df.soz.notna()].copy()
    part = pd.read_csv(a.participants, sep="\t")[["participant_id", "outcome"]].rename(columns={"participant_id": "subject"})
    df = df.merge(part, on="subject", how="left")
    if a.population != "labelled": df = df[df.outcome == a.population]
    center = df.subject.str.extract(r"sub-([a-z]+)")[0]
    if a.exclude_centers: df = df[~center.isin(a.exclude_centers)]
    if a.only_centers: df = df[center.isin(a.only_centers)]
    if a.drop_line_flag:
        q = pd.read_csv(a.run_qc, sep="\t"); df = df[~df.run.isin(q[q.line_noise_flag.astype(bool)].run)]
    feats = [c for c in df.columns if c not in ID_COLS and c != "outcome" and df[c].dtype != object]
    if a.drop_gamma: feats = [f for f in feats if "gamma" not in f]
    units = build_units(df, feats, a.min_per_class)
    if not units:
        print("no mixed-group units", file=sys.stderr); return 2
    F = len(feats); patients, obs, null, raw = engine(units, F, a.n_perm, rng, return_raw=True)
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(obs, index=patients, columns=feats).to_csv(a.out / "soz_eval_patients.tsv", sep="\t")
    pd.DataFrame(raw, index=patients, columns=feats).to_csv(a.out / "soz_eval_patients_raw.tsv", sep="\t")   # unoriented AUROC > 0.5: SOZ higher

    rows = []
    for j, f in enumerate(feats):
        o = obs[:, j]; nv = int(np.isfinite(o).sum())
        if nv < a.min_patients: rows.append(dict(feature=f, n_patients=nv)); continue
        stat = np.nanmean(o); ns = np.nanmean(null[:, :, j], axis=1)
        lo, hi = boot_ci(o, rng, a.n_boot)
        rows.append(dict(feature=f, n_patients=nv, mean_raw_auroc=np.nanmean(raw[:, j]), n_raw_above_half=int((raw[:, j] > 0.5).sum()), mean_oriented_auroc=stat, ci_low=lo, ci_high=hi, p_shift_one_sided=(1 + int((ns >= stat).sum())) / (1 + len(ns))))
    res = pd.DataFrame(rows)
    if "p_shift_one_sided" in res: res["q_bh"] = np.nan; ok = res.p_shift_one_sided.notna(); res.loc[ok, "q_bh"] = bh(res.loc[ok, "p_shift_one_sided"])
    res.to_csv(a.out / "soz_eval_features.tsv", sep="\t", index=False)

    prim = []; prim_pat = []
    for b in BANDS:
        c, w = f"coupling_{b}", f"wpli_{b}"
        if c not in feats or w not in feats: continue
        cj, wj = feats.index(c), feats.index(w)
        sub = [u for u in units if u["avail"][cj] and u["avail"][wj]]
        if len({u["subject"] for u in sub}) < a.min_patients: prim.append(dict(band=b, n_patients=len({u["subject"] for u in sub}))); continue
        pats, o2, n2, r2 = engine(sub, F, a.n_perm, rng, return_raw=True)
        prim_pat += [dict(band=b, subject=pp, coupling_oriented=o2[i, cj], wpli_oriented=o2[i, wj], coupling_raw=r2[i, cj], wpli_raw=r2[i, wj]) for i, pp in enumerate(pats)]
        d = o2[:, cj] - o2[:, wj]; dn = n2[:, :, cj] - n2[:, :, wj]
        stat = np.nanmean(d); ns = np.nanmean(dn, axis=1); lo, hi = boot_ci(d, rng, a.n_boot)
        prim.append(dict(band=b, n_patients=int(np.isfinite(d).sum()), coupling_oriented=np.nanmean(o2[:, cj]), wpli_oriented=np.nanmean(o2[:, wj]),
                         delta=stat, ci_low=lo, ci_high=hi, p_two_sided=(1 + int((np.abs(ns) >= abs(stat)).sum())) / (1 + len(ns))))
    pr = pd.DataFrame(prim)
    if "p_two_sided" in pr:
        ok = pr.p_two_sided.notna(); pr["p_holm"] = np.nan; pr.loc[ok, "p_holm"] = holm(pr.loc[ok, "p_two_sided"])
    pr.to_csv(a.out / "soz_eval_primary.tsv", sep="\t", index=False)
    pd.DataFrame(prim_pat).to_csv(a.out / "soz_eval_primary_patients.tsv", sep="\t", index=False)
    print(f"{len(units)} units, {len(patients)} patients, {F} features, population={a.population}")
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False)); print(); print(pr.round(3).to_string(index=False)); return 0


if __name__ == "__main__":
    sys.exit(main())
