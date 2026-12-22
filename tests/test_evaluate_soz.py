"""Tests for scripts/evaluate_soz.py. Feature tables here are SIMULATED fixtures with known effects, used only to test the code."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_soz as ev

def make_table(n_pat=18, seed=0, effect=1.5):
    rng = np.random.default_rng(seed); rows = []
    for p in range(n_pat):
        for run in range(2):
            for g, gname in enumerate(["A", "B"]):
                n = 12; soz = np.zeros(n, int); start = (p + 3 * g) % (n - 4); soz[start:start + 4] = 1
                base = rng.standard_normal(n) * 0.0
                for i in range(n):
                    rows.append(dict(subject=f"sub-x{p:02d}", run=f"r{run}", group=gname, channel=f"{gname}{i+1}", status_tsv="good", n_group=n, soz=soz[i],
                                     logpow_alpha=effect * soz[i] + rng.standard_normal(),            # higher in SOZ
                                     logpow_theta=-effect * soz[i] + rng.standard_normal(),           # LOWER in SOZ (orientation test)
                                     line_length=rng.standard_normal(),                                 # pure noise
                                     coupling_alpha=effect * soz[i] + rng.standard_normal(),
                                     wpli_alpha=rng.standard_normal(),
                                     coupling_theta=effect * soz[i] + rng.standard_normal(),
                                     wpli_theta=effect * soz[i] + rng.standard_normal()))
    return pd.DataFrame(rows)

def run_eval(tmp, df, **kw):
    df.to_csv(tmp / "f.tsv", sep="\t", index=False)
    pd.DataFrame({"participant_id": sorted(df.subject.unique()), "outcome": "S"}).to_csv(tmp / "p.tsv", sep="\t", index=False)
    args = ["--features", str(tmp / "f.tsv"), "--participants", str(tmp / "p.tsv"), "--out", str(tmp / "o"), "--n-perm", "300", "--n-boot", "500"]
    for k, v in kw.items(): args += [f"--{k.replace('_', '-')}", str(v)]
    assert ev.main(args) == 0
    return pd.read_csv(tmp / "o" / "soz_eval_features.tsv", sep="\t").set_index("feature"), pd.read_csv(tmp / "o" / "soz_eval_primary.tsv", sep="\t").set_index("band")

def test_signal_flipped_and_noise_features(tmp_path):
    f, pr = run_eval(tmp_path, make_table())
    assert f.loc["logpow_alpha", "mean_oriented_auroc"] > 0.8 and f.loc["logpow_alpha", "p_shift_one_sided"] < 0.02
    assert f.loc["logpow_theta", "mean_oriented_auroc"] > 0.8                      # direction recovered without peeking
    assert abs(f.loc["line_length", "mean_oriented_auroc"] - 0.5) < 0.08 and f.loc["line_length", "p_shift_one_sided"] > 0.05
    assert f.loc["logpow_alpha", "ci_low"] > 0.5

def test_paired_contrast(tmp_path):
    f, pr = run_eval(tmp_path, make_table(seed=1))
    assert pr.loc["alpha", "delta"] > 0.2 and pr.loc["alpha", "p_holm"] < 0.05      # strong feature vs noise
    assert abs(pr.loc["theta", "delta"]) < 0.1 and pr.loc["theta", "p_holm"] > 0.05  # equal effects: no difference

def test_shift_null_is_calibrated_for_spatially_smooth_features():
    rng = np.random.default_rng(5); rows = []; F = 60
    for p in range(20):
        for run in range(2):
            for gname in ["A", "B"]:
                n = 12; soz = np.zeros(n, int); st = int(rng.integers(0, n - 4)); soz[st:st + 4] = 1
                if run == 0: sm = np.cumsum(rng.standard_normal((n, F)), axis=0)          # smooth along the contact index, NO relation to SOZ
                else: sm = sm + 0.2 * rng.standard_normal((n, F))                        # same underlying map in the second run
                for i in range(n):
                    d = dict(subject=f"sub-x{p:02d}", run=f"r{run}", group=gname, channel=f"{gname}{i+1}", soz=soz[i])
                    d.update({f"f{j}": sm[i, j] for j in range(F)}); rows.append(d)
    df = pd.DataFrame(rows); feats = [f"f{j}" for j in range(F)]
    units = ev.build_units(df, feats, 2)
    pats, obs, null = ev.engine(units, F, 300, np.random.default_rng(1))
    stat = np.nanmean(obs, axis=0); ns = np.nanmean(null, axis=1)
    p = np.array([(1 + (ns[:, j] >= stat[j]).sum()) / (1 + ns.shape[0]) for j in range(F)])
    assert (p < 0.05).mean() <= 0.15                                                    # nominal 5%; a free shuffle would be far worse here

def test_holm_and_bh_basic():
    assert np.allclose(ev.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.all(ev.bh([0.01, 0.02, 0.03]) <= 0.03 + 1e-12)


def test_raw_outputs_and_direction(tmp_path):
    f, pr = run_eval(tmp_path, make_table(seed=2))
    assert {"mean_raw_auroc", "n_raw_above_half"} <= set(f.columns)
    assert f.loc["logpow_alpha", "mean_raw_auroc"] > 0.7 and f.loc["logpow_theta", "mean_raw_auroc"] < 0.3   # raw direction visible
    raw = pd.read_csv(tmp_path / "o" / "soz_eval_patients_raw.tsv", sep="\t", index_col=0)
    assert raw.shape[0] == 18 and (raw.logpow_theta < 0.5).all()
    pp = pd.read_csv(tmp_path / "o" / "soz_eval_primary_patients.tsv", sep="\t")
    assert set(pp.band) == {"alpha", "theta"} and {"coupling_raw", "wpli_raw"} <= set(pp.columns)
