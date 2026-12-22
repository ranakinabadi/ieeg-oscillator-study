"""Fixture test for scripts/extract_features.py. The recordings built here are SIMULATED test fixtures
(noise + a 10 Hz component in known channels), used only to check the code; they are not data."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import extract_features as ef, kuramoto_validation as kv

FS, DUR = 1000.0, 100
NAMES = ["A1","A2","A3","A4","A5","A6","B1","B2","B3","B4","B5","B6","C1","C2","D1","N/A","EKG1"]
TYPES = ["ECOG"]*15 + ["ECOG"] + ["MISC"]
STATUS = ["good"]*14 + ["bad"] + ["good"]*2

def build(root: Path, run="sub-aa01_ses-presurgery_task-ictal_acq-ecog_run-01", swap_names=False, seed=0, wild=False):
    rng = np.random.default_rng(seed); t = np.arange(int(FS * DUR)) / FS
    x = rng.standard_normal((len(t), len(NAMES)))
    for i in range(3): x[:, i] += 1.5 * np.sin(2 * np.pi * 10 * t + 0.1 * i)          # alpha in A1-A3 only
    x += 3 * rng.standard_normal((len(t), 1))                                        # common component
    if wild: x[:, NAMES.index("B6")] *= 30                                           # one artefact-dominated channel
    d = root / "sub-aa01" / "ses-presurgery" / "ieeg"; d.mkdir(parents=True, exist_ok=True)
    x.astype("<f4").tofile(d / (run + "_ieeg.eeg"))
    names_hdr = list(NAMES); 
    if swap_names: names_hdr[0], names_hdr[1] = names_hdr[1], names_hdr[0]
    hdr = ("[Common Infos]\nDataFile=x.eeg\nDataFormat=BINARY\nDataOrientation=MULTIPLEXED\n"
           f"NumberOfChannels={len(NAMES)}\nSamplingInterval=1000\n[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n[Channel Infos]\n"
           + "".join(f"Ch{i+1}={n},,1,\u00b5V\n" for i, n in enumerate(names_hdr)))
    (d / (run + "_ieeg.vhdr")).write_text(hdr)
    (d / (run + "_ieeg.json")).write_text(json.dumps({"SamplingFrequency": FS}))
    pd.DataFrame({"name": NAMES, "type": TYPES, "status": STATUS}).to_csv(d / (run + "_channels.tsv"), sep="\t", index=False)
    return run

def tables(tmp, run, ref_s=80.0):
    cur = pd.DataFrame({"subject": ["sub-aa01"], "run": [run], "ref_s": [ref_s], "analysis_A": [True]})
    cur.to_csv(tmp / "cur.tsv", sep="\t", index=False)
    pd.DataFrame({"subject": "sub-aa01", "channel": ["A1","A2","A3","A4","B1","B2"], "soz": [1,1,0,0,0,1]}).to_csv(tmp / "lab.tsv", sep="\t", index=False)

def run_cli(tmp, scheme, extra=()):
    out = tmp / f"out_{scheme}"
    rc = ef.main(["--root", str(tmp / "root"), "--labels", str(tmp / "lab.tsv"), "--curated", str(tmp / "cur.tsv"),
                  "--out", str(out), "--scheme", scheme, *extra])
    return rc, out

def test_car_group_selects_channels_and_features(tmp_path):
    run = build(tmp_path / "root"); tables(tmp_path, run)
    rc, out = run_cli(tmp_path, "car_group"); assert rc == 0
    f = pd.read_csv(out / "features.tsv.gz", sep="\t"); qc = pd.read_csv(out / "run_qc.tsv", sep="\t")
    assert qc.status.iloc[0] == "processed" and qc.window_start_s.iloc[0] == 10.0 and qc.window_end_s.iloc[0] == 70.0
    assert sorted(f.channel) == sorted(NAMES[:12])                # C (2 ch, <4), bad D1, 'N/A' and MISC all excluded
    assert f.soz.notna().sum() == 6 and f.set_index("channel").soz["B2"] == 1
    a = f.set_index("channel")
    assert a.relpow_alpha[["A1","A2","A3"]].min() > a.relpow_alpha[["A4","A5","A6","B1","B2"]].max()
    assert a.plv_alpha[["A1","A2","A3"]].mean() > a.plv_alpha[["B1","B2","B3"]].mean()
    assert a.coupling_alpha.notna().all() and (qc.n_group_coupling_fits.iloc[0] == 8)   # 2 groups x 4 bands
    assert abs(qc.line_noise_ratio_pre.iloc[0] - 1.0) < 0.5 and qc.line_noise_ratio_post.iloc[0] < qc.line_noise_ratio_pre.iloc[0]

def test_raw_scheme_keeps_small_group_but_no_group_features(tmp_path):
    run = build(tmp_path / "root"); tables(tmp_path, run)
    rc, out = run_cli(tmp_path, "raw"); assert rc == 0
    f = pd.read_csv(out / "features.tsv.gz", sep="\t").set_index("channel")
    assert {"C1", "C2"} <= set(f.index) and f.loc[["C1", "C2"], "plv_alpha"].isna().all() and f.loc["A1", "plv_alpha"] == f.loc["A1", "plv_alpha"]

def test_skips_are_reported_not_silent(tmp_path):
    run = build(tmp_path / "root", swap_names=True); tables(tmp_path, run)
    rc, out = run_cli(tmp_path, "car_group"); qc = pd.read_csv(out / "run_qc.tsv", sep="\t")
    assert rc == 1 and "names in .vhdr differ" in qc.status.iloc[0]
    tmp2 = tmp_path / "t2"; tmp2.mkdir(); run = build(tmp2 / "root"); tables(tmp2, run, ref_s=25.0)
    rc, out = run_cli(tmp2, "car_group"); qc = pd.read_csv(out / "run_qc.tsv", sep="\t")
    assert rc == 1 and "baseline window" in qc.status.iloc[0]

def test_group_car_zero_mean_and_vectorised_wpli_matches_reference():
    rng = np.random.default_rng(3); x = rng.standard_normal((500, 6)); groups = np.array(list("AAAABB"))
    y, keep = ef.apply_reference(x, groups, "car_group", 4)
    assert keep.tolist() == [True]*4 + [False]*2 and np.allclose(y[:, :4].mean(1), 0)
    z = rng.standard_normal((5000, 5))
    assert np.allclose(ef.wpli_matrix(z, 250.0, (8.0, 13.0)), kv.wpli_epochs(z, 250.0, (8.0, 13.0)), atol=1e-9)


def test_channel_filters_label_blind_and_status_good(tmp_path):
    run = build(tmp_path / "root", wild=True); tables(tmp_path, run)
    rc, out = run_cli(tmp_path, "raw", ("--channel-filter", "signal_qc", "--out", str(tmp_path / "o_qc"))) if False else (None, None)
    def go(filt):
        o = tmp_path / f"out_{filt}"
        rc = ef.main(["--root", str(tmp_path / "root"), "--labels", str(tmp_path / "lab.tsv"), "--curated", str(tmp_path / "cur.tsv"),
                      "--out", str(o), "--scheme", "raw", "--channel-filter", filt])
        return rc, pd.read_csv(o / "features.tsv.gz", sep="\t"), pd.read_csv(o / "run_qc.tsv", sep="\t")
    rc, f, qc = go("signal_qc")
    assert rc == 0 and "B6" not in set(f.channel) and "D1" in set(f.channel)       # wild channel dropped; status flag ignored
    assert qc.n_qc_excluded.iloc[0] == 1 and "line_power_frac_pre" in qc.columns and qc.flank_post_over_pre.iloc[0] > 0
    assert "line_noise_flag" in qc.columns
    cq = pd.read_csv(tmp_path / "out_signal_qc" / "channel_qc.tsv.gz", sep="\t").set_index("channel")
    assert bool(cq.loc["B6", "excluded"]) and not cq.drop(index="B6").excluded.any() and cq.loc["B6", "log10_var"] > cq.loc["B1", "log10_var"] + 2
    rc, f, qc = go("status_good")
    assert "D1" not in set(f.channel) and "B6" in set(f.channel) and (f.status_tsv == "good").all()
    rc, f, qc = go("all")
    assert {"B6", "D1"} <= set(f.channel) and "N/A" not in set(f.channel) and "EKG1" not in set(f.channel)
