"""Fixture test for scripts/audit_runs.py (tiny made-up files, not data)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_runs, pandas as pd

def test_duration_and_checks(tmp_path):
    d = tmp_path / "sub-aa01" / "ses-x" / "ieeg"; d.mkdir(parents=True)
    stem = d / "sub-aa01_ses-x_task-ictal_run-01"
    (d / (stem.name + "_ieeg.vhdr")).write_text("[Common Infos]\nNumberOfChannels=2\nSamplingInterval=1000\n[Binary Infos]\nBinaryFormat=INT_16\nDataOrientation=MULTIPLEXED\n")
    (d / (stem.name + "_ieeg.eeg")).write_bytes(b"\0" * (2 * 2 * 1000))            # 1000 samples @1000 Hz = 1 s
    (d / (stem.name + "_ieeg.json")).write_text(json.dumps({"SamplingFrequency": 1000}))
    (d / (stem.name + "_channels.tsv")).write_text("name\ttype\nA1\tECOG\nA2\tECOG\n")
    (d / (stem.name + "_events.tsv")).write_text("onset\ttrial_type\n0.5\tx\n1.5\ty\n")   # 1.5 s is after the end
    out = tmp_path / "o.tsv"
    assert audit_runs.main(["--root", str(tmp_path), "--out", str(out)]) == 0
    r = pd.read_csv(out, sep="\t").iloc[0]
    assert r.duration_s == 1.0 and bool(r.size_divisible) and bool(r.nch_matches_tsv) and bool(r.event_after_end)
