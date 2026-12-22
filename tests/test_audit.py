"""Structural test for scripts/audit_dataset.py.

The tree built here is a TEST FIXTURE: a few hand-written sidecar files with made-up
values, used only to check that the script runs, counts correctly, and does not crash on
missing/odd files. It is not data and must never be used for any result.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_dataset as ad  # noqa: E402


def _write(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def build_fixture(root: Path) -> None:
    _write(root / "dataset_description.json", json.dumps({"Name": "fixture", "BIDSVersion": "1.4.0", "License": "CC0"}))
    _write(root / "participants.tsv", "participant_id\toutcome\nsub-aa01\tsuccess\nsub-bb01\tn/a\nsub-bb02\tfailure\n")
    # sub-aa01: well-formed, two runs, seizure markers
    d = root / "sub-aa01" / "ses-presurgery" / "ieeg"
    for run in ("01", "02"):
        stem = f"sub-aa01_ses-presurgery_task-ictal_acq-seeg_run-{run}"
        _write(d / f"{stem}_ieeg.json", json.dumps({"SamplingFrequency": 1000, "iEEGReference": "unknown"}))
        _write(d / f"{stem}_channels.tsv",
               "name\ttype\tstatus\tstatus_description\nA1\tSEEG\tgood\tsoz\nA2\tSEEG\tgood\tn/a\nB1\tSEEG\tbad\tn/a\nweird-name\tSEEG\tgood\tn/a\n")
        _write(d / f"{stem}_events.tsv",
               "onset\tduration\ttrial_type\n10\t0\tEEG onset\n12\t0\tMarker On\n60\t0\toffset\n5\t0\tsomething else\n")
        _write(d / f"{stem}.vhdr", "[Common Infos]\nSamplingInterval=1000\n")
    # sub-bb01: no session dir, missing events file, no ieeg.json -> must warn, not crash
    d2 = root / "sub-bb01" / "ieeg"
    _write(d2 / "sub-bb01_task-ictal_run-01_channels.tsv", "name\ttype\nC1\tECOG\nC2\tECOG\n")
    # sub-bb02: ieeg dir missing entirely
    (root / "sub-bb02").mkdir(parents=True)


def test_audit_runs_and_counts(tmp_path):
    build_fixture(tmp_path)
    ad.warnings.clear()
    card = ad.audit(tmp_path)

    assert card["n_subject_dirs"] == 3
    assert card["subject_id_prefix_counts"] == {"aa": 1, "bb": 2}
    assert card["file_counts"]["ieeg_json"] == 2
    assert card["file_counts"]["events_tsv"] == 2
    assert card["file_counts"]["channels_tsv"] == 3
    assert card["sampling_frequency"]["overall"] == {"1000": 2}
    assert card["sampling_frequency"]["by_subject_prefix"]["aa"]["vhdr:1000.0"] == 2

    # name parsing: 3 of 4 channels parse for aa (A1, A2, B1 yes; 'weird-name' no)
    rate = card["channels"]["name_parse_rate_by_prefix"]["aa"]
    assert rate["channels"] == 8 and rate["parsed"] == 6

    # marker audit: 'EEG onset' and 'Marker On' matched; 'something else' unmatched
    rep = card["seizure_marker_audit"]["aa"]
    assert "EEG onset" in rep["matched_by_pattern"]["eeg_onset"]
    assert "Marker On" in rep["matched_by_pattern"]["spect_marker"]
    assert "something else" in rep["unmatched_top"]

    # robustness: missing ieeg dir for sub-bb02 must be warned about, not crash
    assert any("No ieeg/ directory" in w for w in ad.warnings)


def test_cli_writes_outputs(tmp_path):
    root, out = tmp_path / "root", tmp_path / "out"
    build_fixture(root)
    assert ad.main(["--root", str(root), "--out", str(out)]) == 0
    for name in ("data_card.json", "data_card.md", "warnings.txt"):
        assert (out / name).exists()
    assert ad.main(["--root", str(tmp_path / "nope"), "--out", str(out)]) == 2
