"""Unit tests for SOZ token parsing and ID mapping (fixtures are strings only, not data)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pandas as pd
from build_soz_labels import norm_id, parse_contacts

def test_ranges_case_and_separators():
    names, bad = parse_contacts("PST1-4: AST1-2, mst1-2; G29-30,G39-40")
    assert names == {"PST1","PST2","PST3","PST4","AST1","AST2","MST1","MST2","G29","G30","G39","G40"} and bad == []

def test_unparsed_tokens_are_reported_not_dropped():
    names, bad = parse_contacts("AT1; weird; G5-3; 12")
    assert names == {"AT1"} and sorted(bad) == ["12", "G5-3", "weird"]

def test_empty_cell_means_unknown():
    assert parse_contacts(float("nan")) == (None, [])
    assert parse_contacts(pd.NA)[0] is None

def test_id_mapping():
    assert norm_id("ummc_001") == norm_id("sub-ummc001") == ("ummc", 1)
    assert norm_id("pt1") == norm_id("sub-pt01") == ("pt", 1)
    assert norm_id("jh101") == ("jh", 101) and norm_id("pt10") != norm_id("pt1")


def test_finalize_baseline_start_matches_extractor(tmp_path):
    import finalize_seizure_times as fz
    d = pd.DataFrame({"subject": ["sub-aa01"], "run": ["sub-aa01_ses-x_task-ictal_run-01"], "center_prefix": ["umf"], "sfreq_json": [1000.0],
                      "onset_s": [31.0], "offset_s": [90.0], "status": ["auto_clean"], "sz_event_s": [None], "first_change_s": [None],
                      "clinical_onset_s": [None], "onset_label": ["x"], "offset_label": ["y"], "onset_candidates": [""], "offset_candidates": [""], "notes": [""], "baseline_ok": [True]})
    d.to_csv(tmp_path / "d.tsv", sep="\t", index=False)
    pd.DataFrame({"run_key": [], "onset_s": [], "offset_s": [], "include_primary": [], "basis": []}).to_csv(tmp_path / "o.tsv", sep="\t", index=False)
    assert fz.main(["--draft", str(tmp_path / "d.tsv"), "--overrides", str(tmp_path / "o.tsv"), "--out", str(tmp_path / "c.tsv")]) == 0
    c = pd.read_csv(tmp_path / "c.tsv", sep="\t")
    assert c.baseline_len_s.iloc[0] == 19.0 and not bool(c.analysis_A.iloc[0])     # 31 - 10 - 2 = 19 < 20
