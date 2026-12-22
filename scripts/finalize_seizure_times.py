#!/usr/bin/env python3
"""Merge the first-pass seizure table with the human-decision overrides and define analysis windows.

Inputs : seizure_times_draft.tsv (draft_seizure_times.py), configs/seizure_overrides.tsv (decision record)
Output : seizure_times_curated.tsv

Definitions (parameters, not standards):
  run_key           'sub-XXX_run-NN' (BIDS entities sub + run)
  onset_s/offset_s  from auto rules, overridden by the decision file. include_primary is the per-run seizure-time flag.
  ref_s             reference time for the baseline: onset_s if known, else the JHH 'SZ EVENT' time (meaning not assumed;
                    guard band protects against onset uncertainty), else none.
  baseline window   [baseline_start, ref_s - guard]; baseline_ok if its length >= --min-baseline-len. baseline_start must equal
                    extract_features.py --baseline-start (default 2 s, skipping the start-of-recording transient).
  Analysis A (baseline state): runs with baseline_ok.   Analysis B (seizure-time): include_primary and baseline_ok.
"""
import argparse, sys
from pathlib import Path
import pandas as pd

def key(run):  # 'sub-pt11_ses-presurgery_task-ictal_acq-ecog_run-03' -> 'sub-pt11_run-03'
    parts = run.split("_"); return f"{parts[0]}_{[p for p in parts if p.startswith('run-')][0]}"

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draft", required=True, type=Path); ap.add_argument("--overrides", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--guard", type=float, default=10.0); ap.add_argument("--min-baseline-len", type=float, default=20.0)
    ap.add_argument("--baseline-start", type=float, default=2.0)
    a = ap.parse_args(argv)
    d = pd.read_csv(a.draft, sep="\t"); o = pd.read_csv(a.overrides, sep="\t")
    d["run_key"] = d.run.map(key)
    unknown = set(o.run_key) - set(d.run_key)
    if unknown:
        print("overrides refer to unknown runs:", sorted(unknown), file=sys.stderr); return 2
    d = d.merge(o.rename(columns={"onset_s": "o_on", "offset_s": "o_off", "include_primary": "o_inc", "basis": "basis"}), on="run_key", how="left")
    for c in ("o_on", "o_off", "o_inc"):
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    d["onset_s"] = pd.to_numeric(d["onset_s"], errors="coerce").astype(float)
    d["offset_s"] = pd.to_numeric(d["offset_s"], errors="coerce").astype(float)
    ov = d.o_inc.notna()
    if ov.any():
        d.loc[ov, "onset_s"] = d.loc[ov, "o_on"]; d.loc[ov, "offset_s"] = d.loc[ov, "o_off"]
    d["status_final"] = d.status
    d.loc[ov & (d.o_inc == 1), "status_final"] = "override_included"
    d.loc[ov & (d.o_inc == 0), "status_final"] = "excluded_primary"
    auto = d.status.isin(["auto_clean", "auto_single"]) & ~ov
    d["include_primary"] = (auto | (ov & (d.o_inc == 1))) & d.onset_s.notna() & d.offset_s.notna()
    d["ref_s"] = d.onset_s.where(d.onset_s.notna(), d.sz_event_s)
    d["baseline_len_s"] = (d.ref_s - a.guard - a.baseline_start).clip(lower=0)
    d["baseline_ok"] = d.baseline_len_s >= a.min_baseline_len
    d["analysis_A"] = d.baseline_ok
    d["analysis_B"] = d.include_primary & d.baseline_ok
    d = d.drop(columns=["o_on", "o_off", "o_inc"])
    d.to_csv(a.out, sep="\t", index=False)
    d["pref"] = d.center_prefix
    print(d.groupby("pref")[["analysis_A", "analysis_B"]].sum().astype(int).to_string())
    print("runs A:", int(d.analysis_A.sum()), " runs B:", int(d.analysis_B.sum()),
          "| patients A:", d[d.analysis_A].subject.nunique(), " patients B:", d[d.analysis_B].subject.nunique())
    print(f"wrote {a.out} (guard={a.guard}s, baseline start={a.baseline_start}s, min baseline length={a.min_baseline_len}s)"); return 0

if __name__ == "__main__":
    sys.exit(main())
