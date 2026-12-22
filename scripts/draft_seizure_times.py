#!/usr/bin/env python3
"""First-pass seizure onset/offset table for ds003029 v1.0.7 from *_events.tsv (+ *_ieeg.json).

This produces a DRAFT for hand review. It encodes explicit string rules and never interprets clinical
free text beyond them. Event labels are truncated (about 20 characters) by the source files.

Per-center rules (decided before looking at any results):
  umf   onset = 'eeg sz start', offset = 'eeg sz end'                      -> auto_clean if exactly one each
  ummc  onset = 'sz onset',     offset = 'sz offset'                       -> auto_clean if exactly one each
  pt    (NIH) onset candidates: label contains the word 'onset', not 'clinical', not starting with '?'.
        offset candidates: label is/contains offset|sz end|seizure off|definite off|'end' (whole label),
        not starting with 'possible'. '1st change' and 'clinical onset' are kept as SEPARATE fields.
        -> auto_single if exactly one onset and one offset candidate (onset < offset), else review;
           no_marker if the run has no seizure-like label at all.
  jh    (JHH) free text only. 'SZ EVENT' marker time is recorded as sz_event_s (its meaning is NOT assumed).
        Onset/offset candidates are listed, never auto-selected. status is always review.
Always ignored as non-seizure markers: pure numbers, 'Schedule', 'Segment:*', 'A1+A2 OFF', 'MARK ON/OFF'.
'baseline_ok' = onset_s >= --min-baseline (default 30 s, a parameter, not a standard).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

NOISE = re.compile(r"^(\+?\d+(\.\d+)?|Schedule|Segment:.*|New Segment.*|A1\+A2 OFF|MARK ON|MARK OFF)$", re.I)
SEIZURE_LIKE = re.compile(r"onset|start|begin|\bsz\b|seiz|ictal|1st change|offset|\bend\b|\boff\b|\bover\b", re.I)
PT_ONSET = re.compile(r"\bonset\b", re.I)
PT_OFFSET = re.compile(r"^(offset.*|sz end|seizure off|definite off|end|off)$", re.I)
JH_ONSET = re.compile(r"electrographic ons|clinical onset|\bonset\b", re.I)
JH_OFFSET = re.compile(r"electrographic end|clinical end|seizure over|^z over$|^over$|end fast", re.I)


def prefix(sub: str) -> str:
    return re.match(r"sub-([a-z]+)", sub).group(1)


def read_events(f):
    e = pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)
    e["t"] = pd.to_numeric(e["onset"], errors="coerce")
    e["lab"] = e["trial_type"].str.strip()
    return e.dropna(subset=["t"])


def fmt(rows):
    return "; ".join(f"{r.t:.3f}:{r.lab}" for r in rows.itertuples())


def draft_run(e: pd.DataFrame, pref: str) -> dict:
    keep = e[~e.lab.map(lambda s: bool(NOISE.match(s)))]
    out = dict(onset_s=None, offset_s=None, first_change_s=None, clinical_onset_s=None, sz_event_s=None,
               onset_label=None, offset_label=None, onset_candidates="", offset_candidates="", notes="")
    seizure_like = keep[keep.lab.map(lambda s: bool(SEIZURE_LIKE.search(s)))]
    if pref in ("umf", "ummc"):
        on_l, off_l = ("eeg sz start", "eeg sz end") if pref == "umf" else ("sz onset", "sz offset")
        on, off = keep[keep.lab.str.lower() == on_l], keep[keep.lab.str.lower() == off_l]
        out["onset_candidates"], out["offset_candidates"] = fmt(on), fmt(off)
        if len(on) == 1 and len(off) == 1 and on.t.iloc[0] < off.t.iloc[0]:
            out.update(onset_s=on.t.iloc[0], offset_s=off.t.iloc[0], onset_label=on.lab.iloc[0],
                       offset_label=off.lab.iloc[0], status="auto_clean")
        else:
            out["status"] = "review" if len(seizure_like) else "no_marker"
    elif pref == "pt":
        on = keep[keep.lab.map(lambda s: bool(PT_ONSET.search(s)) and "clinical" not in s.lower() and not s.startswith("?"))]
        off = keep[keep.lab.map(lambda s: bool(PT_OFFSET.match(s)))]
        fc = keep[keep.lab.str.lower().str.startswith("1st change")]
        cl = keep[keep.lab.str.lower().str.contains("clinical onset")]
        out["onset_candidates"], out["offset_candidates"] = fmt(on), fmt(off)
        out["first_change_s"] = fc.t.iloc[0] if len(fc) else None
        out["clinical_onset_s"] = cl.t.iloc[0] if len(cl) else None
        if not len(seizure_like):
            out["status"] = "no_marker"
        elif len(on) == 1 and len(off) == 1 and on.t.iloc[0] < off.t.iloc[0]:
            out.update(onset_s=on.t.iloc[0], offset_s=off.t.iloc[0], onset_label=on.lab.iloc[0],
                       offset_label=off.lab.iloc[0], status="auto_single")
        else:
            out["status"] = "review"
    elif pref == "jh":
        sz = keep[keep.lab.str.upper().str.startswith("SZ EVENT")]
        out["sz_event_s"] = sz.t.iloc[0] if len(sz) else None
        out["onset_candidates"] = fmt(keep[keep.lab.map(lambda s: bool(JH_ONSET.search(s)))])
        out["offset_candidates"] = fmt(keep[keep.lab.map(lambda s: bool(JH_OFFSET.search(s)))])
        out["status"] = "review"
        out["notes"] = "free text: curate onset/offset by hand; SZ EVENT meaning not assumed"
    else:
        out["status"] = "review"
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bids", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--min-baseline", type=float, default=30.0)
    a = ap.parse_args(argv)
    rows = []
    for f in sorted(glob.glob(str(a.bids / "sub-*" / "ses-*" / "ieeg" / "*_events.tsv"))):
        stem = os.path.basename(f)[: -len("_events.tsv")]
        sub = stem.split("_")[0]
        pref = prefix(sub)
        sf = json.load(open(f.replace("_events.tsv", "_ieeg.json")))["SamplingFrequency"]
        r = dict(subject=sub, run=stem, center_prefix=pref, sfreq_json=round(float(sf), 4))
        r.update(draft_run(read_events(f), pref))
        r["baseline_ok"] = (None if r["onset_s"] is None else bool(r["onset_s"] >= a.min_baseline))
        rows.append(r)
    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, sep="\t", index=False)
    print(df.groupby(["center_prefix", "status"]).size().unstack(fill_value=0).to_string())
    print(f"wrote {a.out} ({len(df)} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
