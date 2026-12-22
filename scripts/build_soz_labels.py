#!/usr/bin/env python3
"""Build per-channel SOZ labels for the PUBLIC patients of OpenNeuro ds003029 v1.0.7.

Inputs
  --xlsx  sourcedata/clinical_data_summary.xlsx   (CC0; expected MD5 7a10f68269e40d5cbde6bfeb0add603e)
  --bids  a v1.0.7 tree containing participants.tsv and sub-*/ses-*/ieeg/*_channels.tsv
          (a shallow `git clone --branch 1.0.7 https://github.com/OpenNeuroDatasets/ds003029` is enough;
           signal files are not needed)

Outputs (in --out)
  soz_labels.tsv   one row per (subject, channel name): soz, soz_bad_in_every_run, n_runs_present
  soz_qc.json      counts, unmatched / unparsed tokens, excluded channels

Rules (fixed here so they are decided BEFORE looking at any result):
  R1  Sheet IDs map to BIDS subjects by (lower-case letter prefix, integer): 'ummc_001' -> sub-ummc001,
      'pt1' -> sub-pt01. The mapping must be one-to-one or the script aborts.
  R2  Tokens are split on ; : , and whitespace. A token is LETTERS+NUMBER or LETTERS+NUMBER-NUMBER
      (inclusive range). Matching is case-insensitive. Anything else is REPORTED as unparsed, never dropped.
  R3  Only channels of type ECOG or SEEG are labelled. Channels literally named 'N/A' are excluded and
      reported (pandas would silently turn them into NaN; we read with keep_default_na=False).
  R4  A SOZ token that matches no channel of that patient is reported, never invented or fuzzily matched.
  R5  A patient with an empty soz_contacts cell gets NO labels (SOZ unknown), not 'all non-SOZ'.
  R6  Range expansion assumes contiguous numbering within a contact group (an assumption, see README).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

EXPECTED_MD5 = "7a10f68269e40d5cbde6bfeb0add603e"
PUBLIC_CENTERS = {"nih", "ummc", "jhh", "umf"}
TOKEN = re.compile(r"^([A-Za-z]+)(\d+)(?:-(\d+))?$")


def norm_id(s: str):
    m = re.match(r"^([a-z]+?)_?0*(\d+)$", str(s).lower().replace("sub-", ""))
    return (m.group(1), int(m.group(2))) if m else None


def parse_contacts(cell):
    """-> (set of UPPER-CASE names or None if cell empty, list of unparsed tokens)"""
    if pd.isna(cell):
        return None, []
    names, bad = set(), []
    for t in (t for t in re.split(r"[;:,\s]+", str(cell).strip()) if t):
        m = TOKEN.match(t)
        if not m:
            bad.append(t)
            continue
        pre, a, b = m.group(1).upper(), int(m.group(2)), m.group(3)
        if b is None:
            names.add(f"{pre}{a}")
        elif int(b) >= a:
            names.update(f"{pre}{i}" for i in range(a, int(b) + 1))
        else:
            bad.append(t)
    return names, bad


def read_channels(path):
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xlsx", required=True, type=Path)
    ap.add_argument("--bids", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)

    md5 = hashlib.md5(a.xlsx.read_bytes()).hexdigest()
    qc = {"xlsx_md5": md5, "xlsx_md5_matches_v1.0.7": md5 == EXPECTED_MD5}
    if md5 != EXPECTED_MD5:
        print(f"WARNING: xlsx MD5 {md5} != v1.0.7 expected {EXPECTED_MD5}", file=sys.stderr)

    sheet = pd.read_excel(a.xlsx)
    pub = sheet[sheet.clinical_center.isin(PUBLIC_CENTERS)].copy()
    bids_dirs = sorted(Path(p).name for p in glob.glob(str(a.bids / "sub-*")))
    inv = {}
    for b in bids_dirs:
        inv.setdefault(norm_id(b), []).append(b)
    pub["bids"] = pub.dataset_id.map(lambda s: inv.get(norm_id(s), [None])[0])
    unmapped = pub[pub.bids.isna()].dataset_id.tolist()
    extra = [b for b in bids_dirs if norm_id(b) not in set(pub.dataset_id.map(norm_id))]
    dup = pub.bids.dropna().duplicated().any() or any(len(v) > 1 for v in inv.values())
    if unmapped or extra or dup:
        print(f"ID MAPPING NOT ONE-TO-ONE: unmapped sheet ids={unmapped}, bids dirs without sheet row={extra}, dup={dup}",
              file=sys.stderr)
        return 2
    qc["n_public_patients"] = len(pub)

    rows, per_patient = [], {}
    for _, r in pub.iterrows():
        files = sorted(glob.glob(str(a.bids / r.bids / "ses-*" / "ieeg" / "*_channels.tsv")))
        ch = pd.concat([read_channels(f).assign(run=os.path.basename(f)) for f in files])
        ch["nm"] = ch.name.str.upper().str.strip()
        n_na = int((ch.nm == "N/A").sum())
        brain = ch[ch.type.isin(["ECOG", "SEEG"]) & (ch.nm != "N/A")]
        n_runs = brain.run.nunique()
        soz, unparsed = parse_contacts(r.soz_contacts)
        entry = {"outcome": r.outcome, "center": r.clinical_center, "n_runs": n_runs,
                 "n_channels_excluded_named_NA": n_na, "soz_tokens_unparsed": unparsed}
        good_runs = {run: set(g[g.status == "good"].nm) for run, g in brain.groupby("run")}
        for nm, g in brain.groupby("nm"):
            row = {"subject": r.bids, "channel": nm, "n_runs_present": g.run.nunique(), "n_runs_total": n_runs}
            if soz is None:
                row.update(soz=pd.NA, soz_bad_in_every_run=pd.NA)
            else:
                row.update(soz=int(nm in soz),
                           soz_bad_in_every_run=int(nm in soz and all(nm not in good_runs[run] for run in g.run)))
            rows.append(row)
        if soz is None:
            entry["soz_status"] = "UNKNOWN (empty cell): no labels written"
        else:
            names = set(brain.nm)
            entry.update(soz_listed=len(soz), soz_matched=len(soz & names), soz_unmatched=sorted(soz - names))
        per_patient[r.bids] = entry

    out = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out / "soz_labels.tsv", sep="\t", index=False)
    lab = out.dropna(subset=["soz"])
    qc.update(
        n_patients_with_labels=int(lab.subject.nunique()),
        n_channel_rows_labelled=len(lab),
        n_soz_channels=int(lab.soz.astype(int).sum()),
        n_soz_bad_in_every_run=int(lab.soz_bad_in_every_run.astype(int).sum()),
        per_patient=per_patient,
    )
    (a.out / "soz_qc.json").write_text(json.dumps(qc, indent=2, default=str))
    print(f"labels for {qc['n_patients_with_labels']}/{qc['n_public_patients']} patients; "
          f"{qc['n_soz_channels']} SOZ channels of {qc['n_channel_rows_labelled']}; "
          f"{qc['n_soz_bad_in_every_run']} SOZ channels flagged bad in every run; wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
