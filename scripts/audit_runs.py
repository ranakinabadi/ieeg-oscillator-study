#!/usr/bin/env python3
"""Per-run recording audit for a downloaded BIDS-iEEG tree (BrainVision .vhdr/.eeg).

For every *_ieeg.vhdr it reads NumberOfChannels, BinaryFormat, DataOrientation and the .eeg file size, and computes
n_samples = size / (n_channels * bytes_per_sample) and duration = n_samples / SamplingFrequency(json).
Consistency checks (reported, never silently fixed):
  * size divisible by n_channels*bytes  (confirms the binary format assumption)
  * header channel count == rows in *_channels.tsv
  * last event time <= duration
  * header-derived rate vs JSON rate (the header stores an integer-microsecond interval)
Output: runs_audit.tsv plus a printed summary.
"""
from __future__ import annotations
import argparse, glob, json, os, re, sys
from pathlib import Path
import pandas as pd

BYTES = {"IEEE_FLOAT_32": 4, "INT_16": 2, "INT_32": 4}

def kv(text, key):
    m = re.search(rf"^{key}\s*=\s*(.+?)\s*$", text, re.M)
    return m.group(1) if m else None

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    files = sorted(glob.glob(str(a.root / "sub-*" / "ses-*" / "ieeg" / "*_ieeg.vhdr")))
    if not files:
        print("No .vhdr files found under --root", file=sys.stderr); return 2
    rows = []
    for vf in files:
        stem = vf[: -len("_ieeg.vhdr")]
        txt = Path(vf).read_text(errors="replace")
        r = dict(run=os.path.basename(stem), subject=os.path.basename(stem).split("_")[0])
        nch = int(kv(txt, "NumberOfChannels") or -1); fmt = kv(txt, "BinaryFormat"); ori = kv(txt, "DataOrientation")
        r.update(nch_header=nch, binary_format=fmt, orientation=ori, data_format=kv(txt, "DataFormat"))
        interval = kv(txt, "SamplingInterval"); r["sfreq_header"] = round(1e6 / float(interval), 4) if interval else None
        eeg = Path(stem + "_ieeg.eeg"); r["eeg_bytes"] = eeg.stat().st_size if eeg.exists() else None
        r["sfreq_json"] = float(json.load(open(stem + "_ieeg.json"))["SamplingFrequency"])
        r["nch_channels_tsv"] = len(pd.read_csv(stem + "_channels.tsv", sep="\t", dtype=str, keep_default_na=False))
        bps = BYTES.get(fmt)
        if r["eeg_bytes"] and bps and nch > 0:
            n = r["eeg_bytes"] / (nch * bps)
            r["n_samples"] = n; r["size_divisible"] = float(n).is_integer(); r["duration_s"] = round(n / r["sfreq_json"], 3)
        else:
            r.update(n_samples=None, size_divisible=None, duration_s=None)
        ev = pd.read_csv(stem + "_events.tsv", sep="\t", dtype=str, keep_default_na=False)
        t = pd.to_numeric(ev["onset"], errors="coerce").dropna()
        r["last_event_s"] = float(t.max()) if len(t) else None
        r["event_after_end"] = (None if r["duration_s"] is None or r["last_event_s"] is None else bool(r["last_event_s"] > r["duration_s"]))
        r["nch_matches_tsv"] = nch == r["nch_channels_tsv"]
        r["header_rate_off_pct"] = round(100 * (r["sfreq_header"] / r["sfreq_json"] - 1), 3) if r["sfreq_header"] else None
        rows.append(r)
    df = pd.DataFrame(rows); a.out.parent.mkdir(parents=True, exist_ok=True); df.to_csv(a.out, sep="\t", index=False)
    print("runs:", len(df)); print("binary formats:", df.binary_format.value_counts(dropna=False).to_dict())
    print("orientations:", df.orientation.value_counts(dropna=False).to_dict())
    print("size NOT divisible by channels*bytes:", int((df.size_divisible == False).sum()))
    print("header channel count != channels.tsv rows:", int((~df.nch_matches_tsv).sum()))
    print("runs with last event after computed end:", int((df.event_after_end == True).sum()))
    print(f"header-vs-json rate difference in percent: min {df.header_rate_off_pct.min():.3f}, max {df.header_rate_off_pct.max():.3f}")
    pref = df.subject.str.extract(r"sub-([a-z]+)")[0]
    print("duration (s) by center prefix:"); print(df.groupby(pref).duration_s.describe().round(0)[["count", "min", "50%", "max"]].to_string())
    print(f"wrote {a.out}"); return 0

if __name__ == "__main__":
    sys.exit(main())
