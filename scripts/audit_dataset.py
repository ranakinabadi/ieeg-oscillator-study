#!/usr/bin/env python3
"""Metadata-only audit of a BIDS-iEEG dataset (written for OpenNeuro ds003029 v1.0.7).

Purpose
-------
Produce a "data card" BEFORE any modelling, so that design decisions (label rules,
bipolar pairing, baseline segment, patient subset) rest on what is actually in the files.

It reads ONLY small sidecar files (participants.tsv, *_channels.tsv, *_events.tsv,
*_ieeg.json, *.vhdr). It never loads signal data (*.eeg), so it can run on a
metadata-only download.

Design rules
------------
* Assumes no column names or ID conventions beyond BIDS itself. It REPORTS what it finds.
* Never guesses a subject's center: it reports ID prefixes; map prefixes to centers yourself
  from participants.tsv / the paper, then record the mapping in configs/data.yaml.
* Missing or malformed files are logged as warnings and counted, never silently skipped.

Usage
-----
    python scripts/audit_dataset.py --root /path/to/ds003029_meta --out audit_out

Outputs (in --out): data_card.json, data_card.md, warnings.txt
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

MAX_UNIQUE_FOR_VALUE_REPORT = 30  # report value counts only for low-cardinality text columns
CHANNEL_NAME_RE = re.compile(r"^([A-Za-z][A-Za-z'\-_]*?)[\s_]*(\d+)$")  # e.g. "A1", "LA12", "RPH 3"

# Candidate patterns for seizure markers. These are STARTING POINTS for review, not truth:
# the audit prints which event strings match which pattern and which match none.
SEIZURE_PATTERNS = {
    "eeg_onset": re.compile(r"(eeg|electrographic).*(onset|start)|\bsz\s*on", re.I),
    "clinical_onset": re.compile(r"clinical.*(onset|start)", re.I),
    "offset": re.compile(r"(offset|end|\boff\b)", re.I),
    "onset_generic": re.compile(r"(onset|seizure|\bsz\b|ictal)", re.I),
    "spect_marker": re.compile(r"(mark(er)?\s*(on|off)|spect)", re.I),
}

warnings: list[str] = []


def warn(msg: str) -> None:
    warnings.append(msg)


def read_tsv(path: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path, sep="\t", na_values=["n/a", "N/A", ""], dtype=str, keep_default_na=True)
    except Exception as exc:  # noqa: BLE001 - we want to log any parse failure
        warn(f"Could not read {path}: {exc!r}")
        return None


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except Exception as exc:  # noqa: BLE001
        warn(f"Could not read {path}: {exc!r}")
        return None


def parse_vhdr_sampling_rate(path: Path) -> float | None:
    """BrainVision header: SamplingInterval is in microseconds."""
    try:
        text = path.read_text(errors="replace")
    except Exception as exc:  # noqa: BLE001
        warn(f"Could not read {path}: {exc!r}")
        return None
    m = re.search(r"SamplingInterval\s*=\s*([0-9.]+)", text)
    if not m:
        warn(f"No SamplingInterval in {path}")
        return None
    return 1e6 / float(m.group(1))


def subject_prefix(sub: str) -> str:
    m = re.match(r"^sub-([A-Za-z]+)", sub)
    return m.group(1) if m else "UNPARSED"


def parse_bids_entities(name: str) -> dict:
    return dict(p.split("-", 1) for p in name.split("_") if "-" in p)


def summarize_text_columns(df: pd.DataFrame) -> dict:
    out = {}
    for col in df.columns:
        vals = df[col].dropna()
        nun = vals.nunique()
        if nun == 0:
            out[col] = {"n_unique": 0}
        elif nun <= MAX_UNIQUE_FOR_VALUE_REPORT:
            out[col] = {"n_unique": int(nun), "values": vals.value_counts().head(MAX_UNIQUE_FOR_VALUE_REPORT).to_dict()}
        else:
            out[col] = {"n_unique": int(nun), "examples": vals.drop_duplicates().head(5).tolist()}
    return out


def audit(root: Path) -> dict:
    card: dict = {"root": str(root)}

    desc = root / "dataset_description.json"
    if desc.exists():
        d = read_json(desc) or {}
        card["dataset"] = {k: d.get(k) for k in ("Name", "BIDSVersion", "License", "DatasetDOI")}
    else:
        warn("dataset_description.json missing")

    # --- participants ---
    ptsv = root / "participants.tsv"
    if ptsv.exists():
        p = read_tsv(ptsv)
        if p is not None:
            card["participants"] = {
                "n_rows": len(p),
                "columns": list(p.columns),
                "column_summaries": summarize_text_columns(p),
            }
    else:
        warn("participants.tsv missing")

    # --- subjects / sessions / runs ---
    sub_dirs = sorted(d for d in root.glob("sub-*") if d.is_dir())
    card["n_subject_dirs"] = len(sub_dirs)
    prefix_counts = Counter(subject_prefix(d.name) for d in sub_dirs)
    card["subject_id_prefix_counts"] = dict(prefix_counts)

    sessions_per_sub: dict[str, int] = {}
    session_labels: Counter = Counter()
    task_labels: Counter = Counter()
    runs_per_sub_task: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    sampling_rates: Counter = Counter()
    sampling_by_prefix: dict[str, Counter] = defaultdict(Counter)
    ieeg_json_keys: Counter = Counter()
    reference_values: Counter = Counter()
    n_channels_by_prefix: dict[str, list[int]] = defaultdict(list)
    channel_columns: Counter = Counter()
    channel_col_values: dict[str, Counter] = defaultdict(Counter)
    name_parse_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"channels": 0, "parsed": 0})
    event_columns: Counter = Counter()
    event_strings: dict[str, Counter] = defaultdict(Counter)  # prefix -> counter of event label strings
    n_event_files = n_channel_files = n_ieeg_json = n_vhdr = 0
    n_runs_total = 0
    events_per_run_zero = 0

    for sdir in sub_dirs:
        pref = subject_prefix(sdir.name)
        ses_dirs = sorted(d for d in sdir.glob("ses-*") if d.is_dir())
        if ses_dirs:
            sessions_per_sub[sdir.name] = len(ses_dirs)
            for s in ses_dirs:
                session_labels[s.name] += 1
            ieeg_dirs = [s / "ieeg" for s in ses_dirs]
        else:
            sessions_per_sub[sdir.name] = 0
            ieeg_dirs = [sdir / "ieeg"]

        for idir in ieeg_dirs:
            if not idir.is_dir():
                warn(f"No ieeg/ directory: {idir}")
                continue

            for jf in sorted(idir.glob("*_ieeg.json")):
                n_ieeg_json += 1
                ent = parse_bids_entities(jf.stem)
                task = ent.get("task", "NA")
                task_labels[task] += 1
                runs_per_sub_task[sdir.name][task] += 1
                n_runs_total += 1
                j = read_json(jf)
                if j:
                    ieeg_json_keys.update(j.keys())
                    sf = j.get("SamplingFrequency")
                    if sf is not None:
                        sampling_rates[str(sf)] += 1
                        sampling_by_prefix[pref][str(sf)] += 1
                    ref = j.get("iEEGReference")
                    if ref is not None:
                        reference_values[str(ref)] += 1

            for vf in sorted(idir.glob("*.vhdr")):
                n_vhdr += 1
                sf = parse_vhdr_sampling_rate(vf)
                if sf is not None:
                    sampling_by_prefix[pref][f"vhdr:{round(sf, 3)}"] += 1

            for cf in sorted(idir.glob("*_channels.tsv")):
                n_channel_files += 1
                c = read_tsv(cf)
                if c is None:
                    continue
                channel_columns.update(c.columns)
                n_channels_by_prefix[pref].append(len(c))
                for col in c.columns:
                    if col in ("name",):
                        continue
                    vals = c[col].dropna()
                    if 0 < vals.nunique() <= MAX_UNIQUE_FOR_VALUE_REPORT:
                        channel_col_values[col].update(vals.tolist())
                if "name" in c.columns:
                    for nm in c["name"].dropna():
                        name_parse_stats[pref]["channels"] += 1
                        if CHANNEL_NAME_RE.match(str(nm).strip()):
                            name_parse_stats[pref]["parsed"] += 1
                else:
                    warn(f"No 'name' column in {cf}")

            for ef in sorted(idir.glob("*_events.tsv")):
                n_event_files += 1
                e = read_tsv(ef)
                if e is None:
                    continue
                event_columns.update(e.columns)
                if len(e) == 0:
                    events_per_run_zero += 1
                label_cols = [c for c in e.columns if c in ("trial_type", "description", "value", "event", "label")]
                if not label_cols:
                    warn(f"No recognised label column in {ef} (columns: {list(e.columns)})")
                for lc in label_cols:
                    event_strings[pref].update(e[lc].dropna().astype(str).str.strip().tolist())

    card["sessions"] = {
        "sessions_per_subject_distribution": dict(Counter(sessions_per_sub.values())),
        "session_label_counts": dict(session_labels.most_common(50)),
    }
    card["tasks"] = {"task_label_counts": dict(task_labels), "n_ieeg_json_runs": n_runs_total}
    card["runs_per_subject_distribution"] = dict(Counter(sum(v.values()) for v in runs_per_sub_task.values()))
    card["file_counts"] = {
        "ieeg_json": n_ieeg_json, "channels_tsv": n_channel_files,
        "events_tsv": n_event_files, "vhdr": n_vhdr, "events_files_with_zero_rows": events_per_run_zero,
    }
    card["sampling_frequency"] = {
        "overall": dict(sampling_rates),
        "by_subject_prefix": {k: dict(v) for k, v in sampling_by_prefix.items()},
    }
    card["ieeg_json_keys_present"] = dict(ieeg_json_keys)
    card["ieeg_reference_values"] = dict(reference_values)
    card["channels"] = {
        "columns_present": dict(channel_columns),
        "low_cardinality_column_values": {k: dict(v) for k, v in channel_col_values.items()},
        "n_channels_per_run_by_prefix": {
            k: {"min": min(v), "max": max(v), "n_files": len(v)} for k, v in n_channels_by_prefix.items() if v
        },
        "name_parse_rate_by_prefix": {
            k: {**v, "rate": round(v["parsed"] / v["channels"], 4) if v["channels"] else None}
            for k, v in name_parse_stats.items()
        },
    }
    card["events"] = {"columns_present": dict(event_columns)}

    # --- seizure-marker pattern audit ---
    marker_report: dict = {}
    for pref, counter in event_strings.items():
        matched: dict[str, dict[str, int]] = defaultdict(dict)
        unmatched: dict[str, int] = {}
        for s, n in counter.items():
            hit = False
            for name, rx in SEIZURE_PATTERNS.items():
                if rx.search(s):
                    matched[name][s] = n
                    hit = True
            if not hit:
                unmatched[s] = n
        marker_report[pref] = {
            "n_distinct_strings": len(counter),
            "matched_by_pattern": {k: dict(sorted(v.items(), key=lambda kv: -kv[1])[:25]) for k, v in matched.items()},
            "unmatched_top": dict(sorted(unmatched.items(), key=lambda kv: -kv[1])[:25]),
        }
    card["seizure_marker_audit"] = marker_report
    return card


def render_markdown(card: dict) -> str:
    L = ["# Data card (auto-generated by scripts/audit_dataset.py)", ""]
    ds = card.get("dataset", {})
    L += [f"- Name: {ds.get('Name')}  | BIDS: {ds.get('BIDSVersion')}  | License: {ds.get('License')}",
          f"- DOI: {ds.get('DatasetDOI')}",
          f"- Subject directories: {card['n_subject_dirs']}",
          f"- Subject ID prefixes (map to centers manually): {card['subject_id_prefix_counts']}", ""]
    L += ["## Sessions / tasks / runs",
          f"- Sessions per subject (n_sessions: n_subjects): {card['sessions']['sessions_per_subject_distribution']}",
          f"- Session labels: {card['sessions']['session_label_counts']}",
          f"- Task labels: {card['tasks']['task_label_counts']}",
          f"- Runs per subject (n_runs: n_subjects): {card['runs_per_subject_distribution']}", ""]
    L += ["## Files", f"- {card['file_counts']}", ""]
    L += ["## Sampling frequency", f"- Overall: {card['sampling_frequency']['overall']}"]
    for k, v in card["sampling_frequency"]["by_subject_prefix"].items():
        L.append(f"  - {k}: {v}")
    L += ["", f"- iEEGReference values: {card['ieeg_reference_values']}", ""]
    ch = card["channels"]
    L += ["## Channels", f"- Columns: {ch['columns_present']}"]
    for col, vals in ch["low_cardinality_column_values"].items():
        L.append(f"  - `{col}` values: {vals}")
    L += ["- Channels per run by prefix:"] + [f"  - {k}: {v}" for k, v in ch["n_channels_per_run_by_prefix"].items()]
    L += ["- Channel-name parse rate (needed for bipolar pairing):"] + [f"  - {k}: {v}" for k, v in ch["name_parse_rate_by_prefix"].items()]
    L += ["", "## Events", f"- Columns: {card['events']['columns_present']}", "", "## Seizure-marker audit (REVIEW BY HAND)"]
    for pref, r in card["seizure_marker_audit"].items():
        L += [f"### prefix `{pref}` ({r['n_distinct_strings']} distinct strings)"]
        for pat, d in r["matched_by_pattern"].items():
            L.append(f"- matched `{pat}`: {d}")
        L.append(f"- UNMATCHED: {r['unmatched_top']}")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path, help="BIDS root (metadata-only download is fine)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    if not args.root.is_dir():
        print(f"Root not found: {args.root}", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    card = audit(args.root)
    (args.out / "data_card.json").write_text(json.dumps(card, indent=2, default=str))
    (args.out / "data_card.md").write_text(render_markdown(card))
    (args.out / "warnings.txt").write_text("\n".join(warnings) + ("\n" if warnings else ""))
    print(f"Wrote data_card.json / data_card.md / warnings.txt to {args.out} ({len(warnings)} warnings)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
