#!/usr/bin/env python3
"""Extract per-channel baseline features (analysis A) from ds003029 BrainVision recordings.

Pipeline per run (all parameters are CLI arguments and are saved to params.json):
  1. Window: [max(baseline_start, end - max_len), end], end = ref_s - guard  (ref_s from seizure_times_curated.tsv:
     the earliest trusted onset, or the JHH 'SZ EVENT' time). Runs whose window is shorter than min_len are skipped
     and reported, never silently dropped.
  2. Read ONLY that segment (+ padding) from the .eeg (float32, multiplexed) with a memory map. Channel names are
     parsed from the .vhdr and must equal channels.tsv order; otherwise the run is skipped and reported.
     The sampling rate comes from *_ieeg.json (the .vhdr interval is truncated to whole microseconds).
  3. Channels: type ECOG/SEEG, name not 'N/A', name = LETTERS+NUMBER (group = letters), then --channel-filter:
     signal_qc (PRE-DECLARED PRIMARY, label-blind: drops zero-variance channels and channels whose log10 variance is more
     than max(--qc-z robust SDs, --qc-min-dev) from the recording median), status_good (the dataset's own flags, which come from the clinical
     sheet's bad_contacts and are strongly asymmetric with SOZ status: sensitivity analysis only) or all.
  4. Reference scheme: raw (as recorded; PRE-DECLARED PRIMARY) | car_group (subtract the mean of good channels of the
     same group; groups with fewer than --min-car-group channels are excluded) | car_global. The CAR variants are
     sensitivity analyses: in a toy check, group-mean CAR spreads a focal source into the quiet channels of its group
     (focal/quiet relative-alpha ratio 4.6x raw -> 1.6x CAR) and makes the group rank-deficient.
  5. Resample to --fs (rational approximation of fs/fs_json), 60 Hz notch (--notch 0 disables).
  6. Features per channel: log10 band power and relative power (Welch, 2 s Hann, 50% overlap), line length (1-80 Hz),
     and, within each electrode group: PLV node strength, epoch-wBPLI node strength (standard form) and, only for groups
     of at most --max-group-coupling channels, the Kuramoto-regression coupling node strength (exploratory; see
     kuramoto_validation.py for its simulated validation and limits).
Outputs: features.tsv.gz (one row per run x channel), run_qc.tsv (one row per run), params.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import re
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.integrate import trapezoid
from scipy.signal import butter, hilbert, iirnotch, resample_poly, sosfiltfilt, tf2sos, welch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kuramoto_validation as kv  # noqa: E402  (estimate_K reused; validated on simulated data only)

BANDS = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0), "gamma": (30.0, 80.0)}
NAME_RE = re.compile(r"^([A-Z]+)(\d+)$")


# ----------------------------------------------------------------------------- reading
def parse_vhdr(path: Path) -> dict:
    txt = path.read_text(errors="replace")
    def kv_(key):
        m = re.search(rf"^{key}\s*=\s*(.+?)\s*$", txt, re.M); return m.group(1) if m else None
    chans = []
    for m in re.finditer(r"^Ch(\d+)=([^,\r\n]*),([^,\r\n]*),([^,\r\n]*),?([^,\r\n]*)", txt, re.M):
        name = m.group(2).replace("\\1", ",").strip()
        try: res = float(m.group(4)) if m.group(4) else 1.0
        except ValueError: res = 1.0
        chans.append((int(m.group(1)), name, res))
    chans.sort()
    return dict(n=int(kv_("NumberOfChannels")), fmt=kv_("BinaryFormat"), orient=kv_("DataOrientation"),
                names=[c[1] for c in chans], res=np.array([c[2] for c in chans], dtype=float))


def read_segment(eeg: Path, nch: int, start: int, stop: int) -> np.ndarray:
    mm = np.memmap(eeg, dtype="<f4", mode="r")
    n_samples = mm.size // nch
    mm = mm[: n_samples * nch].reshape(n_samples, nch)
    start, stop = max(0, start), min(n_samples, stop)
    return np.asarray(mm[start:stop], dtype=np.float64)


# ----------------------------------------------------------------------------- signal helpers
def resample_to(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    fr = Fraction(fs_out / fs_in).limit_denominator(3000)
    return resample_poly(x, fr.numerator, fr.denominator, axis=0)


def notch(x, fs, f0=60.0, q=30.0):
    b, a = iirnotch(f0, q, fs=fs); return sosfiltfilt(tf2sos(b, a), x, axis=0)


def bandpass(x, fs, lo, hi, order=4):
    return sosfiltfilt(butter(order, [lo, hi], btype="band", fs=fs, output="sos"), x, axis=0)


def apply_reference(x: np.ndarray, groups: np.ndarray, scheme: str, min_car_group: int):
    """returns (x_referenced, keep_mask). Under car_group, channels in groups smaller than min_car_group are dropped."""
    keep = np.ones(x.shape[1], dtype=bool)
    if scheme == "raw":
        return x, keep
    if scheme == "car_global":
        return x - x.mean(axis=1, keepdims=True), keep
    if scheme == "car_group":
        y = x.copy()
        for g in np.unique(groups):
            idx = np.where(groups == g)[0]
            if len(idx) < min_car_group: keep[idx] = False; continue
            y[:, idx] = x[:, idx] - x[:, idx].mean(axis=1, keepdims=True)
        return y, keep
    raise ValueError(scheme)


def plv_matrix(z: np.ndarray) -> np.ndarray:
    u = np.exp(1j * np.angle(z)); P = np.abs(u.conj().T @ u) / u.shape[0]; np.fill_diagonal(P, 0.0); return P


def wpli_matrix(x: np.ndarray, fs: float, band, epoch_s=1.0) -> np.ndarray:
    """standard epoch-based wPLI, vectorised: per frequency bin |sum_e Im S| / sum_e |Im S|, averaged over the band."""
    m = int(epoch_s * fs); ne = x.shape[0] // m
    if ne < 2: return np.full((x.shape[1],) * 2, np.nan)
    ep = x[: ne * m].reshape(ne, m, -1) * np.hanning(m)[None, :, None]
    F = np.fft.rfft(ep, axis=1); f = np.fft.rfftfreq(m, 1.0 / fs); sel = np.where((f >= band[0]) & (f <= band[1]))[0]
    n = x.shape[1]; acc = np.zeros((n, n))
    for b in sel:
        S = F[:, b, :, None] * np.conj(F[:, b, None, :]); im = S.imag
        den = np.abs(im).sum(0); num = np.abs(im.sum(0))
        acc += np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
    W = acc / max(len(sel), 1); np.fill_diagonal(W, 0.0); return W


def node_mean(M: np.ndarray) -> np.ndarray:
    n = M.shape[0]; return M.sum(1) / max(n - 1, 1)


def line_stats(x, fs, f0=60.0):
    """per-channel line-noise statistics: ratio of power in f0+-1 Hz to the mean of flanking bands (about 1 if no line
    noise), fraction of 1-80 Hz power inside f0+-1 Hz, and the flank power itself (to check notch collateral damage)."""
    f, p = welch(x, fs=fs, nperseg=int(2 * fs), noverlap=int(fs), axis=0)
    c = p[(f >= f0 - 1) & (f <= f0 + 1)].mean(0)
    fl = 0.5 * (p[(f >= f0 - 8) & (f <= f0 - 4)].mean(0) + p[(f >= f0 + 4) & (f <= f0 + 8)].mean(0))
    tot = trapezoid(p[(f >= 1) & (f <= 80)], f[(f >= 1) & (f <= 80)], axis=0)
    return c / fl, (c * 2.0) / tot, fl


# ----------------------------------------------------------------------------- per-run processing
def process_run(row, args, labels):
    root = Path(args.root); stem = row.run; sub = row.subject
    d = root / sub / "ses-presurgery" / "ieeg"; base = str(d / stem)
    qc = dict(run=stem, subject=sub)
    end = float(row.ref_s) - args.guard
    start = max(args.baseline_start, end - args.max_len)
    qc.update(window_start_s=round(start, 3), window_end_s=round(end, 3))
    if end - start < args.min_len:
        qc["status"] = f"skipped: baseline window {end - start:.1f}s < min_len {args.min_len}s"; return qc, None, None
    hdr = parse_vhdr(Path(base + "_ieeg.vhdr"))
    ch = pd.read_csv(base + "_channels.tsv", sep="\t", dtype=str, keep_default_na=False)
    if hdr["fmt"] != "IEEE_FLOAT_32" or hdr["orient"] != "MULTIPLEXED" or hdr["n"] != len(ch):
        qc["status"] = f"skipped: unexpected header (fmt={hdr['fmt']}, orient={hdr['orient']}, n={hdr['n']} vs {len(ch)} channels.tsv rows)"; return qc, None, None
    if [n.upper() for n in hdr["names"]] != [n.upper().strip() for n in ch.name]:
        qc["status"] = "skipped: channel names in .vhdr differ from channels.tsv (order or spelling)"; return qc, None, None
    fs_json = float(json.load(open(base + "_ieeg.json"))["SamplingFrequency"]); qc["sfreq_json"] = round(fs_json, 4)
    qc["resolution_all_1"] = bool(np.allclose(hdr["res"], 1.0))

    names = ch.name.str.upper().str.strip().values
    ok = ch.type.isin(["ECOG", "SEEG"]).values & (names != "N/A")
    if args.channel_filter == "status_good": ok &= (ch.status.values == "good")
    parsed = [NAME_RE.match(n) for n in names]; ok &= np.array([m is not None for m in parsed])
    idx = np.where(ok)[0]
    if len(idx) < 4:
        qc["status"] = "skipped: fewer than 4 usable channels"; return qc, None, None
    groups_all = np.array([parsed[i].group(1) if parsed[i] else "" for i in range(len(names))])

    pad = int(args.pad_s * fs_json)
    s0, s1 = int(start * fs_json) - pad, int(end * fs_json) + pad
    seg = read_segment(Path(base + "_ieeg.eeg"), hdr["n"], s0, s1) * hdr["res"][None, :]
    lead = (int(start * fs_json) - max(0, s0))                      # samples before the window actually available
    if seg.shape[0] < (int(end * fs_json) - int(start * fs_json)) :
        qc["status"] = "skipped: file shorter than requested window"; return qc, None, None
    x = seg[:, idx]; groups = groups_all[idx]; chan = names[idx]; status_tsv = ch.status.values[idx]
    if not np.isfinite(x).all():
        qc["status"] = "skipped: non-finite samples in window"; return qc, None, None
    lab = labels.get(sub, {})
    v = x.var(axis=0); zero = v < 1e-24
    lv = np.log10(np.where(zero, np.nan, v)); med = np.nanmedian(lv); mad = 1.4826 * np.nanmedian(np.abs(lv - med))
    thr = max(args.qc_z * mad, args.qc_min_dev)           # the floor stops a near-zero MAD from flagging trivial differences
    excl = np.zeros(x.shape[1], dtype=bool)
    if args.channel_filter == "signal_qc":                # label-blind: uses the signal only
        excl = zero | ~np.isfinite(lv) | (np.abs(lv - med) > thr)
    soz_known = np.array([lab.get(c, np.nan) for c in chan], dtype=float)
    qc.update(n_qc_excluded=int(excl.sum()), n_qc_excluded_soz=int(np.nansum(soz_known[excl])) if len(lab) else None,
              n_qc_excluded_nonsoz=int((soz_known[excl] == 0).sum()) if len(lab) else None)   # diagnostics only, never used for selection
    cqc = pd.DataFrame({"subject": sub, "run": stem, "channel": chan, "group": groups, "status_tsv": status_tsv,
                        "soz": soz_known, "log10_var": lv, "excluded": excl, "filter": args.channel_filter})
    x, groups, chan, status_tsv = x[:, ~excl], groups[~excl], chan[~excl], status_tsv[~excl]
    if x.shape[1] < 4:
        qc["status"] = "skipped: fewer than 4 channels after channel screen"; return qc, None, None
    x, keep = apply_reference(x, groups, args.scheme, args.min_car_group)
    x, groups, chan, status_tsv = x[:, keep], groups[keep], chan[keep], status_tsv[keep]
    if x.shape[1] < 4:
        qc["status"] = "skipped: fewer than 4 channels after reference scheme"; return qc, None, None
    x = resample_to(x, fs_json, args.fs)
    f0 = args.notch if args.notch > 0 else 60.0
    r_pre, frac_pre, fl_pre = line_stats(x, args.fs, f0)
    if args.notch > 0: x = notch(x, args.fs, args.notch)
    a = int(round(lead / fs_json * args.fs)); b = a + int(round((end - start) * args.fs))
    x = x[a:b]                                                       # drop padding
    fs = args.fs
    zero_var = int((x.std(0) < 1e-12).sum())
    f, pxx = welch(x, fs=fs, nperseg=int(2 * fs), noverlap=int(fs), axis=0)
    def bp(lo, hi): s = (f >= lo) & (f <= hi); return trapezoid(pxx[s], f[s], axis=0)
    total = bp(1.0, 80.0)
    r_post, frac_post, fl_post = line_stats(x, fs, f0)
    feats = {"logpow_total": np.log10(total + 1e-30)}
    for k, (lo, hi) in BANDS.items():
        p = bp(lo, hi); feats[f"logpow_{k}"] = np.log10(p + 1e-30); feats[f"relpow_{k}"] = p / (total + 1e-30)
    feats["line_length"] = np.abs(np.diff(bandpass(x, fs, 1.0, 80.0), axis=0)).mean(0)
    for k in BANDS:
        for kind in ("plv", "wpli", "coupling"): feats[f"{kind}_{k}"] = np.full(x.shape[1], np.nan)
    trim = int(1.0 * fs)
    n_coupled = 0
    for g in np.unique(groups):
        gi = np.where(groups == g)[0]
        if len(gi) < 3: continue
        for k, (lo, hi) in BANDS.items():
            z = hilbert(bandpass(x[:, gi], fs, lo, hi), axis=0)[trim:-trim]
            feats[f"plv_{k}"][gi] = node_mean(plv_matrix(z))
            feats[f"wpli_{k}"][gi] = node_mean(wpli_matrix(x[trim:-trim, gi], fs, (lo, hi)))
            if len(gi) <= args.max_group_coupling and z.shape[0] / fs >= args.min_len - 2:
                Kh = kv.estimate_K(z, fs, args.ridge); A = np.abs(Kh)
                feats[f"coupling_{k}"][gi] = (A.sum(0) + A.sum(1)) / max(len(gi) - 1, 1); n_coupled += 1
    out = pd.DataFrame({"subject": sub, "run": stem, "group": groups, "channel": chan, "status_tsv": status_tsv,
                        "n_group": [int((groups == g).sum()) for g in groups],
                        "soz": [lab.get(c, np.nan) for c in chan], "scheme": args.scheme, "channel_filter": args.channel_filter,
                        "window_start_s": round(start, 3), "window_end_s": round(end, 3), **feats})
    qc.update(status="processed", n_channels=int(x.shape[1]), n_groups=int(len(np.unique(groups))),
              n_group_coupling_fits=n_coupled, zero_variance_channels=zero_var, line_noise_ratio_pre=round(float(np.median(r_pre)), 3), line_noise_ratio_post=round(float(np.median(r_post)), 3),
              line_power_frac_pre=round(float(np.median(frac_pre)), 6), flank_post_over_pre=round(float(np.median(fl_post / fl_pre)), 3),
              n_soz=int(np.nansum(out.soz.values)) if out.soz.notna().any() else None)
    return qc, out, cqc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--curated", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--prefix", nargs="*", default=[], help="subject ID prefixes to include, e.g. ummc (default: all)")
    ap.add_argument("--max-runs", type=int, default=0)
    ap.add_argument("--scheme", choices=["raw", "car_group", "car_global"], default="raw")
    ap.add_argument("--channel-filter", choices=["signal_qc", "status_good", "all"], default="signal_qc")
    ap.add_argument("--qc-z", type=float, default=3.5)
    ap.add_argument("--line-frac-max", type=float, default=0.10, help="advisory flag: 60 Hz power fraction above this")
    ap.add_argument("--qc-min-dev", type=float, default=0.5, help="minimum |log10 variance - median| to exclude (0.5 = 3.2x in variance)")
    ap.add_argument("--guard", type=float, default=10.0); ap.add_argument("--baseline-start", type=float, default=2.0)
    ap.add_argument("--min-len", type=float, default=20.0); ap.add_argument("--max-len", type=float, default=60.0)
    ap.add_argument("--fs", type=float, default=250.0); ap.add_argument("--notch", type=float, default=60.0)
    ap.add_argument("--pad-s", type=float, default=3.0); ap.add_argument("--min-car-group", type=int, default=4)
    ap.add_argument("--max-group-coupling", type=int, default=20); ap.add_argument("--ridge", type=float, default=1e-2)
    args = ap.parse_args(argv)

    cur = pd.read_csv(args.curated, sep="\t"); cur = cur[cur.analysis_A.astype(bool)]
    if args.prefix: cur = cur[cur.subject.str.extract(r"sub-([a-z]+)")[0].isin(args.prefix)]
    if args.max_runs: cur = cur.head(args.max_runs)
    lab = pd.read_csv(args.labels, sep="\t").dropna(subset=["soz"])
    labels = {s: dict(zip(g.channel, g.soz.astype(int))) for s, g in lab.groupby("subject")}
    args.out.mkdir(parents=True, exist_ok=True)
    qcs, outs, cqcs = [], [], []
    for i, row in enumerate(cur.itertuples(index=False), 1):
        t0 = time.time()
        try:
            qc, out, cqc = process_run(row, args, labels)
        except Exception as exc:  # report, never swallow silently
            qc, out, cqc = dict(run=row.run, subject=row.subject, status=f"ERROR: {exc!r}"), None, None
        qc["seconds"] = round(time.time() - t0, 1); qcs.append(qc); print(f"[{i}/{len(cur)}] {row.run[:48]:48s} {qc['status']}")
        if out is not None: outs.append(out)
        if cqc is not None: cqcs.append(cqc)
    qdf = pd.DataFrame(qcs)
    if "line_power_frac_pre" in qdf: qdf["line_noise_flag"] = qdf.line_power_frac_pre > args.line_frac_max
    qdf.to_csv(args.out / "run_qc.tsv", sep="\t", index=False)
    if cqcs: pd.concat(cqcs).to_csv(args.out / "channel_qc.tsv.gz", sep="\t", index=False)
    if outs: pd.concat(outs).to_csv(args.out / "features.tsv.gz", sep="\t", index=False)
    meta = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    meta.update(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__)
    (args.out / "params.json").write_text(json.dumps(meta, indent=2))
    n_ok = sum(q["status"] == "processed" for q in qcs)
    print(f"processed {n_ok}/{len(qcs)} runs; wrote {args.out}"); return 0 if n_ok else 1


if __name__ == "__main__":
    sys.exit(main())
