#!/usr/bin/env python3
"""Verify downloaded ds003029 files against the v1.0.7 manifest (size, optionally MD5).

The manifest (configs/manifest_ds003029_v1.0.7.tsv) was derived from the git-annex keys of the
OpenNeuroDatasets/ds003029 GitHub mirror at tag 1.0.7. In MD5E keys, the key contains the file's
size and MD5, so a downloaded file that matches proves it is byte-identical to v1.0.7 content.

    python scripts/verify_manifest.py --root /content/ds003029_full --manifest configs/manifest_ds003029_v1.0.7.tsv --sizes-only
    python scripts/verify_manifest.py --root /content/ds003029_full --manifest configs/manifest_ds003029_v1.0.7.tsv

Exit code 0 only if every manifest file that exists under --root matches AND (with --require-all) none is missing.
"""
import argparse, csv, hashlib, sys
from pathlib import Path

def md5sum(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with p.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--sizes-only", action="store_true", help="skip MD5 (fast); size match is weaker evidence")
    ap.add_argument("--require-all", action="store_true", help="fail if any manifest file is missing")
    ap.add_argument("--overrides", type=Path, help="TSV (path,size_bytes,md5,...) whose rows replace manifest entries")
    ap.add_argument("--max-lines", type=int, default=15, help="max problem lines to print (default 15)")
    a = ap.parse_args(argv)
    if not a.root.is_dir():
        print(f"ERROR: --root does not exist or is not a folder: {a.root}\n"
              "Check the path (Colab wipes /content when the session resets) and that it is the BIDS root "
              "that directly contains sub-*/ folders.", file=sys.stderr)
        return 2
    ok = bad = missing = shown = 0
    over = {}
    if a.overrides:
        with a.overrides.open() as fh:
            over = {r["path"]: r for r in csv.DictReader(fh, delimiter="\t")}
    with a.manifest.open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            r = over.get(r["path"], r)
            p = a.root / r["path"]
            if not p.is_file():
                missing += 1
                if shown < a.max_lines: print(f"MISSING  {r['path']}"); shown += 1
                continue
            if p.stat().st_size != int(r["size_bytes"]):
                bad += 1
                if shown < a.max_lines: print(f"SIZE-MISMATCH  {r['path']}  got {p.stat().st_size}  expected {r['size_bytes']}"); shown += 1
                continue
            if not a.sizes_only and md5sum(p) != r["md5"]:
                bad += 1
                if shown < a.max_lines: print(f"MD5-MISMATCH  {r['path']}"); shown += 1
                continue
            ok += 1
    if shown >= a.max_lines and (bad + missing) > a.max_lines:
        print(f"... ({bad + missing - a.max_lines} more problem files not shown)")
    if ok == 0 and bad == 0:
        print("NOTHING COMPARED: no manifest file was found under --root. Wrong folder, or files not downloaded yet.")
    print(f"ok={ok} mismatched={bad} missing={missing}")
    if ok == 0 and bad == 0:
        return 1
    return 0 if (bad == 0 and (missing == 0 or not a.require_all)) else 1

if __name__ == "__main__":
    sys.exit(main())
