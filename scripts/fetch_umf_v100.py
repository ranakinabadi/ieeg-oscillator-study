#!/usr/bin/env python3
"""Replace the 4 truncated UMF .eeg files of ds003029 v1.0.7 with the intact v1.0.0 versions.

Background: in snapshots v1.0.1 to v1.0.7, sub-umf002..005 *_ieeg.eeg are 0.2-0.7 MB and inconsistent with their
headers (size not divisible by channels*4 bytes, markers beyond the end). Snapshot v1.0.0 holds files whose sizes
fit the headers and the event times. The records come from the dataset's git-annex branch (public S3 remote,
versioning=yes); every download is checked against the expected size and MD5 before it replaces anything.

    python scripts/fetch_umf_v100.py --root /content/ds003029_full --table configs/umf_v1.0.0_replacements.tsv
"""
import argparse, csv, hashlib, os, sys, urllib.request
from pathlib import Path

BASE = "https://s3.amazonaws.com/openneuro.org/ds003029"

def md5_of(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()

def good(p: Path, size: int, md5: str) -> bool:
    return p.is_file() and p.stat().st_size == size and md5_of(p) == md5

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path); ap.add_argument("--table", required=True, type=Path)
    ap.add_argument("--base", default=BASE)
    a = ap.parse_args(argv)
    failed = 0
    with a.table.open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            dest, size, md5 = a.root / r["path"], int(r["size_bytes"]), r["md5"]
            name = dest.name[:48]
            if good(dest, size, md5):
                print(f"already intact  {name}"); continue
            done = False
            for vid in r["s3_version_ids"].split(","):
                part = dest.with_name(dest.name + ".part")
                try:
                    with urllib.request.urlopen(f"{a.base}/{r['path']}?versionId={vid}", timeout=120) as resp, part.open("wb") as out:
                        for blk in iter(lambda: resp.read(1 << 20), b""):
                            out.write(blk)
                except Exception as exc:  # report, then try the next version id
                    print(f"  version {vid[:8]}... failed: {exc!r}"); part.unlink(missing_ok=True); continue
                if good(part, size, md5):
                    os.replace(part, dest); print(f"REPLACED        {name}  ({size} bytes, MD5 ok)"); done = True; break
                print(f"  version {vid[:8]}... downloaded but size/MD5 differ; discarded"); part.unlink(missing_ok=True)
            if not done:
                failed += 1; print(f"FAILED          {name}  (left unchanged)")
    print(f"failed={failed}")
    return 1 if failed else 0

if __name__ == "__main__":
    sys.exit(main())
