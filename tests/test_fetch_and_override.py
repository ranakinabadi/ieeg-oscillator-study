"""Local tests (no internet): fetch_umf_v100 via a localhost server, and verify_manifest --overrides. Fixture files only."""
import hashlib, subprocess, sys, threading, functools, http.server
from pathlib import Path
S = Path(__file__).resolve().parents[1] / "scripts"

def _serve(directory):
    h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv

def test_fetch_replaces_only_when_md5_matches(tmp_path):
    rel = "sub-x/ses-1/ieeg/f_ieeg.eeg"; good = b"G" * 1000
    srv_dir = tmp_path / "srv" / "ds"; (srv_dir / "sub-x/ses-1/ieeg").mkdir(parents=True); (srv_dir / rel).write_bytes(good)
    root = tmp_path / "root"; (root / "sub-x/ses-1/ieeg").mkdir(parents=True); (root / rel).write_bytes(b"trunc")
    srv = _serve(tmp_path / "srv")
    base = f"http://127.0.0.1:{srv.server_port}/ds"
    def table(md5):
        t = tmp_path / "t.tsv"; t.write_text(f"path\tsize_bytes\tmd5\ts3_version_ids\n{rel}\t1000\t{md5}\tvid1,vid2\n"); return t
    r = subprocess.run([sys.executable, str(S / "fetch_umf_v100.py"), "--root", str(root), "--table", str(table("0" * 32)), "--base", base], capture_output=True, text=True)
    assert r.returncode == 1 and (root / rel).read_bytes() == b"trunc"          # wrong MD5 -> untouched
    r = subprocess.run([sys.executable, str(S / "fetch_umf_v100.py"), "--root", str(root), "--table", str(table(hashlib.md5(good).hexdigest())), "--base", base], capture_output=True, text=True)
    srv.shutdown()
    assert r.returncode == 0 and (root / rel).read_bytes() == good and not list(root.rglob("*.part"))

def test_verify_overrides(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"new")
    man = tmp_path / "m.tsv"; man.write_text("path\tsize_bytes\tmd5\na.bin\t3\t" + "0" * 32 + "\n")
    ov = tmp_path / "o.tsv"; ov.write_text("path\tsize_bytes\tmd5\na.bin\t3\t" + hashlib.md5(b"new").hexdigest() + "\n")
    base = [sys.executable, str(S / "verify_manifest.py"), "--root", str(tmp_path), "--manifest", str(man)]
    assert subprocess.run(base, capture_output=True).returncode == 1
    assert subprocess.run(base + ["--overrides", str(ov)], capture_output=True).returncode == 0
