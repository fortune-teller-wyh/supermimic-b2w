#!/usr/bin/env python3
"""Download and SHA-256 verify the B2-W v8PRO ONNX weights (and optional field kit).

Usage:
    python b2w_v8pro/fetch_weights.py
    python b2w_v8pro/fetch_weights.py --include-kit
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

RELEASE_BASE = (
    "https://github.com/fortune-teller-wyh/supermimic-b2w/releases/download/v8PRO"
)

ASSETS = {
    "v8pro.onnx": "ed8471b815ca1e5b1285aca69c3dfd9618e6d5b3c837cf45befed1b91f89baf6",
}

OPTIONAL_ASSETS = (
    "B2W-v8PRO-Field-Deploy-500Hz.zip",
    "B2W-v8PRO-Real2Sim.mp4",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_asset(name: str, dest_dir: Path, expected_sha: str | None, force: bool) -> Path:
    dest = dest_dir / name
    if dest.exists() and not force:
        actual = sha256_file(dest)
        if expected_sha is None or actual == expected_sha:
            print(f"[ok] {dest} already present (sha256={actual[:16]}...)")
            return dest
        print(f"[warn] {dest} checksum mismatch ({actual[:16]}... != {expected_sha[:16]}...), re-downloading")

    url = f"{RELEASE_BASE}/{name}"
    print(f"[get] {url}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=str(dest_dir), delete=False, suffix=".part") as tmp:
        tmp_path = Path(tmp.name)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "supermimic-b2w-v8pro-fetcher/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
        actual = sha256_file(tmp_path)
        if expected_sha is not None and actual != expected_sha:
            raise RuntimeError(
                f"SHA-256 mismatch for {name}: got {actual}, expected {expected_sha}"
            )
        tmp_path.replace(dest)
        print(f"[ok] saved {dest} ({dest.stat().st_size:,} bytes, sha256={actual})")
        return dest
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch verified B2-W v8PRO release weights.")
    ap.add_argument(
        "--dest",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Destination directory (default: b2w_v8pro/)",
    )
    ap.add_argument("--force", action="store_true", help="Re-download even if present")
    ap.add_argument(
        "--include-kit",
        action="store_true",
        help="Also download B2W-v8PRO-Field-Deploy-500Hz.zip and B2W-v8PRO-Real2Sim.mp4",
    )
    args = ap.parse_args()

    for name, sha in ASSETS.items():
        download_asset(name, args.dest, sha, args.force)
    if args.include_kit:
        for name in OPTIONAL_ASSETS:
            download_asset(name, args.dest, None, args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
