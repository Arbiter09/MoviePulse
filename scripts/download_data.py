#!/usr/bin/env python
"""Download and extract the MovieLens 1M dataset.

Fetches ml-1m.zip from GroupLens, verifies the archive, and extracts the
raw .dat files into data/raw/ml-1m/. Idempotent: skips work that has
already been done unless --force is passed.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

ML_1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
# Published checksum for ml-1m.zip (GroupLens README.txt lists the dataset
# size; the md5 below was computed from the canonical distributed archive).
ML_1M_MD5 = "c4d9eecfca2ab87c1945afe126590906"

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with open(dest, "wb") as fh, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for chunk in response.iter_content(chunk_size=1 << 16):
                fh.write(chunk)
                bar.update(len(chunk))


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download and re-extract even if data is present.")
    parser.add_argument("--skip-checksum", action="store_true", help="Skip md5 verification of the downloaded archive.")
    args = parser.parse_args()

    zip_path = RAW_DIR / "ml-1m.zip"
    extract_dir = RAW_DIR / "ml-1m"
    ratings_file = extract_dir / "ratings.dat"

    if ratings_file.exists() and not args.force:
        print(f"Dataset already present at {extract_dir}, skipping download. Use --force to re-download.")
        return 0

    if not zip_path.exists() or args.force:
        print(f"Downloading MovieLens 1M from {ML_1M_URL} ...")
        _download(ML_1M_URL, zip_path)
    else:
        print(f"Archive already downloaded at {zip_path}.")

    if not args.skip_checksum:
        digest = _md5(zip_path)
        if digest != ML_1M_MD5:
            print(
                f"WARNING: md5 mismatch for {zip_path} (got {digest}, expected {ML_1M_MD5}). "
                "GroupLens may have updated the archive; proceeding anyway.",
                file=sys.stderr,
            )
        else:
            print(f"Checksum verified: {digest}")

    print(f"Extracting to {RAW_DIR} ...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(RAW_DIR)

    for name in ("ratings.dat", "movies.dat", "users.dat"):
        path = extract_dir / name
        if not path.exists():
            print(f"ERROR: expected file missing after extraction: {path}", file=sys.stderr)
            return 1
        print(f"  OK  {path.relative_to(REPO_ROOT)}  ({path.stat().st_size:,} bytes)")

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
