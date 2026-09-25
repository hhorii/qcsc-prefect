#!/usr/bin/env python3
"""Fetch the large assets that are *not* in the repository. Standard library only.

The FCIDUMPs are committed (``algorithms/sbd/data/``) and need no download -- a clean
checkout can run every phase on synthetic samples immediately. What is missing from git is
the measured hardware sample pool, which is tens of MB of NumPy archive and does not belong
in version control. Those are published as GitHub **release assets** and fetched here.

    python scripts/fetch_data.py --list
    python scripts/fetch_data.py fe4s4_kingston
    python scripts/fetch_data.py --all

Downloads are verified against a recorded SHA-256. An entry whose ``sha256`` is still
``None`` has not been published yet; the script refuses to pretend otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

#: Release tag the assets hang off. Override with QDC26_DATA_TAG while staging a release.
RELEASE_TAG = os.environ.get("QDC26_DATA_TAG", "qdc2026-tutorial-data-v1")
RELEASE_BASE = (
    f"https://github.com/qiskit-community/qcsc-prefect/releases/download/{RELEASE_TAG}"
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"


@dataclass(frozen=True)
class Asset:
    name: str
    filename: str
    description: str
    #: Fill in when the asset is uploaded. ``None`` means "not published yet" and makes
    #: this entry refuse to download -- an unverified multi-megabyte binary pulled onto a
    #: demo machine is not something to shrug at.
    sha256: str | None = None
    approx_mb: float | None = None

    @property
    def url(self) -> str:
        return f"{RELEASE_BASE}/{self.filename}"

    @property
    def dest(self) -> Path:
        return DATA_DIR / self.filename


ASSETS: dict[str, Asset] = {
    "fe4s4_kingston": Asset(
        name="fe4s4_kingston",
        filename="raw_samples_uhf_kingston.npz",
        description=(
            "[4Fe-4S] 72q sample pool from ibm_kingston: 5e6 shots -> 1,955,531 kept "
            "(reset mitigation + DD-XY4 + measurement twirling, ~40% retention). "
            "This is the pool behind docs/2026-07-08/FE4S4_FINAL_RESULTS.md."
        ),
        sha256=None,
        approx_mb=None,
    ),
}


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def download(asset: Asset, force: bool = False) -> int:
    dest = asset.dest
    if asset.sha256 is None:
        print(
            f"[skip] {asset.name}: no SHA-256 recorded, so this asset has not been "
            f"published yet.\n"
            f"       Expected at: {asset.url}\n"
            f"       If you already have the file, drop it at {dest} and record its\n"
            f"       checksum in this script's ASSETS table.",
            file=sys.stderr,
        )
        return 1

    if dest.is_file() and not force:
        actual = sha256_of(dest)
        if actual == asset.sha256:
            print(f"[have] {asset.name}: {dest} (checksum matches)")
            return 0
        print(
            f"[warn] {asset.name}: {dest} exists but its checksum differs "
            f"(have {actual[:12]}…, want {asset.sha256[:12]}…). Re-downloading.",
            file=sys.stderr,
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[get ] {asset.name}: {asset.url}")
    try:
        with urllib.request.urlopen(asset.url, timeout=60) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out, length=1 << 20)
    except urllib.error.HTTPError as exc:
        tmp.unlink(missing_ok=True)
        print(
            f"[fail] {asset.name}: HTTP {exc.code} from {asset.url}\n"
            f"       Is release tag {RELEASE_TAG!r} published? Override with "
            f"QDC26_DATA_TAG=<tag>.",
            file=sys.stderr,
        )
        return 1
    except (urllib.error.URLError, OSError) as exc:
        tmp.unlink(missing_ok=True)
        print(f"[fail] {asset.name}: {exc}", file=sys.stderr)
        return 1

    actual = sha256_of(tmp)
    if actual != asset.sha256:
        tmp.unlink(missing_ok=True)
        print(
            f"[fail] {asset.name}: checksum mismatch "
            f"(got {actual}, want {asset.sha256}). Download discarded.",
            file=sys.stderr,
        )
        return 1
    tmp.replace(dest)
    print(f"[done] {asset.name}: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="assets to fetch")
    parser.add_argument("--all", action="store_true", help="fetch every asset")
    parser.add_argument("--list", action="store_true", help="list assets and exit")
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args(argv)

    if args.list or (not args.names and not args.all):
        print(f"release tag: {RELEASE_TAG}")
        print(f"destination: {DATA_DIR}")
        print()
        for asset in ASSETS.values():
            state = "published" if asset.sha256 else "NOT YET PUBLISHED"
            have = " [present]" if asset.dest.is_file() else ""
            print(f"  {asset.name}  ({state}){have}")
            print(f"      {asset.description}")
        print()
        print("The FCIDUMPs are committed to the repository; nothing here is needed to run")
        print("the tutorial on synthetic samples.")
        return 0

    selected = list(ASSETS.values()) if args.all else [
        ASSETS[n] for n in args.names if n in ASSETS
    ]
    unknown = [n for n in args.names if n not in ASSETS]
    if unknown:
        print(f"unknown asset(s): {', '.join(unknown)}", file=sys.stderr)
        print(f"known: {', '.join(ASSETS)}", file=sys.stderr)
        return 2

    return max((download(a, args.force) for a in selected), default=0)


if __name__ == "__main__":
    raise SystemExit(main())
