#!/usr/bin/env python3
"""Fetch the large assets that are *not* in the repository. Standard library only.

Two kinds of thing are missing from a clean checkout:

* the **[4Fe-4S] FCIDUMP** (9.6 MB) -- too large to carry in git, and the session's
  headline system needs it;
* the **measured hardware sample pools** (tens of MB of NumPy archive), which do not
  belong in version control at all.

The small FCIDUMPs (``n2``, ``fe2s2``) *are* committed under ``algorithms/sbd/data/``, so
those two systems run immediately.

    python scripts/fetch_data.py --list
    python scripts/fetch_data.py fe4s4_fcidump
    python scripts/fetch_data.py --all

Downloads are verified against a recorded SHA-256, and this is not ceremony: there is more
than one Fe4S4 integral file in circulation with a byte-identical ``NORB=36, NELEC=54,
MS2=0`` header and different numbers in the body. A header check cannot separate them; a
checksum can. An entry whose ``sha256`` is still ``None`` has not been published yet, and
the script refuses to download it rather than pretend otherwise.

Environment overrides, for staging a release before it is public:

    QDC26_DATA_REPO=hhorii/qcsc-prefect     # owner/repo hosting the release
    QDC26_DATA_TAG=qdc2026-tutorial-data-v1 # release tag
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

#: Repository hosting the release. Override with QDC26_DATA_REPO to pull from a fork while
#: the upstream release is still being staged.
DATA_REPO = os.environ.get("QDC26_DATA_REPO", "qiskit-community/qcsc-prefect")
#: Release tag the assets hang off. Override with QDC26_DATA_TAG while staging a release.
RELEASE_TAG = os.environ.get("QDC26_DATA_TAG", "qdc2026-tutorial-data-v1")
RELEASE_BASE = f"https://github.com/{DATA_REPO}/releases/download/{RELEASE_TAG}"

#: Everything lands under ``data/``; each asset names its own subdirectory, because a
#: FCIDUMP and a sample pool are not the same kind of thing and the gitignore rules differ.
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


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
    #: Subdirectory of ``data/`` this asset belongs in.
    subdir: str = "samples"

    @property
    def url(self) -> str:
        return f"{RELEASE_BASE}/{self.filename}"

    @property
    def dest(self) -> Path:
        return DATA_DIR / self.subdir / self.filename


ASSETS: dict[str, Asset] = {
    "fe4s4_fcidump": Asset(
        name="fe4s4_fcidump",
        filename="fcidump_Fe4S4_MO.txt",
        subdir="fcidump",
        description=(
            "[4Fe-4S] active-space integrals: (54e, 36o) MS2=0 -> 72 qubits, from a "
            "broken-symmetry UHF reference. The FCIDUMP behind the reference energies in "
            "systems.py. NOT the same file as algorithms/sbd/data/fcidump_Fe4S4_MO.txt, "
            "which has an identical header and older integrals -- hence the checksum."
        ),
        sha256="0b840102a4894fee4648944f2bf3bb5d85828deb4b7e71b964136bbc4c9e01ce",
        approx_mb=9.6,
    ),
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
        print(f"release:     {DATA_REPO} @ {RELEASE_TAG}")
        print(f"destination: {DATA_DIR}")
        print()
        for asset in ASSETS.values():
            state = "published" if asset.sha256 else "NOT YET PUBLISHED"
            have = " [present]" if asset.dest.is_file() else ""
            size = f", ~{asset.approx_mb:.1f} MB" if asset.approx_mb else ""
            print(f"  {asset.name}  ({state}{size}){have}")
            print(f"      -> {asset.dest.relative_to(DATA_DIR.parent)}")
            print(f"      {asset.description}")
        print()
        print("n2 and fe2s2 are committed and need nothing from here. fe4s4 needs")
        print("fe4s4_fcidump. Sample pools are optional everywhere -- without them, runs use")
        print("synthetic bitstrings, which exercise the pipeline but reproduce no published")
        print("energy.")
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
