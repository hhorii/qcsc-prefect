#!/usr/bin/env python3
"""Diagnose which install tier this machine can actually run. Standard library only.

This script has to work *before* anything is installed -- that is its whole job -- so it
must not import numpy, pyscf, qiskit or anything else from the project. It uses
``importlib.util.find_spec`` to look for packages without importing them and
``importlib.metadata`` for versions.

    python scripts/check_env.py                 # report every tier
    python scripts/check_env.py --require phase1-sbd   # exit non-zero unless that tier is ready

Exit status: 0 if the required tier (default: any tier) is satisfied, 1 otherwise.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

TIERS = {
    "phase1": {
        "summary": "laptop, wheels only -- no compiler, no MPI",
        "packages": ["numpy", "qiskit", "qiskit_addon_sqd", "pyscf"],
        "needs_build_toolchain": False,
        "needs_mpi": False,
    },
    "phase1-sbd": {
        "summary": "laptop + the real SBD eigensolver at one rank",
        "packages": ["numpy", "qiskit", "qiskit_addon_sqd", "pyscf", "mpi4py", "sbd"],
        "needs_build_toolchain": True,
        "needs_mpi": True,
    },
    "phase2": {
        "summary": "multi-rank / multi-node under mpirun",
        "packages": ["numpy", "qiskit", "qiskit_addon_sqd", "pyscf", "mpi4py", "sbd"],
        "needs_build_toolchain": True,
        "needs_mpi": True,
    },
    "phase3": {
        "summary": "orchestration -- submits work, computes nothing locally",
        "packages": ["prefect", "prefect_qiskit", "qcsc_prefect"],
        "needs_build_toolchain": False,
        "needs_mpi": False,
    },
}

#: Distribution name per import name, for version reporting.
DIST_NAMES = {
    "qiskit_addon_sqd": "qiskit-addon-sqd",
    "sbd": "sbd-eigensolver",
    "prefect_qiskit": "prefect-qiskit",
    "qcsc_prefect": "qcsc-prefect",
}

OK = "ok  "
BAD = "MISS"
WARN = "warn"


def _mark(good: bool) -> str:
    return OK if good else BAD


# --------------------------------------------------------------------------------------
# Platform
# --------------------------------------------------------------------------------------


def is_wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def check_platform() -> list[str]:
    """Report the platform, and stop outright on native Windows.

    Native Windows cannot run any tier that touches the chemistry: pyscf publishes no
    Windows wheel and is not pure Python (its classifiers are MacOS/POSIX/Unix only),
    ffsim publishes none either, and sbd-eigensolver's setup.py has no Windows branch at
    all. Rather than let the user discover that one failed `pip install` at a time, say so
    here and point at WSL2, where the Linux instructions apply unchanged.
    """
    lines = []
    system = platform.system()
    if system == "Windows":
        print("=" * 78)
        print("Native Windows is not supported.")
        print("=" * 78)
        print(
            "\n"
            "pyscf -- which this tutorial needs to read the FCIDUMP and build the\n"
            "Hamiltonian -- publishes no Windows wheel and is not pure Python. So even the\n"
            "otherwise dependency-free [phase1] tier cannot be installed here. ffsim has no\n"
            "Windows wheel either, and sbd-eigensolver has no Windows support in its build.\n"
            "\n"
            "Use WSL2 instead, then follow the Linux instructions exactly:\n"
            "\n"
            "    wsl --install -d Ubuntu-22.04\n"
            "    # inside WSL2:\n"
            "    sudo apt update && sudo apt install -y python3-venv libopenmpi-dev libomp-dev\n"
            "    git clone https://github.com/qiskit-community/qcsc-prefect\n"
            "    cd qcsc-prefect/tutorials/qdc2026_qcsc\n"
            "    python3 -m venv .venv && . .venv/bin/activate\n"
            "    pip install -e '.[phase1]'\n"
            "\n"
            "Inside WSL2 this script sees an ordinary Linux and needs no special handling.\n"
        )
        raise SystemExit(1)

    label = system
    if system == "Linux" and is_wsl():
        label = "Linux (WSL2) -- treated as Linux, which is the supported path for Windows"
    lines.append(f"{OK} platform            {label} / {platform.machine()}")

    version = sys.version_info
    good = version >= (3, 12)
    lines.append(
        f"{_mark(good)} python              {platform.python_version()} "
        f"({'>= 3.12 as required' if good else 'this project requires >= 3.12'})"
    )
    lines.append(f"{OK} interpreter         {sys.executable}")
    in_venv = sys.prefix != sys.base_prefix
    lines.append(
        f"{_mark(in_venv)} virtualenv          "
        f"{'active' if in_venv else 'NOT active -- install into a venv, not system python'}"
    )
    return lines


# --------------------------------------------------------------------------------------
# System prerequisites for the tiers that compile
# --------------------------------------------------------------------------------------


def _run(cmd: list[str]) -> str | None:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def find_mpi_header() -> Path | None:
    """Locate ``mpi.h``, which the sbd-eigensolver build needs.

    Derived from ``mpicc -show`` where possible, since that is the MPI that pip will
    actually build against; otherwise the usual Homebrew/Debian locations.
    """
    show = None
    mpicc = shutil.which("mpicc")
    if mpicc:
        show = _run([mpicc, "-show"]) or _run([mpicc, "--showme:compile"])
    candidates: list[Path] = []
    if show:
        for token in show.split():
            if token.startswith("-I"):
                candidates.append(Path(token[2:]))
    candidates += [
        Path("/opt/homebrew/include"),
        Path("/usr/local/include"),
        Path("/usr/include"),
        Path("/usr/include/x86_64-linux-gnu/openmpi/include"),
        Path("/usr/lib/x86_64-linux-gnu/openmpi/include"),
    ]
    if "CONDA_PREFIX" in os.environ:
        candidates.insert(0, Path(os.environ["CONDA_PREFIX"]) / "include")
    for directory in candidates:
        header = directory / "mpi.h"
        if header.is_file():
            return header
    return None


def find_omp_header() -> Path | None:
    candidates = [
        Path("/opt/homebrew/opt/libomp/include"),
        Path("/usr/local/opt/libomp/include"),
        Path("/usr/lib/llvm-14/include"),
        Path("/usr/include"),
    ]
    if "CONDA_PREFIX" in os.environ:
        candidates.insert(0, Path(os.environ["CONDA_PREFIX"]) / "include")
    for directory in candidates:
        header = directory / "omp.h"
        if header.is_file():
            return header
    return None


def check_build_prereqs() -> tuple[list[str], bool]:
    """Compiler, MPI headers, OpenMP. Returns ``(lines, all_good)``."""
    lines = []
    good = True

    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    lines.append(f"{_mark(bool(compiler))} C++ compiler        {compiler or 'not found'}")
    good &= bool(compiler)

    mpi_header = find_mpi_header()
    lines.append(f"{_mark(bool(mpi_header))} mpi.h               {mpi_header or 'not found'}")
    good &= bool(mpi_header)

    for tool in ("mpicc", "mpicxx", "mpirun"):
        found = shutil.which(tool)
        present = bool(found)
        # mpirun is only needed for Phase 2, so its absence is a warning, not a failure.
        required = tool != "mpirun"
        lines.append(
            f"{_mark(present) if required else (OK if present else WARN)} "
            f"{tool:<19} {found or 'not found'}"
        )
        if required:
            good &= present

    omp_header = find_omp_header()
    if platform.system() == "Darwin":
        # Apple clang ships no OpenMP runtime of its own; Homebrew libomp supplies it.
        lines.append(
            f"{_mark(bool(omp_header))} omp.h               "
            f"{omp_header or 'not found -- brew install libomp'}"
        )
        good &= bool(omp_header)
        blas = Path("/System/Library/Frameworks/Accelerate.framework").is_dir()
        openblas = any(
            (Path(p) / "libopenblas.dylib").exists()
            for p in ("/opt/homebrew/opt/openblas/lib", "/usr/local/opt/openblas/lib")
        )
        lines.append(
            f"{OK} BLAS/LAPACK         "
            f"{'OpenBLAS (Homebrew)' if openblas else ('Accelerate/vecLib fallback' if blas else 'none found')}"
        )
    else:
        lines.append(
            f"{_mark(bool(omp_header))} omp.h               "
            f"{omp_header or 'not found -- apt install libomp-dev'}"
        )
        good &= bool(omp_header)

    return lines, good


def check_mpi4py_abi() -> list[str]:
    """Warn if mpi4py links a different MPI than ``mpicc`` would build against.

    The mpi4py PyPI wheel bundles no MPI runtime and no mpi.h -- it binds to a system MPI
    at import time. If sbd-eigensolver is compiled against a *different* MPI, the result
    aborts inside ``MPI_Init`` rather than failing at build time, which is a miserable
    thing to debug live on stage. This check is a heuristic name comparison, not proof.
    """
    if importlib.util.find_spec("mpi4py") is None:
        return [f"{WARN} mpi4py ABI          mpi4py not installed; cannot compare"]

    try:
        spec = importlib.util.find_spec("mpi4py.MPI")
        origin = spec.origin if spec else None
    except (ImportError, ValueError):
        origin = None
    if not origin:
        return [f"{WARN} mpi4py ABI          could not locate mpi4py.MPI extension"]

    probe = ["otool", "-L", origin] if platform.system() == "Darwin" else ["ldd", origin]
    out = _run(probe)
    if out is None:
        return [f"{WARN} mpi4py ABI          could not inspect {Path(origin).name}"]

    linked = "openmpi" if "libmpi" in out and "mpich" not in out.lower() else None
    if "mpich" in out.lower():
        linked = "mpich"
    mpicc = shutil.which("mpicc")
    show = _run([mpicc, "-show"]) if mpicc else None
    build_side = None
    if show:
        lowered = show.lower()
        if "mpich" in lowered:
            build_side = "mpich"
        elif "mpi" in lowered:
            build_side = "openmpi"

    if linked and build_side and linked != build_side:
        return [
            f"{BAD} mpi4py ABI          mpi4py links {linked} but mpicc is {build_side}.",
            "     Rebuild mpi4py against the same MPI before installing sbd-eigensolver:",
            "       MPICC=$(which mpicc) pip install --no-binary=mpi4py \\",
            "           --force-reinstall --no-cache-dir mpi4py",
        ]
    detail = f"mpi4py -> {linked or 'unknown'}, mpicc -> {build_side or 'unknown'}"
    return [f"{OK if linked and build_side else WARN} mpi4py ABI          {detail}"]


# --------------------------------------------------------------------------------------
# Packages and data
# --------------------------------------------------------------------------------------


def package_status(import_name: str) -> tuple[bool, str]:
    if importlib.util.find_spec(import_name) is None:
        return False, "not installed"
    from importlib.metadata import PackageNotFoundError, version

    dist = DIST_NAMES.get(import_name, import_name)
    try:
        return True, version(dist)
    except PackageNotFoundError:
        return True, "installed (version unknown)"


#: ``{system: (relpath from repo root, fetch asset or None)}``. Deliberately duplicated from
#: ``qdc26_qcsc.systems`` rather than imported: this script must run before the package is
#: installed, and on a Python too old to import it. ``tests/test_systems.py`` keeps the two
#: copies honest.
FCIDUMPS = {
    "n2": ("algorithms/sbd/data/fcidump_N2_MO.txt", None),
    "fe2s2": ("algorithms/sbd/data/fe2s2_40q.fcidump", None),
    "fe4s4": ("tutorials/qdc2026_qcsc/data/fcidump/fcidump_Fe4S4_MO.txt", "fe4s4_fcidump"),
}


def check_data() -> list[str]:
    """Which systems can run right now.

    The committed FCIDUMPs missing is a broken checkout; the fetched one missing is just a
    command you have not run yet, so the two are reported differently.
    """
    env_root = os.environ.get("QCSC_PREFECT_ROOT")
    root = Path(env_root) if env_root else Path(__file__).resolve().parents[3]
    lines = [f"     repo root           {root}"]
    for name, (relpath, asset) in FCIDUMPS.items():
        override = os.environ.get(f"{name.upper()}_FCIDUMP")
        path = Path(override).expanduser() if override else root / relpath
        note = "  [from $%s_FCIDUMP]" % name.upper() if override else ""
        if path.is_file():
            size_mb = path.stat().st_size / 1e6
            lines.append(f"{OK} {name:<19} {path.name} ({size_mb:.1f} MB){note}")
        elif override:
            # An override that points at nothing is a typo, not a missing download, so do
            # not send them off to fetch a file they may already have somewhere else.
            lines.append(f"{BAD} {name:<19} ${name.upper()}_FCIDUMP points at nothing")
            lines.append(f"     {'':<19} {path}")
        elif asset:
            lines.append(f"{WARN} {name:<19} not fetched yet")
            lines.append(f"     {'':<19} fix: python scripts/fetch_data.py {asset}")
        else:
            lines.append(f"{BAD} {name:<19} {path} not found")
    return lines


# --------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--require",
        choices=sorted(TIERS),
        default=None,
        help="exit non-zero unless this tier is fully satisfied (default: any tier)",
    )
    args = parser.parse_args(argv)

    print("=" * 78)
    print("QDC 2026 QCSC tutorial -- environment check")
    print("=" * 78)
    for line in check_platform():
        print(line)

    print()
    print("-- system prerequisites (only needed by phase1-sbd / phase2) " + "-" * 17)
    build_lines, build_ok = check_build_prereqs()
    for line in build_lines:
        print(line)
    for line in check_mpi4py_abi():
        print(line)

    print()
    print("-- packages " + "-" * 65)
    seen: dict[str, tuple[bool, str]] = {}
    for tier in TIERS.values():
        for name in tier["packages"]:
            if name not in seen:
                seen[name] = package_status(name)
    for name, (present, detail) in seen.items():
        print(f"{_mark(present)} {name:<19} {detail}")

    print()
    print("-- data " + "-" * 69)
    for line in check_data():
        print(line)

    print()
    print("-- tiers " + "-" * 68)
    satisfied: dict[str, bool] = {}
    for tier_name, tier in TIERS.items():
        missing = [n for n in tier["packages"] if not seen[n][0]]
        ready = not missing and (build_ok or not tier["needs_build_toolchain"])
        satisfied[tier_name] = ready
        status = "READY" if ready else "not ready"
        print(f"{_mark(ready)} {tier_name:<12} {status:<10} {tier['summary']}")
        if missing:
            print(f"     missing: {', '.join(missing)}")
            print(f"     fix:     pip install -e '.[{tier_name}]'")
        elif not ready:
            print("     packages are present but the build prerequisites above are not met")

    print("=" * 78)
    if args.require:
        ok = satisfied[args.require]
        print(f"required tier {args.require}: {'READY' if ok else 'NOT READY'}")
        return 0 if ok else 1
    if any(satisfied.values()):
        usable = ", ".join(name for name, ok in satisfied.items() if ok)
        print(f"usable tiers: {usable}")
        return 0
    print("no tier is usable yet. Start with:  pip install -e '.[phase1]'")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
