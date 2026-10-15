#!/usr/bin/env python
"""Report which solvers/samplers are available and which systems can be run."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qcsc_closed_loop.report import environment_info  # noqa: E402
from qcsc_closed_loop.sampling import statevector_bytes  # noqa: E402
from qcsc_closed_loop.solver import available_solvers  # noqa: E402
from qcsc_closed_loop.systems import SYSTEMS  # noqa: E402


def main() -> int:
    info = environment_info()
    print(f"python   : {info['python']} on {info['platform']}")
    print(f"git SHA  : {info['git_sha']}")
    print("\npackages:")
    for name, ver in info["packages"].items():
        print(f"  {name:<20} {ver or '-- not installed'}")

    print("\nsolvers:")
    for name, status in available_solvers().items():
        print(f"  {name:<20} {status}")

    print("\nsystems:")
    for name in sorted(SYSTEMS):
        system = SYSTEMS[name]
        path = system.fcidump_path()
        gib = statevector_bytes(system.norb, system.nelec_pair) / 1024**3
        print(
            f"  {name:<8} {'FCIDUMP ok' if path.exists() else 'FCIDUMP MISSING':<16}"
            f" statevector {gib:>7.3f} GiB"
            f"  {'exact sampling ok' if system.exact_sim_supported else 'use --sampler uniform'}"
        )
        if not path.exists():
            print(f"           expected at {path}")
            if system.notes:
                print(f"           {system.notes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
