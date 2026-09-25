#!/usr/bin/env python3
"""Phase 1 -- baseline. One process, one laptop, no scheduler, no orchestrator.

    python phase1_baseline/run.py --system fe2s2 --report runs/phase1_fe2s2.json

Two solver choices, both in-process:

    --solver pyscf   wheels only. No compiler, no MPI. Start here.
    --solver sbd     sbd-eigensolver at one rank. Needs the [phase1-sbd] tier.

Running with ``--solver sbd`` at one rank is the point of this phase: it is the same
eigensolver Phase 2 runs on hundreds of ranks, so the only thing Phase 2 adds is
``mpirun``. Try ``--system fe4s4`` here to watch it fail on memory -- that failure is the
motivation for the rest of the session, so it is worth showing rather than hiding.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qdc26_qcsc.cli import main  # noqa: E402

if __name__ == "__main__":
    main(phase="phase1", default_solver="pyscf")
