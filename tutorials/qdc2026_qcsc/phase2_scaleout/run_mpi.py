#!/usr/bin/env python3
"""Phase 2 -- scale out. The same run, under mpirun.

    mpirun -n 8 python phase2_scaleout/run_mpi.py \
        --system fe4s4 --solver sbd \
        --task_comm_size 1 --adet_comm_size 4 --bdet_comm_size 2 \
        --report runs/phase2_fe4s4.json

Diff this file against ``phase1_baseline/run.py``: the phase label and the default solver.
That is the entire delta, and it is deliberate -- the science, the Hamiltonian and the
convergence criteria all live in ``qdc26_qcsc`` and are shared verbatim.

``task_comm_size * adet_comm_size * bdet_comm_size`` must equal the rank count; the run
aborts with a clear message otherwise rather than deadlocking. Keep ``--fcidump`` and
``--temp_dir`` on a shared filesystem: every rank opens the FCIDUMP itself, so node-local
``/tmp`` fails on rank 1 and up.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qdc26_qcsc.cli import main  # noqa: E402

if __name__ == "__main__":
    main(phase="phase2", default_solver="sbd")
