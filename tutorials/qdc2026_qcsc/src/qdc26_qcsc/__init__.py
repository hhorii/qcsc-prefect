"""QDC 2026 QCSC session tutorial: one SQD workload, three execution backends.

Import layering, which the tests enforce:

* :mod:`qdc26_qcsc.systems` -- stdlib only.
* :mod:`qdc26_qcsc.report` -- stdlib only.
* :mod:`qdc26_qcsc.problem` -- PySCF. No Prefect, directly or transitively.
* :mod:`qdc26_qcsc.workload` -- PySCF + qiskit-addon-sqd, optionally sbd-eigensolver and
  mpi4py. No Prefect.

Prefect appears only under ``phase3_orchestrate/``. That boundary is what makes "Phase 1
runs on your laptop with no orchestrator" a checkable statement rather than a slogan.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
