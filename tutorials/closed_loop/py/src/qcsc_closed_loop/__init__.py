"""Closed-loop SQD + orbital optimization tutorial (single-process Python).

See ``README.md``.  The loop itself is :func:`qcsc_closed_loop.run_closed_loop`.
"""

from .closed_loop import ClosedLoopResult, IterationRecord, LoopConfig, run_closed_loop
from .hamiltonian import Hamiltonian, load_hamiltonian, refresh_ccsd
from .orbital_opt import OrbitalOptResult, optimize_orbitals, rotate_hamiltonian
from .report import iteration_table, plot_trajectory, save_report
from .solver import available_solvers, diagonalize
from .systems import SYSTEMS, System, get_system, list_systems

__all__ = [
    "ClosedLoopResult",
    "Hamiltonian",
    "IterationRecord",
    "LoopConfig",
    "OrbitalOptResult",
    "SYSTEMS",
    "System",
    "available_solvers",
    "diagonalize",
    "get_system",
    "iteration_table",
    "list_systems",
    "load_hamiltonian",
    "optimize_orbitals",
    "plot_trajectory",
    "refresh_ccsd",
    "rotate_hamiltonian",
    "run_closed_loop",
    "save_report",
]
