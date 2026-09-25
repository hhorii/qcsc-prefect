"""Build the electronic-structure problem from a FCIDUMP. PySCF only.

RULE (enforced by ``tests/test_prefect_free.py``): this module must not import Prefect,
directly or transitively. Phase 1 of the session is advertised as "runs on your laptop,
no orchestrator, no cluster", and that is only true if the code path that builds the
Hamiltonian has no orchestration dependency. In particular do **not** reach for
``algorithms/qcsc_workflow_utility`` here -- its ``chem`` module decorates its
integral-building functions with ``@task`` and lists ``prefect`` as a hard dependency, so
importing it would quietly make Prefect a Phase 1 requirement.

We read integrals with :func:`pyscf.tools.fcidump.read` rather than ``to_scf``: no SCF is
run, ``ECORE`` is explicit instead of hidden in a synthetic ``Mole``, and the header gives
us ``NORB``/``NELEC``/``MS2`` to cross-check against the registry.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .systems import System, require_fcidump

__all__ = ["Problem", "load_problem"]


@dataclass
class Problem:
    """A second-quantized Hamiltonian in an active space, ready for SQD.

    Attributes:
        system: The registry entry this came from.
        fcidump: Path actually read (after ``<NAME>_FCIDUMP`` resolution).
        hcore: One-body tensor, ``(norb, norb)``.
        eri: Two-body tensor in chemist's notation ``(pq|rs)``, full 4-index,
            ``(norb, norb, norb, norb)``. This is the convention
            ``diagonalize_fermionic_hamiltonian`` expects.
        ecore: Core/nuclear-repulsion constant from the FCIDUMP header. Electronic
            energies from the solver must have this added to be comparable with the
            reference energies.
        norb: Spatial orbitals.
        nelec: ``(n_alpha, n_beta)``.
    """

    system: System
    fcidump: Path
    hcore: np.ndarray
    eri: np.ndarray
    ecore: float
    norb: int
    nelec: tuple[int, int]

    @property
    def num_qubits(self) -> int:
        return 2 * self.norb

    def total_energy(self, electronic_energy: float) -> float:
        """Convert a solver's electronic energy into a total energy in Hartree."""
        return float(electronic_energy) + self.ecore


def load_problem(system: System, fcidump: Path | str | None = None) -> Problem:
    """Read a FCIDUMP into a :class:`Problem`.

    Args:
        system: Registry entry; supplies the default FCIDUMP path and the expected
            ``norb``/``nelec``/``ms2`` for cross-checking.
        fcidump: Explicit override, mostly for one-off files not in the registry.

    Raises:
        SystemExit: If the file is missing, is not the file the registry was validated
            against, or has a header that disagrees with the registry -- a silent
            mismatch here produces a plausible-looking but wrong energy, so it is worth
            failing loudly.
    """
    from pyscf import ao2mo
    from pyscf.tools import fcidump as fcidump_mod

    # Existence, the download hint for fetched files, and the content checksum all live in
    # require_fcidump. The header check below is still worth doing: it is the cheap catch
    # for a file whose checksum was never pinned.
    path = require_fcidump(system, Path(fcidump) if fcidump is not None else None)

    ctx = fcidump_mod.read(str(path))
    norb = int(ctx["NORB"])
    nelec = int(ctx["NELEC"])
    ms2 = int(ctx["MS2"])

    mismatches = [
        f"{key}: header={got} registry={want}"
        for key, got, want in (
            ("NORB", norb, system.norb),
            ("NELEC", nelec, system.nelec),
            ("MS2", ms2, system.ms2),
        )
        if got != want
    ]
    if mismatches:
        raise SystemExit(
            f"FCIDUMP header does not match the {system.name!r} registry entry "
            f"({path}):\n  " + "\n  ".join(mismatches) + "\n"
            "Either the file is for a different active space, or systems.py is stale."
        )

    hcore = np.asarray(ctx["H1"])
    # H2 arrives in 8-fold-packed form; restore(1, ...) expands it to the full 4-index
    # chemist's-notation array that qiskit-addon-sqd wants.
    eri = ao2mo.restore(1, ctx["H2"], norb)

    return Problem(
        system=system,
        fcidump=path,
        hcore=hcore,
        eri=eri,
        ecore=float(ctx["ECORE"]),
        norb=norb,
        nelec=(system.nelec_a, system.nelec_b),
    )
