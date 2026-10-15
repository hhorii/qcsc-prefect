"""Eigensolver abstraction: SBD (native) or PySCF selected-CI.

Both backends expose the same ``solve_sci_batch(ci_strings, one_body_tensor,
two_body_tensor, norb, nelec, ...)`` signature and return
``qiskit_addon_sqd.fermion.SCIResult`` objects, so the loop body does not care
which one is in use:

* ``"sbd"``   -- ``sbd-eigensolver`` (TPB Davidson, MPI/OpenMP).  This is what
  Phases 2/3 run at scale.  No prebuilt wheels: it needs MPI, BLAS and OpenMP
  at build time (see the README).
* ``"pyscf"`` -- ``qiskit_addon_sqd.fermion.solve_sci_batch``, i.e. PySCF's
  ``selected_ci``.  Always available, and the default for the tutorial.

Because orbital optimization changes the integrals on every iteration we always
hand the solver *tensors* rather than a FCIDUMP path.

Energy convention: both backends return the electronic energy only, so the
nuclear repulsion (``ECORE``) is added here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hamiltonian import Hamiltonian

__all__ = ["DiagonalizationResult", "available_solvers", "diagonalize"]

SOLVERS = ("pyscf", "sbd")


@dataclass(frozen=True)
class DiagonalizationResult:
    """Ground state in one determinant subspace."""

    #: Total energy, nuclear repulsion included.
    energy: float
    #: Spin-summed one-body RDM, ``<p^ q>``.
    rdm1: np.ndarray
    #: Spin-summed two-body RDM in chemist ordering, ``<p^ q r^ s>``.
    rdm2: np.ndarray
    #: Per-spin average orbital occupancies, fed back into configuration recovery.
    occupancies: tuple[np.ndarray, np.ndarray]
    #: CI strings that carry significant weight; kept for the next iteration.
    carryover: np.ndarray
    subspace_dim: int
    spin_square: float


def available_solvers() -> dict[str, str]:
    """Map solver name -> status string (for ``scripts/check_env.py``)."""
    status = {}
    try:
        import qiskit_addon_sqd  # noqa: F401

        status["pyscf"] = "available"
    except ImportError as exc:
        status["pyscf"] = f"unavailable: {exc}"
    try:
        import sbd

        if getattr(sbd, "sbd_solver", None) is None:
            status["sbd"] = "imported, but sbd.sbd_solver is unavailable"
        else:
            status["sbd"] = "available"
    except Exception as exc:  # the native extension can fail in many ways
        status["sbd"] = f"unavailable: {type(exc).__name__}: {exc}"
    return status


def _solve_batch(solver: str, **kwargs):
    if solver == "pyscf":
        from qiskit_addon_sqd.fermion import solve_sci_batch

        return solve_sci_batch(**kwargs)
    if solver == "sbd":
        import sbd

        if getattr(sbd, "sbd_solver", None) is None:
            raise RuntimeError(
                "sbd is importable but sbd.sbd_solver is not; install "
                "sbd-eigensolver with its notebook dependencies."
            )
        return sbd.sbd_solver.solve_sci_batch(**kwargs)
    raise ValueError(f"Unknown solver {solver!r} (expected one of {SOLVERS})")


def diagonalize(
    ham: Hamiltonian,
    ci_strings: np.ndarray,
    *,
    solver: str = "pyscf",
    carryover_threshold: float = 1e-4,
    spin_sq: float | None = None,
    **solver_kwargs,
) -> DiagonalizationResult:
    """Diagonalize ``ham`` in the subspace spanned by ``ci_strings`` x ``ci_strings``.

    Closed shell only: the same CI-string set is used for both spins.
    """
    # Both backends must be handed the CI strings in ascending order.
    # ``pyscf.fci.selected_ci.kernel_fixed_space`` addresses determinants by
    # binary search and returns a silently wrong energy for an unsorted list --
    # it is not even an upper bound (a shuffled full-CI space came out 60 mHa
    # *below* the exact energy). SBD sorts internally, so sorting here makes the
    # two backends agree. ``np.unique`` sorts and removes duplicates in one go.
    ci_strings = np.unique(np.asarray(ci_strings, dtype=np.int64))
    results = _solve_batch(
        solver,
        ci_strings=[(ci_strings, ci_strings)],
        one_body_tensor=np.asarray(ham.one_body_tensor, dtype=float),
        two_body_tensor=np.asarray(ham.two_body_tensor, dtype=float),
        norb=ham.num_orbitals,
        nelec=ham.num_electrons,
        spin_sq=spin_sq,
        **solver_kwargs,
    )
    result = results[0]
    sci_state = result.sci_state

    rdm1 = np.asarray(sci_state.rdm(rank=1, spin_summed=True), dtype=float)
    rdm2 = np.asarray(sci_state.rdm(rank=2, spin_summed=True), dtype=float)
    occ_a, occ_b = sci_state.orbital_occupancies()

    return DiagonalizationResult(
        energy=float(result.energy) + float(ham.nuclear_repulsion_energy),
        rdm1=rdm1,
        rdm2=rdm2,
        occupancies=(np.asarray(occ_a, dtype=float), np.asarray(occ_b, dtype=float)),
        carryover=_significant_strings(sci_state, threshold=carryover_threshold),
        subspace_dim=int(len(ci_strings) ** 2),
        spin_square=float(sci_state.spin_square()),
    )


def _significant_strings(sci_state, *, threshold: float) -> np.ndarray:
    """Alpha CI strings whose total weight exceeds ``threshold``.

    These are carried into the next iteration's subspace so that important
    determinants survive resampling.
    """
    amplitudes = np.asarray(sci_state.amplitudes)
    weights = np.sum(np.abs(amplitudes) ** 2, axis=1)
    keep = weights >= threshold
    return np.asarray(sci_state.ci_strs_a, dtype=np.int64)[keep]
