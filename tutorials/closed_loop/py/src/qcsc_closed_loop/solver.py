"""Eigensolver abstraction: SBD (native) or PySCF selected-CI.

Both backends expose the same ``solve_sci_batch(ci_strings, one_body_tensor,
two_body_tensor, norb, nelec, ...)`` signature and return
``qiskit_addon_sqd.fermion.SCIResult`` objects, so the loop body does not care
which one is in use:

* ``"sbd"``   -- ``sbd-eigensolver`` (TPB Davidson, MPI/OpenMP).  This is what
  the mpi4py and prefect variants run at scale.  No prebuilt wheels: it needs MPI, BLAS and OpenMP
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

__all__ = [
    "DiagonalizationResult",
    "available_solvers",
    "diagonalize",
    "diagonalize_batches",
    "best_batch",
]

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


def diagonalize_batches(
    ham: Hamiltonian,
    batches,
    *,
    solver: str = "pyscf",
    carryover_threshold: float = 1e-4,
    spin_sq: float | None = None,
    **solver_kwargs,
) -> list[DiagonalizationResult]:
    """Diagonalize ``ham`` in several determinant subspaces.

    ``batches`` is a sequence of alpha CI-string arrays, one per batch; the
    closed-shell assumption means the same set is used for both spins, so batch
    ``i`` spans ``batches[i]`` x ``batches[i]``.

    All batches go to the backend in a single ``solve_sci_batch`` call. PySCF
    walks them sequentially; SBD distributes them over MPI ranks, which is the
    whole reason the batch list is handed down rather than looped over here.
    """
    # Both backends must be handed the CI strings in ascending order.
    # ``pyscf.fci.selected_ci.kernel_fixed_space`` addresses determinants by
    # binary search and returns a silently wrong energy for an unsorted list --
    # it is not even an upper bound (a shuffled full-CI space came out 60 mHa
    # *below* the exact energy). SBD sorts internally, so sorting here makes the
    # two backends agree. ``np.unique`` sorts and removes duplicates in one go.
    sorted_batches = [np.unique(np.asarray(b, dtype=np.int64)) for b in batches]
    if not sorted_batches:
        raise ValueError("diagonalize_batches was given no batches")

    results = _solve_batch(
        solver,
        ci_strings=[(b, b) for b in sorted_batches],
        one_body_tensor=np.asarray(ham.one_body_tensor, dtype=float),
        two_body_tensor=np.asarray(ham.two_body_tensor, dtype=float),
        norb=ham.num_orbitals,
        nelec=ham.num_electrons,
        spin_sq=spin_sq,
        **solver_kwargs,
    )

    out = []
    for ci_strings, result in zip(sorted_batches, results):
        sci_state = result.sci_state
        occ_a, occ_b = sci_state.orbital_occupancies()
        out.append(
            DiagonalizationResult(
                energy=float(result.energy) + float(ham.nuclear_repulsion_energy),
                rdm1=np.asarray(sci_state.rdm(rank=1, spin_summed=True), dtype=float),
                rdm2=np.asarray(sci_state.rdm(rank=2, spin_summed=True), dtype=float),
                occupancies=(
                    np.asarray(occ_a, dtype=float),
                    np.asarray(occ_b, dtype=float),
                ),
                carryover=_significant_strings(
                    sci_state, threshold=carryover_threshold
                ),
                subspace_dim=int(len(ci_strings) ** 2),
                spin_square=float(sci_state.spin_square()),
            )
        )
    return out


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

    Convenience wrapper around :func:`diagonalize_batches` for a single batch.
    """
    return diagonalize_batches(
        ham,
        [ci_strings],
        solver=solver,
        carryover_threshold=carryover_threshold,
        spin_sq=spin_sq,
        **solver_kwargs,
    )[0]


def best_batch(results) -> tuple[int, DiagonalizationResult]:
    """Index and result of the lowest-energy batch.

    Every batch is a variational estimate in its own subspace, so the lowest
    energy is the best one -- that is what makes "run several batches and keep
    the best" a sound thing to do rather than cherry-picking noise.
    """
    index = int(min(range(len(results)), key=lambda i: results[i].energy))
    return index, results[index]


def _significant_strings(sci_state, *, threshold: float) -> np.ndarray:
    """Alpha CI strings whose total weight exceeds ``threshold``.

    These are carried into the next iteration's subspace so that important
    determinants survive resampling.
    """
    amplitudes = np.asarray(sci_state.amplitudes)
    weights = np.sum(np.abs(amplitudes) ** 2, axis=1)
    keep = weights >= threshold
    return np.asarray(sci_state.ci_strs_a, dtype=np.int64)[keep]
