"""Orbital optimization (RHF / spin-restricted) with the RDMs held fixed.

This is the orbital half of a two-step MCSCF: the CI step is the SQD
diagonalization, and here we look for the orbital rotation
``U = exp(skew(x))`` that minimizes

    E(U) = E_nuc + Tr[(U^T h1 U) g1] + 1/2 sum_pqrs (U^T h2 U)_pqrs g2_pqrs

with the one- and two-body RDMs ``g1``/``g2`` frozen at the values measured in
the current iteration.  Because the RDMs are frozen (and, coming from a sampled
subspace, noisy), the minimized value of this objective is *not* variational:
it can drop below the true energy.  The honest number is therefore obtained by
re-diagonalizing in the rotated basis -- see :mod:`qcsc_closed_loop.closed_loop`.
To keep the step inside the region where the fixed-RDM model is trustworthy we
bound every rotation parameter by ``trust_radius``.

A full-featured version of this (UHF, JAX gradients, self-consistent macro
iterations) lives in ``qcsc_workflow_utility.orbital_opt`` on the
``ylt/feature/cr-oo-in-cc-out`` branch; this module is deliberately the
smallest RHF-only implementation that makes the tutorial's point.

Conventions
-----------
``h2``/``g2`` both use PySCF's chemist ordering, i.e. ``h2[p, q, r, s]`` is
``(pq|rs)`` and ``g2[p, q, r, s] = <p^ q r^ s>`` (spin-summed), so that
``E = E_nuc + sum h1*g1 + 0.5 * sum h2*g2``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg
import scipy.optimize

from .hamiltonian import Hamiltonian

__all__ = [
    "OrbitalOptResult",
    "optimize_orbitals",
    "rotate_one_body",
    "rotate_two_body",
    "rotate_hamiltonian",
    "energy_from_rdms",
]


# --- rotation helpers -------------------------------------------------------


def rotate_one_body(h1: np.ndarray, u: np.ndarray) -> np.ndarray:
    return u.T @ h1 @ u


def rotate_two_body(h2: np.ndarray, u: np.ndarray) -> np.ndarray:
    return np.einsum("pP,qQ,pqrs,rR,sS->PQRS", u, u, h2, u, u, optimize="greedy")


def rotate_hamiltonian(ham: Hamiltonian, u: np.ndarray) -> Hamiltonian:
    """Return ``ham`` expressed in the orbital basis rotated by ``u``.

    ``t2`` and ``initial_occupancy`` are *not* rotated: they belong to the old
    basis and must be regenerated (``closed_loop``'s ``--refresh-cc``).
    """
    return ham.replace(
        one_body_tensor=np.ascontiguousarray(rotate_one_body(ham.one_body_tensor, u)),
        two_body_tensor=np.ascontiguousarray(rotate_two_body(ham.two_body_tensor, u)),
    )


def _skew(x: np.ndarray, norb: int) -> np.ndarray:
    k = np.zeros((norb, norb))
    rows, cols = np.triu_indices(norb, k=1)
    k[rows, cols] = x
    return k - k.T


def _skew_to_params(k: np.ndarray) -> np.ndarray:
    rows, cols = np.triu_indices(k.shape[0], k=1)
    return k[rows, cols] - k[cols, rows]


# --- objective --------------------------------------------------------------


def energy_from_rdms(
    h1: np.ndarray,
    h2: np.ndarray,
    e_nuc: float,
    rdm1: np.ndarray,
    rdm2: np.ndarray,
) -> float:
    e1 = float(np.einsum("pq,pq->", h1, rdm1))
    e2 = 0.5 * float(np.einsum("pqrs,pqrs->", h2, rdm2))
    return e_nuc + e1 + e2


def _energy_and_u_gradient(
    h1: np.ndarray,
    h2: np.ndarray,
    e_nuc: float,
    rdm1: np.ndarray,
    rdm2: np.ndarray,
    u: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Energy and ``dE/dU`` for ``E(U) = E_nuc + Tr[h1 (U g1 U^T)] + ...``.

    The rotation is pushed onto the RDMs, which is equivalent to rotating the
    integrals by ``U^T . U`` and lets us write the gradient in closed form.
    """
    d1 = u @ rdm1 @ u.T
    d2 = np.einsum("pP,qQ,PQRS,rR,sS->pqrs", u, u, rdm2, u, u, optimize="greedy")
    energy = e_nuc + float(np.einsum("pq,pq->", h1, d1)) + 0.5 * float(
        np.einsum("pqrs,pqrs->", h2, d2)
    )

    # One-body: d/dU Tr[h1 U g1 U^T] = 2 h1 U g1   (h1, g1 symmetric)
    grad = 2.0 * (h1 @ u @ rdm1)

    # Two-body: one term per U factor.  We do not assume more symmetry of
    # h2/g2 than they actually have, so all four contractions are written out.
    uu = (u, u)
    g = np.einsum("pqrs,PQRS,qQ,rR,sS->pP", h2, rdm2, *uu, u, optimize="greedy")
    g += np.einsum("pqrs,PQRS,pP,rR,sS->qQ", h2, rdm2, *uu, u, optimize="greedy")
    g += np.einsum("pqrs,PQRS,pP,qQ,sS->rR", h2, rdm2, *uu, u, optimize="greedy")
    g += np.einsum("pqrs,PQRS,pP,qQ,rR->sS", h2, rdm2, *uu, u, optimize="greedy")
    grad += 0.5 * g

    return energy, grad


def _objective(
    x: np.ndarray,
    h1: np.ndarray,
    h2: np.ndarray,
    e_nuc: float,
    rdm1: np.ndarray,
    rdm2: np.ndarray,
    norb: int,
) -> tuple[float, np.ndarray]:
    k = _skew(x, norb)
    u = scipy.linalg.expm(k)
    energy, grad_u = _energy_and_u_gradient(h1, h2, e_nuc, rdm1, rdm2, u)
    # Reverse-mode through expm: <G, L(K, E)> = <L(K^T, G), E>.
    _, grad_k = scipy.linalg.expm_frechet(k.T, grad_u, compute_expm=True)
    return energy, _skew_to_params(grad_k)


# --- driver -----------------------------------------------------------------


@dataclass(frozen=True)
class OrbitalOptResult:
    """Outcome of one orbital step."""

    #: Orbital rotation to apply to the integrals (see :func:`rotate_hamiltonian`).
    orbital_rotation: np.ndarray
    #: Fixed-RDM energy before the rotation (equals the input diagonalization energy).
    energy_initial: float
    #: Fixed-RDM energy after the rotation -- *not* variational, do not quote it.
    energy_final: float
    #: Norm of dE/dx at the identity: how far the current basis is from stationary.
    grad_norm_initial: float
    #: Norm of dE/dx at the solution.
    grad_norm_final: float
    #: Largest absolute rotation parameter (compare against the trust radius).
    max_step: float
    n_iterations: int
    converged: bool
    message: str

    @property
    def energy_lowering(self) -> float:
        return self.energy_final - self.energy_initial


def optimize_orbitals(
    ham: Hamiltonian,
    rdm1: np.ndarray,
    rdm2: np.ndarray,
    *,
    trust_radius: float = 0.2,
    maxiter: int = 200,
    gtol: float = 1e-6,
    method: str = "L-BFGS-B",
) -> OrbitalOptResult:
    """Find the orbital rotation minimizing the fixed-RDM energy.

    Args:
        ham: Hamiltonian providing ``one_body_tensor``/``two_body_tensor``.
        rdm1: Spin-summed one-body RDM, ``<p^ q>``.
        rdm2: Spin-summed two-body RDM in chemist ordering (see module docstring).
        trust_radius: Bound on each rotation parameter.  Keeps the step inside
            the region where the frozen RDMs are a sensible model.
        maxiter: Maximum optimizer iterations.
        gtol: Gradient tolerance handed to the optimizer.
        method: Any ``scipy.optimize.minimize`` method supporting bounds.
    """
    norb = ham.num_orbitals
    h1 = np.asarray(ham.one_body_tensor, dtype=float)
    h2 = np.asarray(ham.two_body_tensor, dtype=float)
    rdm1 = np.asarray(rdm1, dtype=float)
    rdm2 = np.asarray(rdm2, dtype=float)
    e_nuc = float(ham.nuclear_repulsion_energy)

    n_params = norb * (norb - 1) // 2
    x0 = np.zeros(n_params)
    args = (h1, h2, e_nuc, rdm1, rdm2, norb)

    e_initial, g_initial = _objective(x0, *args)
    if n_params == 0:
        return OrbitalOptResult(
            orbital_rotation=np.eye(norb),
            energy_initial=e_initial,
            energy_final=e_initial,
            grad_norm_initial=0.0,
            grad_norm_final=0.0,
            max_step=0.0,
            n_iterations=0,
            converged=True,
            message="single orbital: nothing to rotate",
        )

    result = scipy.optimize.minimize(
        _objective,
        x0,
        args=args,
        jac=True,
        method=method,
        bounds=[(-trust_radius, trust_radius)] * n_params,
        # ftol must be disabled: L-BFGS-B's relative-f criterion is meaningless
        # here because the total energy is ~100 Ha while the orbital step is
        # worth micro-Hartrees, so the default ftol stops after one step.
        options={"maxiter": maxiter, "gtol": gtol, "ftol": 0.0},
    )

    x = np.asarray(result.x, dtype=float)
    e_final, g_final = _objective(x, *args)
    if e_final > e_initial:
        # Refuse a step that does not lower the model energy at all.
        x = x0
        e_final, g_final = e_initial, g_initial

    return OrbitalOptResult(
        orbital_rotation=scipy.linalg.expm(_skew(x, norb)),
        energy_initial=float(e_initial),
        energy_final=float(e_final),
        grad_norm_initial=float(np.linalg.norm(g_initial)),
        grad_norm_final=float(np.linalg.norm(g_final)),
        max_step=float(np.max(np.abs(x))) if n_params else 0.0,
        n_iterations=int(result.nit),
        converged=bool(result.success),
        message=str(result.message),
    )
