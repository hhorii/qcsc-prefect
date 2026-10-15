"""Tests for the fixed-RDM orbital optimization."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg

from qcsc_closed_loop.hamiltonian import Hamiltonian
from qcsc_closed_loop.orbital_opt import (
    _objective,
    _skew,
    energy_from_rdms,
    optimize_orbitals,
    rotate_hamiltonian,
    rotate_one_body,
    rotate_two_body,
)

NORB = 5


def _random_hamiltonian(rng: np.random.Generator) -> Hamiltonian:
    h1 = rng.normal(size=(NORB, NORB))
    h1 = h1 + h1.T
    # Build h2 with the permutation symmetries of a real (pq|rs) integral.
    a = rng.normal(size=(NORB, NORB, NORB))
    h2 = np.einsum("pqx,rsx->pqrs", a, a)
    h2 = h2 + h2.transpose(1, 0, 3, 2)
    return Hamiltonian(
        one_body_tensor=h1,
        two_body_tensor=h2,
        nuclear_repulsion_energy=0.7,
        num_orbitals=NORB,
        num_electrons=(2, 2),
    )


def _random_rdms(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    g1 = rng.normal(size=(NORB, NORB))
    g1 = g1 + g1.T
    b = rng.normal(size=(NORB, NORB, NORB))
    g2 = np.einsum("pqx,rsx->pqrs", b, b)
    g2 = g2 + g2.transpose(1, 0, 3, 2)
    return g1, g2


def test_rotating_hamiltonian_and_rdms_are_equivalent():
    """Rotating the integrals one way must equal rotating the RDMs the other."""
    rng = np.random.default_rng(0)
    ham = _random_hamiltonian(rng)
    g1, g2 = _random_rdms(rng)
    u = scipy.linalg.expm(_skew(0.3 * rng.normal(size=NORB * (NORB - 1) // 2), NORB))

    rotated = rotate_hamiltonian(ham, u)
    e_integrals = energy_from_rdms(
        rotated.one_body_tensor,
        rotated.two_body_tensor,
        ham.nuclear_repulsion_energy,
        g1,
        g2,
    )
    e_rdms = energy_from_rdms(
        ham.one_body_tensor,
        ham.two_body_tensor,
        ham.nuclear_repulsion_energy,
        rotate_one_body(g1, u.T),
        rotate_two_body(g2, u.T),
    )
    assert e_integrals == pytest.approx(e_rdms, rel=0, abs=1e-10)


def test_objective_matches_rotated_hamiltonian_energy():
    rng = np.random.default_rng(1)
    ham = _random_hamiltonian(rng)
    g1, g2 = _random_rdms(rng)
    x = 0.25 * rng.normal(size=NORB * (NORB - 1) // 2)

    energy, _ = _objective(
        x,
        ham.one_body_tensor,
        ham.two_body_tensor,
        ham.nuclear_repulsion_energy,
        g1,
        g2,
        NORB,
    )
    rotated = rotate_hamiltonian(ham, scipy.linalg.expm(_skew(x, NORB)))
    expected = energy_from_rdms(
        rotated.one_body_tensor,
        rotated.two_body_tensor,
        ham.nuclear_repulsion_energy,
        g1,
        g2,
    )
    assert energy == pytest.approx(expected, rel=0, abs=1e-10)


def test_analytic_gradient_matches_finite_differences():
    rng = np.random.default_rng(2)
    ham = _random_hamiltonian(rng)
    g1, g2 = _random_rdms(rng)
    n_params = NORB * (NORB - 1) // 2
    x = 0.1 * rng.normal(size=n_params)
    args = (
        ham.one_body_tensor,
        ham.two_body_tensor,
        ham.nuclear_repulsion_energy,
        g1,
        g2,
        NORB,
    )

    _, grad = _objective(x, *args)
    step = 1e-6
    numeric = np.empty_like(grad)
    for i in range(n_params):
        plus, minus = x.copy(), x.copy()
        plus[i] += step
        minus[i] -= step
        numeric[i] = (_objective(plus, *args)[0] - _objective(minus, *args)[0]) / (2 * step)

    np.testing.assert_allclose(grad, numeric, rtol=1e-5, atol=1e-6)


def test_repeated_steps_converge_to_a_stationary_basis():
    """Alternating rotate/optimize must lower the energy monotonically to a
    stationary point (where the gradient at the identity vanishes)."""
    rng = np.random.default_rng(3)
    ham = _random_hamiltonian(rng)
    g1, g2 = _random_rdms(rng)

    energies, grad_norms = [], []
    for _ in range(60):
        result = optimize_orbitals(ham, g1, g2, trust_radius=0.5, maxiter=500)
        energies.append(result.energy_initial)
        grad_norms.append(result.grad_norm_initial)
        ham = rotate_hamiltonian(ham, result.orbital_rotation)

    assert energies == sorted(energies, reverse=True)
    assert grad_norms[-1] < 1e-3
    assert grad_norms[-1] < grad_norms[0]


def test_trust_radius_bounds_the_step():
    rng = np.random.default_rng(4)
    ham = _random_hamiltonian(rng)
    g1, g2 = _random_rdms(rng)
    result = optimize_orbitals(ham, g1, g2, trust_radius=0.05, maxiter=200)
    assert result.max_step <= 0.05 + 1e-12
    assert result.energy_final <= result.energy_initial
