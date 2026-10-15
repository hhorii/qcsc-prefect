"""Build the LUCJ circuit and sample bitstrings from it.

This variant runs entirely locally: the LUCJ circuit is simulated *exactly* with
ffsim in the fixed-particle-number subspace and sampled from the resulting
statevector.  No hardware, no transpilation, no reset mitigation -- those enter
in the mpi4py and prefect variants.  The circuit itself is built exactly as in
``algorithms/sbd/sbd/lucj.py`` so that the later phases can reuse it verbatim.

The ``uniform`` sampler draws Hamming-weight-random bitstrings instead.  It is
not a physical ansatz; it exists so that systems too large to simulate exactly
(see :attr:`qcsc_closed_loop.systems.System.exact_sim_supported`) can still be
driven through the whole pipeline.
"""

from __future__ import annotations

import numpy as np

from .hamiltonian import Hamiltonian

__all__ = [
    "interaction_pairs",
    "lucj_parameters_from_t2",
    "build_lucj_circuit",
    "sample_bitstrings",
    "statevector_bytes",
]


def interaction_pairs(norb: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Heavy-hex-friendly interaction pairs, as used by ``algorithms/sbd``.

    Same-spin orbitals interact along a line; opposite-spin orbitals interact
    on every 4th orbital, which is what the heavy-hex lattice can host without
    SWAPs.
    """
    aa_indices = [(p, p + 1) for p in range(norb - 1)]
    ab_indices = [(p, p) for p in range(0, norb, 4)]
    return aa_indices, ab_indices


def lucj_parameters_from_t2(
    t2: np.ndarray,
    *,
    norb: int,
    n_lucj_layers: int,
) -> np.ndarray:
    """Seed the LUCJ ansatz parameters from CCSD doubles amplitudes."""
    import ffsim

    aa_indices, ab_indices = interaction_pairs(norb)
    # ffsim produces n_reps blocks; we keep the last orbital rotation as the
    # final rotation, which is cheaper on hardware than a full extra layer.
    full_op = ffsim.UCJOpSpinBalanced.from_t_amplitudes(
        t2=t2,
        n_reps=n_lucj_layers + 1,
        interaction_pairs=(aa_indices, ab_indices),
    )
    truncated = ffsim.UCJOpSpinBalanced(
        diag_coulomb_mats=full_op.diag_coulomb_mats[:-1],
        orbital_rotations=full_op.orbital_rotations[:-1],
        final_orbital_rotation=full_op.orbital_rotations[-1],
    )
    return truncated.to_parameters(interaction_pairs=(aa_indices, ab_indices))


def build_lucj_circuit(
    params: np.ndarray,
    *,
    norb: int,
    nelec: tuple[int, int],
    n_lucj_layers: int,
):
    """LUCJ circuit without measurements (ready for exact simulation)."""
    import ffsim
    from qiskit.circuit import QuantumCircuit, QuantumRegister

    aa_indices, ab_indices = interaction_pairs(norb)
    qreg = QuantumRegister(2 * norb, name="q")
    circuit = QuantumCircuit(qreg)
    circuit.append(ffsim.qiskit.PrepareHartreeFockJW(norb=norb, nelec=nelec), qargs=qreg)
    ucj_op = ffsim.UCJOpSpinBalanced.from_parameters(
        params=params,
        norb=norb,
        n_reps=n_lucj_layers,
        interaction_pairs=(aa_indices, ab_indices),
        with_final_orbital_rotation=True,
    )
    circuit.append(ffsim.qiskit.UCJOpSpinBalancedJW(ucj_op=ucj_op), qargs=qreg)
    return circuit


def statevector_bytes(norb: int, nelec: tuple[int, int]) -> int:
    """complex128 statevector size in the fixed-particle-number subspace."""
    import math

    return 16 * math.comb(norb, nelec[0]) * math.comb(norb, nelec[1])


def sample_bitstrings(
    ham: Hamiltonian,
    *,
    shots: int,
    sampler: str = "ffsim",
    n_lucj_layers: int = 2,
    seed: int | np.random.Generator | None = None,
):
    """Sample measurement bitstrings.

    Returns:
        A ``qiskit.primitives.containers.BitArray`` whose bit ordering matches
        what ``qiskit_addon_sqd`` expects: the beta string occupies the left
        half of the bitstring (columns ``0:norb``) and alpha the right half.
    """
    norb = ham.num_orbitals
    nelec = ham.num_electrons

    if sampler == "uniform":
        from qiskit_addon_sqd.counts import generate_bit_array_uniform

        rand_seed = seed if isinstance(seed, (int, np.random.Generator)) else None
        return generate_bit_array_uniform(
            num_samples=shots, num_bits=2 * norb, rand_seed=rand_seed
        )

    if sampler != "ffsim":
        raise ValueError(f"Unknown sampler {sampler!r} (expected 'ffsim' or 'uniform')")

    if ham.t2 is None:
        raise ValueError(
            "The ffsim sampler needs CCSD t2 amplitudes; load the Hamiltonian "
            "with run_ccsd=True or use sampler='uniform'."
        )

    import ffsim
    from qiskit.primitives.containers import BitArray

    params = lucj_parameters_from_t2(ham.t2, norb=norb, n_lucj_layers=n_lucj_layers)
    circuit = build_lucj_circuit(
        params, norb=norb, nelec=nelec, n_lucj_layers=n_lucj_layers
    )
    state = ffsim.qiskit.final_state_vector(circuit)
    # ffsim concatenates as "s_b s_a" (alpha on the right), which is exactly
    # the convention of qiskit_addon_sqd's bitstring matrices.
    strings = ffsim.sample_state_vector(state, shots=shots, seed=seed)
    return BitArray.from_samples(strings, num_bits=2 * norb)
