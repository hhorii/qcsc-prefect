"""Configuration recovery, post-selection and subspace construction.

This is the classical glue between sampling and diagonalization:

1. **recover**: bit flips that violate particle number are repaired using the
   average orbital occupancies from the previous iteration
   (``qiskit_addon_sqd.configuration_recovery.recover_configurations``).
2. **post-select**: keep only bitstrings with the right Hamming weight per spin.
3. **subsample**: draw a set of alpha CI strings whose Cartesian product with
   itself spans the determinant subspace to diagonalize.

Step 3 follows ``algorithms/sbd/sbd/sqd.py::subsample_close_shell``: the
Hartree-Fock determinant is pinned at index 0, and the carryover strings from the previous iteration are always
included so the subspace cannot lose the determinants that mattered.  We only
handle the closed-shell case here, so the same string set is used for both
spins.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "Subspace",
    "recover_and_postselect",
    "subsample_closed_shell",
    "subsample_batches",
]


@dataclass(frozen=True)
class Subspace:
    """One determinant subspace, plus the statistics used to build it."""

    ci_strings: np.ndarray
    #: Number of post-selected samples the subspace was drawn from.
    num_postselected: int
    #: Number of distinct CI strings available in the candidate pool.
    num_unique: int
    #: How many of the strings came from the previous iteration.
    num_carryover: int

    @property
    def dimension(self) -> int:
        return len(self.ci_strings) ** 2


def recover_and_postselect(
    bit_array,
    *,
    num_elec_a: int,
    num_elec_b: int,
    avg_occupancies: tuple[np.ndarray, np.ndarray],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Recover particle number, then post-select on Hamming weight."""
    from qiskit_addon_sqd.configuration_recovery import recover_configurations
    from qiskit_addon_sqd.counts import bit_array_to_arrays
    from qiskit_addon_sqd.fermion import postselect_by_hamming_right_and_left

    raw_bitstrings, raw_probs = bit_array_to_arrays(bit_array)
    bitstrings, probs = recover_configurations(
        bitstring_matrix=raw_bitstrings,
        probabilities=raw_probs,
        avg_occupancies=avg_occupancies,
        num_elec_a=num_elec_a,
        num_elec_b=num_elec_b,
        rand_seed=rng,
    )
    # Returns the surviving bitstrings with probabilities renormalized to one.
    bitstrings, probs = postselect_by_hamming_right_and_left(
        bitstrings, probs, hamming_right=num_elec_a, hamming_left=num_elec_b
    )
    if len(bitstrings) == 0:
        raise RuntimeError(
            "Post-selection removed every sample. Check the occupancies handed "
            "to configuration recovery, or increase the number of shots."
        )
    return bitstrings, probs


def subsample_closed_shell(
    bitstring_matrix: np.ndarray,
    probabilities: np.ndarray,
    *,
    carryover: np.ndarray,
    subspace_dim: int,
    norb: int,
    num_elec_a: int,
    rng: np.random.Generator,
) -> Subspace:
    """Build the alpha CI-string set spanning a subspace of size ``subspace_dim``.

    The returned strings are *not* sorted -- Hartree-Fock comes first, then the
    carryover strings, then the new draws, which makes the composition of the
    subspace readable. ``solver.diagonalize`` sorts them before diagonalizing,
    which it must (see its comment).

    Args:
        bitstring_matrix: post-selected bitstrings, columns ``0:norb`` beta and
            ``norb:2*norb`` alpha.
        probabilities: sampling weights for those bitstrings (normalized).
        carryover: CI strings (integers) to retain unconditionally.
        subspace_dim: target dimension; the number of strings drawn is
            ``sqrt(subspace_dim)``.
        norb: number of spatial orbitals (must be < 64 to fit in int64).
        num_elec_a: number of alpha electrons, used to build the HF string.
        rng: random generator.
    """
    if norb >= 64:
        raise ValueError(f"norb={norb} does not fit in a 64-bit CI string")

    num_postselected = int(bitstring_matrix.shape[0])
    # The Hartree-Fock string looks like 0b0...011111.
    hartree_fock = (1 << num_elec_a) - 1

    # Accumulate the alpha and beta halves column-wise into integers.
    weights = 2 ** np.arange(norb - 1, -1, -1, dtype=np.int64)
    ci_strs_b = bitstring_matrix[:, :norb].astype(np.int64) @ weights
    ci_strs_a = bitstring_matrix[:, norb:].astype(np.int64) @ weights

    # Closed shell: pool the alpha and beta strings into a single candidate set.
    candidates = np.concatenate((ci_strs_a, ci_strs_b))
    weights_pooled = np.tile(probabilities, 2) / 2.0
    unique, inverse = np.unique(candidates, return_inverse=True)
    probs = np.bincount(inverse, weights=weights_pooled, minlength=len(unique))
    num_unique = int(len(unique))

    carryover = np.asarray(carryover, dtype=np.int64).ravel()
    carryover = carryover[carryover != hartree_fock]

    n_target = int(np.sqrt(subspace_dim))
    num_new = n_target - len(carryover) - 1
    if num_new < 0:
        raise ValueError(
            f"subspace_dim={subspace_dim} is too small to hold "
            f"{len(carryover)} carryover strings plus Hartree-Fock."
        )

    # Never draw HF or a carryover string twice: the subspace dimension must be
    # the one the user asked for.
    pool_mask = (unique != hartree_fock) & ~np.isin(unique, carryover)
    pool, pool_probs = unique[pool_mask], probs[pool_mask]
    if len(pool) > num_new:
        new_strings = rng.choice(
            pool, size=num_new, replace=False, p=pool_probs / pool_probs.sum()
        )
    else:
        new_strings = pool

    ci_strings = np.concatenate(
        ([hartree_fock], carryover, new_strings), dtype=np.int64
    )
    return Subspace(
        ci_strings=ci_strings,
        num_postselected=num_postselected,
        num_unique=num_unique,
        num_carryover=int(len(carryover)),
    )


def subsample_batches(
    bitstring_matrix: np.ndarray,
    probabilities: np.ndarray,
    *,
    carryover: np.ndarray,
    subspace_dim: int,
    norb: int,
    num_elec_a: int,
    n_batches: int,
    rng: np.random.Generator,
) -> list[Subspace]:
    """Draw ``n_batches`` independent subspaces from the same post-selected pool.

    This is the canonical SQD batching pattern: every batch is an independent
    draw, all of them are diagonalized, and the lowest energy wins. Each batch
    is variational in its own subspace, so taking the minimum is sound -- more
    batches simply means more chances that one of them captures the important
    determinants.

    The batches share the HF reference and the carryover strings by
    construction; they differ in the new draws. If the pool is barely larger
    than ``subspace_dim`` the draws exhaust it and the batches come out
    identical -- harmless, but it means batching buys nothing until there are
    more unique configurations than the subspace can hold.
    """
    if n_batches < 1:
        raise ValueError(f"n_batches must be >= 1, got {n_batches}")
    return [
        subsample_closed_shell(
            bitstring_matrix,
            probabilities,
            carryover=carryover,
            subspace_dim=subspace_dim,
            norb=norb,
            num_elec_a=num_elec_a,
            rng=rng,
        )
        for _ in range(n_batches)
    ]
