"""End-to-end tests for the closed loop (small N2 active space)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from qcsc_closed_loop.closed_loop import LoopConfig, run_closed_loop
from qcsc_closed_loop.hamiltonian import load_hamiltonian, refresh_ccsd
from qcsc_closed_loop.recovery import subsample_batches, subsample_closed_shell
from qcsc_closed_loop.report import iteration_table, recovery_table, save_report
from qcsc_closed_loop.systems import get_system

N2 = get_system("n2")

requires_n2 = pytest.mark.skipif(
    not N2.fcidump_path().exists(),
    reason="data/n2_10o.fcidump is missing; regenerate it with scripts/build_n2_fcidump.py",
)


# --- subspace construction --------------------------------------------------


def test_subsample_pins_hartree_fock_and_keeps_carryover():
    norb, num_elec_a = 6, 3
    rng = np.random.default_rng(0)
    # 20 random bitstrings with the right Hamming weight in each half.
    rows = []
    for _ in range(20):
        half = np.zeros(norb, dtype=bool)
        half[rng.choice(norb, size=num_elec_a, replace=False)] = True
        other = np.zeros(norb, dtype=bool)
        other[rng.choice(norb, size=num_elec_a, replace=False)] = True
        rows.append(np.concatenate((half, other)))
    bitstrings = np.array(rows)
    probabilities = np.full(len(rows), 1 / len(rows))
    carryover = np.array([0b000111, 0b011001, 0b101010], dtype=np.int64)

    subspace = subsample_closed_shell(
        bitstrings,
        probabilities,
        carryover=carryover,
        subspace_dim=100,  # -> 10 strings
        norb=norb,
        num_elec_a=num_elec_a,
        rng=rng,
    )

    hartree_fock = (1 << num_elec_a) - 1
    assert subspace.ci_strings[0] == hartree_fock
    # HF was also in the carryover list and must not be duplicated.
    assert np.sum(subspace.ci_strings == hartree_fock) == 1
    for string in carryover[carryover != hartree_fock]:
        assert string in subspace.ci_strings
    assert len(subspace.ci_strings) == 10
    assert len(np.unique(subspace.ci_strings)) == 10
    assert subspace.dimension == 100


def test_subsample_rejects_too_small_a_subspace():
    with pytest.raises(ValueError, match="too small"):
        subsample_closed_shell(
            np.ones((1, 4), dtype=bool),
            np.ones(1),
            carryover=np.arange(10, dtype=np.int64),
            subspace_dim=4,
            norb=2,
            num_elec_a=1,
            rng=np.random.default_rng(0),
        )


# --- CCSD refresh -----------------------------------------------------------


@requires_n2
def test_refresh_ccsd_preserves_the_orbital_basis():
    """Refreshing must re-run CCSD *without* re-canonicalizing the orbitals."""
    ham = load_hamiltonian(N2.fcidump_path(), run_ccsd=True)
    refreshed = refresh_ccsd(ham)

    np.testing.assert_allclose(
        refreshed.one_body_tensor, ham.one_body_tensor, rtol=0, atol=0
    )
    assert refreshed.hf_energy == pytest.approx(ham.hf_energy, abs=1e-8)
    assert refreshed.ccsd_energy == pytest.approx(ham.ccsd_energy, abs=1e-6)


# --- the loop itself --------------------------------------------------------


@requires_n2
def test_closed_loop_runs_and_improves_on_hartree_fock(tmp_path):
    config = LoopConfig(
        system="n2",
        solver="pyscf",
        sampler="ffsim",
        shots=5_000,
        subspace_dim=900,
        max_sampling_iterations=2,
        max_recovery_iterations=2,
        n_batches=2,
        verbose=False,
    )
    result = run_closed_loop(config)

    assert len(result.records) == 2
    casci = result.system.references["casci"]
    for record in result.records:
        # Variational between the mean field and the exact active-space energy.
        assert casci - 1e-6 <= record.energy_diag <= result.hf_energy
        assert casci - 1e-6 <= record.energy_rediag <= result.hf_energy
        assert record.subspace_dim == 900
        # A sampled subspace is not spin-complete, so the singlet is only
        # approximate; a few mHa of S^2 contamination is normal at 5,000 shots.
        assert record.spin_square == pytest.approx(0.0, abs=1e-2)
    assert result.best_energy <= result.hf_energy

    # The report must be serializable and carry the trajectory.
    path = save_report(result, tmp_path / "report.json")
    payload = json.loads(path.read_text())
    assert payload["environment"]["python"]
    assert len(payload["iterations"]) == 2
    assert set(payload) >= {"config", "system", "hf_energy", "best_energy", "references"}
    assert "E_rediag" in iteration_table(result)

    # The nested loop must be visible in both the records and the tables.
    for record in result.records:
        assert 1 <= len(record.recovery) <= config.max_recovery_iterations
        for pass_ in record.recovery:
            assert len(pass_.batch_energies) == config.n_batches
            # The kept batch is the lowest-energy one, by definition.
            assert pass_.energy == min(pass_.batch_energies)
            assert pass_.batch_energies[pass_.best_batch] == pass_.energy
        # ``energy_diag`` is the best pass, which need not be the last one.
        assert record.energy_diag == min(p.energy for p in record.recovery)
    assert "E_best" in recovery_table(result)
    assert payload["iterations"][0]["recovery"][0]["batch_energies"]


@requires_n2
def test_orbital_optimization_lowers_the_energy_of_a_fixed_subspace():
    """With OO on, re-diagonalizing in the rotated basis must not be worse."""
    config = LoopConfig(
        system="n2",
        solver="pyscf",
        sampler="ffsim",
        shots=5_000,
        subspace_dim=400,  # small enough that OO has something to gain
        max_sampling_iterations=1,
        verbose=False,
    )
    result = run_closed_loop(config)
    record = result.records[0]
    assert record.energy_rediag <= record.energy_diag + 1e-8
    assert record.oo_grad_norm > 0.0


@requires_n2
def test_uniform_sampler_path_runs_without_ccsd():
    config = LoopConfig(
        system="n2",
        solver="pyscf",
        sampler="uniform",
        shots=5_000,
        subspace_dim=400,
        max_sampling_iterations=1,
        verbose=False,
    )
    result = run_closed_loop(config)
    assert len(result.records) == 1
    assert result.records[0].energy_rediag < result.hf_energy


# --- solver contract ---------------------------------------------------------


@requires_n2
def test_diagonalize_is_insensitive_to_ci_string_order():
    """The backends need sorted strings; ``diagonalize`` must guarantee that.

    Passing an unsorted list straight to ``kernel_fixed_space`` returns a
    silently wrong energy, so this is the regression test for the sort in
    ``solver.diagonalize``.
    """
    import itertools

    from qcsc_closed_loop.solver import diagonalize

    ham = load_hamiltonian(N2.fcidump_path(), run_ccsd=False)
    rng = np.random.default_rng(3)
    pool = np.array(
        [
            sum(1 << i for i in combo)
            for combo in itertools.combinations(range(N2.norb), N2.nelec_a)
        ],
        dtype=np.int64,
    )
    hartree_fock = (1 << N2.nelec_a) - 1
    chosen = rng.choice(pool[pool != hartree_fock], 29, replace=False)

    hf_first = np.concatenate(([hartree_fock], chosen))
    shuffled = hf_first.copy()
    rng.shuffle(shuffled)

    energies = [
        diagonalize(ham, strings, solver="pyscf").energy
        for strings in (np.sort(hf_first), hf_first, shuffled)
    ]
    assert energies[1] == pytest.approx(energies[0], abs=1e-10)
    assert energies[2] == pytest.approx(energies[0], abs=1e-10)


@requires_n2
def test_full_ci_space_reproduces_the_casci_reference():
    """Diagonalizing the complete determinant space must give exactly CASCI."""
    import itertools

    from qcsc_closed_loop.solver import diagonalize

    ham = load_hamiltonian(N2.fcidump_path(), run_ccsd=False)
    full = np.array(
        [
            sum(1 << i for i in combo)
            for combo in itertools.combinations(range(N2.norb), N2.nelec_a)
        ],
        dtype=np.int64,
    )
    # diagonalize() already adds the nuclear repulsion / frozen-core energy.
    result = diagonalize(ham, full, solver="pyscf")
    assert result.energy == pytest.approx(N2.references["casci"], abs=1e-7)


def test_subsample_batches_draws_independent_subspaces():
    norb, num_elec_a, n_batches = 8, 4, 4
    rng = np.random.default_rng(7)
    rows = []
    for _ in range(400):
        row = np.zeros(2 * norb, dtype=bool)
        row[rng.choice(norb, size=num_elec_a, replace=False)] = True
        row[norb + rng.choice(norb, size=num_elec_a, replace=False)] = True
        rows.append(row)
    bitstrings = np.array(rows)
    probabilities = np.full(len(rows), 1 / len(rows))
    carryover = np.array([0b00001111], dtype=np.int64)

    batches = subsample_batches(
        bitstrings,
        probabilities,
        carryover=carryover,
        subspace_dim=100,
        norb=norb,
        num_elec_a=num_elec_a,
        n_batches=n_batches,
        rng=rng,
    )
    assert len(batches) == n_batches
    for batch in batches:
        assert batch.dimension == 100
        # HF is pinned first and the carryover string is always present.
        assert batch.ci_strings[0] == 0b00001111
        assert carryover[0] in batch.ci_strings
    # The pool is much larger than the subspace, so the draws differ.
    assert len({tuple(sorted(b.ci_strings.tolist())) for b in batches}) > 1


def test_subsample_batches_rejects_a_nonpositive_batch_count():
    with pytest.raises(ValueError, match="n_batches"):
        subsample_batches(
            np.zeros((1, 4), dtype=bool),
            np.ones(1),
            carryover=np.zeros(0, dtype=np.int64),
            subspace_dim=1,
            norb=2,
            num_elec_a=1,
            n_batches=0,
            rng=np.random.default_rng(0),
        )
