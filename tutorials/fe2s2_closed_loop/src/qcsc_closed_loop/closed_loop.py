"""The closed loop: sample -> recover -> diagonalize -> optimize orbitals -> rotate.

This is the Phase-1 simplification of ``algorithms/sbd/sbd/main.py``.  Two
differences from that flow:

* **No LUCJ parameter optimization**, hence no walkers and no differential
  evolution.  The circuit is always seeded from CCSD amplitudes.
* **Orbital optimization instead**: every iteration ends by rotating the
  orbital basis to lower the energy of the RDMs we just measured.

One iteration:

1. ``sample``    -- LUCJ circuit from ``t2``, simulated exactly with ffsim.
2. ``recover``   -- configuration recovery with the previous iteration's
   occupancies, then post-selection on Hamming weight.
3. ``subsample`` -- build the determinant subspace (Hartree-Fock pinned at
   index 0, carryover strings always kept).
4. ``diag``      -- selected-CI ground state -> ``E_diag``, RDMs, occupancies.
5. ``OO``        -- fixed-RDM orbital rotation ``U``.
6. ``rotate``    -- rotate the integrals by ``U``, re-diagonalize the *same*
   subspace in the new basis (``E_rediag``), and **accept the rotation only if
   that energy actually improved**.  On acceptance the trust radius grows and
   CCSD is re-run so the next circuit is seeded in the new basis; on rejection
   the old basis is kept and the trust radius is halved.

``E_rediag`` is the energy we quote: the fixed-RDM objective value ``E_oo`` is
not variational and can dip below the true energy, whereas re-diagonalizing in
the rotated basis is an honest variational estimate.

The accept/reject test is what makes the loop safe.  With RDMs measured in a
small sampled subspace the fixed-RDM model is noisy and essentially always asks
for a step as large as the trust radius allows; taken unconditionally, those
steps keep moving the orbital basis and so keep invalidating the carryover
determinants accumulated in the previous basis -- the loop then wanders instead
of descending.  Gating on the re-diagonalized energy turns this into an
ordinary trust-region iteration: progress is monotone by construction, and the
trust radius shrinking to zero is the signal that the basis has converged.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .hamiltonian import Hamiltonian, load_hamiltonian, refresh_ccsd
from .orbital_opt import optimize_orbitals, rotate_hamiltonian
from .recovery import recover_and_postselect, subsample_closed_shell
from .sampling import sample_bitstrings, statevector_bytes
from .solver import diagonalize
from .systems import System, get_system

__all__ = ["LoopConfig", "IterationRecord", "ClosedLoopResult", "run_closed_loop"]


@dataclass
class LoopConfig:
    """Everything that controls one closed-loop run."""

    system: str = "n2"
    solver: str = "pyscf"
    sampler: str = "ffsim"
    shots: int = 100_000
    subspace_dim: int = 10_000
    n_lucj_layers: int = 2
    max_iterations: int = 5
    energy_tol: float = 1e-5
    grad_tol: float = 1e-3
    trust_radius: float = 0.2
    #: Trust radius is never grown beyond this on an accepted step.
    trust_radius_max: float = 0.4
    #: Below this the orbital basis is considered converged.
    trust_radius_min: float = 1e-3
    orbital_opt: bool = True
    refresh_cc: bool = True
    carryover_threshold: float = 1e-4
    seed: int = 24
    verbose: bool = True

    def banner(self) -> str:
        groups = {
            "SQD": ["sampler", "shots", "subspace_dim", "n_lucj_layers", "carryover_threshold"],
            "solver": ["solver"],
            "OO": ["orbital_opt", "trust_radius", "trust_radius_max", "refresh_cc"],
            "loop": ["max_iterations", "energy_tol", "grad_tol", "seed"],
        }
        lines = [f"system: {self.system}"]
        for group, keys in groups.items():
            body = ", ".join(f"{k}={getattr(self, k)}" for k in keys)
            lines.append(f"{group:>7}: {body}")
        return "\n".join(lines)


@dataclass
class IterationRecord:
    """One row of the energy trajectory."""

    iteration: int
    #: Energy from the diagonalization, before the orbital rotation.
    energy_diag: float
    #: Fixed-RDM objective after the rotation -- diagnostic only, not variational.
    energy_oo_model: float
    #: Energy after re-diagonalizing the same subspace in the rotated basis.
    energy_rediag: float
    #: ``|dE/dx|`` at the identity: how non-stationary the orbital basis was.
    oo_grad_norm: float
    oo_max_step: float
    #: Whether the rotation improved ``E_rediag`` and was kept.
    oo_accepted: bool
    #: Trust radius used for this step.
    trust_radius: float
    subspace_dim: int
    num_postselected: int
    num_unique_strings: int
    num_carryover: int
    spin_square: float
    wall_time: float


@dataclass
class ClosedLoopResult:
    """Outcome of a complete run."""

    config: LoopConfig
    system: System
    records: list[IterationRecord] = field(default_factory=list)
    hf_energy: float | None = None
    ccsd_energy: float | None = None
    best_energy: float | None = None
    converged: bool = False
    stop_reason: str = ""
    total_wall_time: float = 0.0
    #: The Hamiltonian in the final (optimized) orbital basis.
    final_hamiltonian: Hamiltonian | None = None

    def energy_trajectory(self) -> list[float]:
        return [record.energy_rediag for record in self.records]

    def to_dict(self) -> dict:
        return {
            "config": asdict(self.config),
            "system": {
                "name": self.system.name,
                "norb": self.system.norb,
                "nelec": list(self.system.nelec_pair),
                "num_qubits": self.system.num_qubits,
                "full_ci_dim": self.system.full_ci_dim,
                "fcidump": str(self.system.fcidump_path()),
            },
            "hf_energy": self.hf_energy,
            "ccsd_energy": self.ccsd_energy,
            "best_energy": self.best_energy,
            "converged": self.converged,
            "stop_reason": self.stop_reason,
            "total_wall_time": self.total_wall_time,
            "references": dict(self.system.references),
            "iterations": [asdict(record) for record in self.records],
        }


def run_closed_loop(
    config: LoopConfig,
    *,
    hamiltonian: Hamiltonian | None = None,
    log=print,
) -> ClosedLoopResult:
    """Run the closed loop described in the module docstring."""
    system = get_system(config.system)
    emit = log if config.verbose else (lambda *_a, **_k: None)

    if config.sampler == "ffsim" and not system.exact_sim_supported:
        raise ValueError(
            f"System {system.name!r} cannot be simulated exactly "
            f"({statevector_bytes(system.norb, system.nelec_pair) / 1024**3:.1f} GiB "
            "per statevector). Re-run with --sampler uniform."
        )

    rng = np.random.default_rng(config.seed)
    t_start = time.perf_counter()

    if hamiltonian is None:
        fcidump = system.fcidump_path()
        if not fcidump.exists():
            raise FileNotFoundError(
                f"FCIDUMP for system {system.name!r} not found at {fcidump}. "
                + (system.notes or "")
            )
        emit(f"Loading {fcidump}")
        hamiltonian = load_hamiltonian(fcidump, run_ccsd=config.sampler == "ffsim")
    ham = hamiltonian

    result = ClosedLoopResult(
        config=config,
        system=system,
        hf_energy=ham.hf_energy,
        ccsd_energy=ham.ccsd_energy,
    )
    emit(f"RHF = {ham.hf_energy!r}  CCSD = {ham.ccsd_energy!r}")

    occupancies = ham.initial_occupancy
    if occupancies is None:
        half = np.zeros(system.norb)
        half[: system.nelec_a] = 1.0
        occupancies = (half, half.copy())
    carryover = np.zeros(0, dtype=np.int64)
    previous_energy: float | None = None
    trust_radius = config.trust_radius

    for iteration in range(config.max_iterations):
        t_iter = time.perf_counter()

        # 1. sample
        bit_array = sample_bitstrings(
            ham,
            shots=config.shots,
            sampler=config.sampler,
            n_lucj_layers=config.n_lucj_layers,
            seed=rng,
        )

        # 2. recover + post-select
        bitstrings, probabilities = recover_and_postselect(
            bit_array,
            num_elec_a=system.nelec_a,
            num_elec_b=system.nelec_b,
            avg_occupancies=occupancies,
            rng=rng,
        )

        # 3. subsample into a determinant subspace
        subspace = subsample_closed_shell(
            bitstrings,
            probabilities,
            carryover=carryover,
            subspace_dim=config.subspace_dim,
            norb=system.norb,
            num_elec_a=system.nelec_a,
            rng=rng,
        )

        # 4. diagonalize
        diag = diagonalize(
            ham,
            subspace.ci_strings,
            solver=config.solver,
            carryover_threshold=config.carryover_threshold,
        )

        # 5./6. orbital optimization, rotation, and an honest re-diagonalization
        accepted = False
        trust_used = trust_radius
        if config.orbital_opt:
            oo = optimize_orbitals(
                ham,
                diag.rdm1,
                diag.rdm2,
                trust_radius=trust_radius,
            )
            candidate = rotate_hamiltonian(ham, oo.orbital_rotation)
            rediag = diagonalize(
                candidate,
                subspace.ci_strings,
                solver=config.solver,
                carryover_threshold=config.carryover_threshold,
            )
            # Trust-region test on the variational energy, not on the model.
            accepted = rediag.energy <= diag.energy
            if accepted:
                ham = candidate
                trust_radius = min(1.5 * trust_radius, config.trust_radius_max)
                # The rotated basis invalidates t2 and the mean-field occupancies.
                if config.refresh_cc and config.sampler == "ffsim":
                    ham = refresh_ccsd(ham)
            else:
                rediag = diag
                trust_radius = 0.5 * trust_radius
            energy_oo_model, grad_norm, max_step = (
                oo.energy_final,
                oo.grad_norm_initial,
                oo.max_step,
            )
        else:
            rediag = diag
            energy_oo_model, grad_norm, max_step = diag.energy, 0.0, 0.0

        # Occupancies always come from the diagonalization in the current basis.
        occupancies = rediag.occupancies
        carryover = rediag.carryover

        record = IterationRecord(
            iteration=iteration,
            energy_diag=diag.energy,
            energy_oo_model=energy_oo_model,
            energy_rediag=rediag.energy,
            oo_grad_norm=grad_norm,
            oo_max_step=max_step,
            oo_accepted=accepted,
            trust_radius=trust_used,
            subspace_dim=subspace.dimension,
            num_postselected=subspace.num_postselected,
            num_unique_strings=subspace.num_unique,
            num_carryover=subspace.num_carryover,
            spin_square=rediag.spin_square,
            wall_time=time.perf_counter() - t_iter,
        )
        result.records.append(record)
        emit(
            f"[{iteration:>3}] E_diag = {record.energy_diag:.8f}  "
            f"E_rediag = {record.energy_rediag:.8f}  "
            f"|grad| = {record.oo_grad_norm:.2e}  "
            f"{'OO+' if record.oo_accepted else 'OO-'}  "
            f"dim = {record.subspace_dim:,}  "
            f"{record.wall_time:.1f}s"
        )

        delta = (
            None if previous_energy is None else abs(record.energy_rediag - previous_energy)
        )
        previous_energy = record.energy_rediag
        if delta is not None and delta < config.energy_tol and grad_norm < config.grad_tol:
            result.converged = True
            result.stop_reason = (
                f"converged: |dE| = {delta:.2e} < {config.energy_tol:.0e} and "
                f"|grad| = {grad_norm:.2e} < {config.grad_tol:.0e}"
            )
            break
        if config.orbital_opt and trust_radius < config.trust_radius_min:
            result.converged = True
            result.stop_reason = (
                f"orbital basis converged: trust radius shrank to "
                f"{trust_radius:.1e} < {config.trust_radius_min:.0e}"
            )
            break
    else:
        result.stop_reason = f"reached max_iterations = {config.max_iterations}"

    result.best_energy = min(result.energy_trajectory()) if result.records else None
    result.total_wall_time = time.perf_counter() - t_start
    result.final_hamiltonian = ham
    emit(result.stop_reason)
    return result
