"""The closed loop: sample -> recover -> diagonalize -> optimize orbitals -> rotate.

This is the simplified, single-process version of ``algorithms/sbd/sbd/main.py``.  Two
differences from that flow:

* **No LUCJ parameter optimization**, hence no walkers and no differential
  evolution.  The circuit is always seeded from CCSD amplitudes.
* **Orbital optimization instead**: every iteration ends by rotating the
  orbital basis to lower the energy of the RDMs we just measured.

The loop is doubly nested, exactly as standard SQD is::

    for each sampling iteration:          # outer -- one circuit, one sample
        sample the LUCJ circuit
        for each recovery iteration:      # inner -- reuse that one sample
            configuration recovery + post-selection with the current occupancies
            subsample ``n_batches`` determinant subspaces
            diagonalize all of them, keep the lowest energy
            feed that batch's occupancies/carryover into the next recovery pass
        orbital optimization on the best batch's RDMs, rotate, re-diagonalize

The inner loop costs no new quantum samples: configuration recovery is a
classical repair step whose quality depends on the orbital occupancies, and
those improve with every diagonalization.  Iterating recovery on a *fixed*
sample is therefore nearly free, and it recovers most of the energy.  Only the
outer loop pays for a new circuit evaluation.

**Why several batches.**  Each batch is an independent draw from the same
post-selected pool, so each is variational in its own subspace and the lowest
energy is simply the best estimate -- not cherry-picked noise.  More batches
means more chances that one subspace captures the important determinants.  Here
they are diagonalized in one solver call; PySCF walks them sequentially, and
the mpi4py variant of this tutorial spreads them over ranks.  That is why the
batch list is handed to the solver instead of being looped over here.

**Why orbital optimization only in the outer loop.**  A rotation changes what
an orbital occupancy *means*, which would invalidate the occupancies and
carryover determinants the recovery loop is busy accumulating.  Holding the
basis fixed for the whole inner loop keeps that bookkeeping consistent; the
rotation happens once the recovery loop has settled.

Two other placements are possible -- before the first sampling (a CCSD-RDM warm
start) and once per recovery pass -- and both are written out as commented code
in ``notebooks/closed_loop.ipynb``, under "Where else could orbital
optimization go?", with the measured comparison.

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
from .recovery import recover_and_postselect, subsample_batches
from .sampling import sample_bitstrings, statevector_bytes
from .solver import best_batch, diagonalize, diagonalize_batches
from .systems import System, get_system

__all__ = [
    "LoopConfig",
    "RecoveryRecord",
    "IterationRecord",
    "ClosedLoopResult",
    "run_closed_loop",
]


@dataclass
class LoopConfig:
    """Everything that controls one closed-loop run."""

    system: str = "n2"
    solver: str = "pyscf"
    sampler: str = "ffsim"
    shots: int = 100_000
    subspace_dim: int = 10_000
    n_lucj_layers: int = 2
    #: Independent subspaces drawn per recovery pass; the lowest energy wins.
    n_batches: int = 3
    #: Outer loop: how many times the circuit is sampled.
    max_sampling_iterations: int = 5
    #: Inner loop: configuration-recovery passes over one sample.
    max_recovery_iterations: int = 3
    energy_tol: float = 1e-5
    #: Inner loop stops once the best-batch energy moves less than this.
    recovery_energy_tol: float = 1e-5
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
            "SQD": [
                "sampler",
                "shots",
                "subspace_dim",
                "n_batches",
                "n_lucj_layers",
                "carryover_threshold",
            ],
            "solver": ["solver"],
            "OO": ["orbital_opt", "trust_radius", "trust_radius_max", "refresh_cc"],
            "loop": [
                "max_sampling_iterations",
                "max_recovery_iterations",
                "energy_tol",
                "recovery_energy_tol",
                "grad_tol",
                "seed",
            ],
        }
        lines = [f"system: {self.system}"]
        for group, keys in groups.items():
            body = ", ".join(f"{k}={getattr(self, k)}" for k in keys)
            lines.append(f"{group:>7}: {body}")
        return "\n".join(lines)


@dataclass
class RecoveryRecord:
    """One pass of the inner configuration-recovery loop."""

    recovery_iteration: int
    #: Energy of every batch, in the order they were drawn.
    batch_energies: list[float]
    #: Index of the batch that was kept.
    best_batch: int
    #: Energy of that batch -- the best variational estimate of this pass.
    energy: float
    subspace_dim: int
    num_postselected: int
    num_unique_strings: int
    num_carryover: int
    spin_square: float
    wall_time: float


@dataclass
class IterationRecord:
    """One row of the energy trajectory: one outer (sampling) iteration."""

    iteration: int
    #: Every pass of the inner recovery loop for this sample.
    recovery: list[RecoveryRecord]
    #: Best energy the recovery loop reached, before the orbital rotation.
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
    """Run the nested closed loop described in the module docstring."""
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

    for iteration in range(config.max_sampling_iterations):
        t_iter = time.perf_counter()

        # ---- outer step 1: sample the circuit once ----------------------
        bit_array = sample_bitstrings(
            ham,
            shots=config.shots,
            sampler=config.sampler,
            n_lucj_layers=config.n_lucj_layers,
            seed=rng,
        )

        # ---- inner loop: configuration recovery over that one sample -----
        # ``occ_inner``/``carry_inner`` is the state the recovery loop
        # improves; the outer loop's values are only the starting point.
        occ_inner, carry_inner = occupancies, carryover
        recovery_records: list[RecoveryRecord] = []
        # The recovery loop is not monotone -- a later pass can land on a worse
        # subspace -- so keep the best pass rather than the last one.  Every
        # pass is variational, so "best" means "lowest".
        subspace = diag = None
        previous_recovery_energy: float | None = None

        for recovery_iteration in range(config.max_recovery_iterations):
            t_rec = time.perf_counter()

            # 2. recover + post-select
            bitstrings, probabilities = recover_and_postselect(
                bit_array,
                num_elec_a=system.nelec_a,
                num_elec_b=system.nelec_b,
                avg_occupancies=occ_inner,
                rng=rng,
            )

            # 3. subsample into several independent determinant subspaces
            batches = subsample_batches(
                bitstrings,
                probabilities,
                carryover=carry_inner,
                subspace_dim=config.subspace_dim,
                norb=system.norb,
                num_elec_a=system.nelec_a,
                n_batches=config.n_batches,
                rng=rng,
            )

            # 4. diagonalize every batch, keep the lowest energy
            diag_results = diagonalize_batches(
                ham,
                [batch.ci_strings for batch in batches],
                solver=config.solver,
                carryover_threshold=config.carryover_threshold,
            )
            index, pass_diag = best_batch(diag_results)
            pass_subspace = batches[index]

            # The winner's occupancies and carryover drive the next pass.
            occ_inner, carry_inner = pass_diag.occupancies, pass_diag.carryover
            if diag is None or pass_diag.energy < diag.energy:
                subspace, diag = pass_subspace, pass_diag

            recovery_records.append(
                RecoveryRecord(
                    recovery_iteration=recovery_iteration,
                    batch_energies=[float(r.energy) for r in diag_results],
                    best_batch=index,
                    energy=float(pass_diag.energy),
                    subspace_dim=pass_subspace.dimension,
                    num_postselected=pass_subspace.num_postselected,
                    num_unique_strings=pass_subspace.num_unique,
                    num_carryover=pass_subspace.num_carryover,
                    spin_square=float(pass_diag.spin_square),
                    wall_time=time.perf_counter() - t_rec,
                )
            )
            spread = max(r.energy for r in diag_results) - pass_diag.energy
            emit(
                f"[{iteration:>3}.{recovery_iteration}] "
                f"E_best = {pass_diag.energy:.8f}  "
                f"batch {index + 1}/{len(batches)}  "
                f"spread = {spread:.2e}  "
                f"dim = {pass_subspace.dimension:,}"
            )

            moved = (
                None
                if previous_recovery_energy is None
                else abs(pass_diag.energy - previous_recovery_energy)
            )
            previous_recovery_energy = pass_diag.energy
            if moved is not None and moved < config.recovery_energy_tol:
                break

        assert diag is not None and subspace is not None

        # ---- outer step 2: orbital optimization on the best batch's RDMs -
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
            recovery=recovery_records,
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
            f"CR x {len(recovery_records)}  "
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
        result.stop_reason = (
            f"reached max_sampling_iterations = "
            f"{config.max_sampling_iterations}"
        )

    result.best_energy = min(result.energy_trajectory()) if result.records else None
    result.total_wall_time = time.perf_counter() - t_start
    result.final_hamiltonian = ham
    emit(result.stop_reason)
    return result
