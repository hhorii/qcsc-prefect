"""The one SQD loop, shared by every phase.

This module is the technical core of the session's claim. Phase 1 and Phase 2 call
:func:`run_sqd` with identical arguments except for the ``solver`` spec; Phase 3 submits a
job whose payload is a Phase 2 invocation. Nothing about the algorithm, the Hamiltonian,
or the convergence criteria is phase-dependent -- if you find yourself adding a
``if phase == ...`` here, the demo's story has broken.

Two solver backends:

``pyscf``
    ``qiskit-addon-sqd``'s built-in ``solve_sci_batch``, which uses PySCF's selected-CI.
    Pure wheels: no compiler, no MPI, no ``sbd-eigensolver``. This is the fallback that
    makes Phase 1 installable from ``pip install`` alone, and it is genuinely the same
    algorithm -- just a serial in-process eigensolver that runs out of memory long before
    Fe4S4 becomes interesting.

``sbd``
    ``sbd-eigensolver``'s ``solve_sci_batch``, a collective (all-ranks) Davidson solver
    with three-level MPI decomposition. Under one rank it is a drop-in replacement for the
    above; under ``mpirun -n N`` it is Phase 2. Requires a system MPI + OpenMP and a C++
    compiler at install time.

Note on MPI: ``diagonalize_fermionic_hamiltonian`` is written so that every rank runs the
whole loop redundantly and only the ``sci_solver`` call is collective. That means the
Phase 1 -> Phase 2 transition needs no change to this file at all; it is ``mpirun`` plus a
different ``solver``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .problem import Problem

__all__ = [
    "SQDParams",
    "SBDParams",
    "MPIGrid",
    "SQDOutcome",
    "build_solver",
    "load_bit_array",
    "run_sqd",
    "mpi_rank_size",
    "is_root",
]


# --------------------------------------------------------------------------------------
# Parameter groups
#
# These are deliberately three separate dataclasses. The SQD loop, the SBD eigensolver and
# the MPI decomposition each have knobs with near-identical names ("eps", "max_it",
# "threshold") and completely different meanings, and conflating them is how unreachable
# settings go unnoticed. Every CLI in this tutorial prints the three groups separately,
# labelled, before it starts.
# --------------------------------------------------------------------------------------


@dataclass
class SQDParams:
    """Knobs of the outer self-consistent configuration-recovery loop."""

    samples_per_batch: int = 1000
    num_batches: int = 1
    max_iterations: int = 5
    energy_tol: float = 1e-8
    occupancies_tol: float = 1e-5
    carryover_threshold: float = 1e-4
    max_dim: int | None = None
    symmetrize_spin: bool = True
    include_hf: bool = False
    seed: int = 42

    def banner(self) -> str:
        return (
            f"--samples_per_batch {self.samples_per_batch} "
            f"--num_batches {self.num_batches} "
            f"--max_iterations {self.max_iterations} "
            f"--energy_tol {self.energy_tol:g} "
            f"--occupancies_tol {self.occupancies_tol:g} "
            f"--carryover_threshold {self.carryover_threshold:g} "
            f"--max_dim {self.max_dim}"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "samples_per_batch": self.samples_per_batch,
            "num_batches": self.num_batches,
            "max_iterations": self.max_iterations,
            "energy_tol": self.energy_tol,
            "occupancies_tol": self.occupancies_tol,
            "carryover_threshold": self.carryover_threshold,
            "max_dim": self.max_dim,
            "symmetrize_spin": self.symmetrize_spin,
            "include_hf": self.include_hf,
            "seed": self.seed,
        }


@dataclass
class SBDParams:
    """Knobs of the SBD eigensolver itself. Ignored by the ``pyscf`` backend."""

    method: int = 0
    eps: float = 1e-8
    max_it: int = 100
    max_nb: int = 10
    max_time: float = 3600.0
    bit_length: int = 64
    do_rdm: bool = True
    do_shuffle: bool = False
    use_precalculated_dets: bool = False
    max_memory_gb_for_determinants: float = 0.0

    def banner(self) -> str:
        return (
            f"--sbd_method {self.method} --sbd_eps {self.eps:g} "
            f"--sbd_max_it {self.max_it} --sbd_max_nb {self.max_nb} "
            f"--sbd_bit_length {self.bit_length}"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "eps": self.eps,
            "max_it": self.max_it,
            "max_nb": self.max_nb,
            "max_time": self.max_time,
            "bit_length": self.bit_length,
            "do_rdm": self.do_rdm,
            "do_shuffle": self.do_shuffle,
            "use_precalculated_dets": self.use_precalculated_dets,
            "max_memory_gb_for_determinants": self.max_memory_gb_for_determinants,
        }


@dataclass
class MPIGrid:
    """SBD's three-level decomposition. ``task * adet * bdet`` must equal the rank count."""

    task_comm_size: int = 1
    adet_comm_size: int = 1
    bdet_comm_size: int = 1

    @property
    def total_ranks(self) -> int:
        return self.task_comm_size * self.adet_comm_size * self.bdet_comm_size

    def validate(self, size: int) -> None:
        if self.total_ranks != size:
            raise SystemExit(
                f"MPI grid {self.task_comm_size}x{self.adet_comm_size}x"
                f"{self.bdet_comm_size} = {self.total_ranks} ranks, but this job has "
                f"{size}. task_comm_size * adet_comm_size * bdet_comm_size must equal the "
                f"number of ranks."
            )

    def banner(self) -> str:
        return (
            f"--task_comm_size {self.task_comm_size} "
            f"--adet_comm_size {self.adet_comm_size} "
            f"--bdet_comm_size {self.bdet_comm_size} "
            f"(= {self.total_ranks} ranks)"
        )

    def as_dict(self) -> dict[str, int]:
        return {
            "task_comm_size": self.task_comm_size,
            "adet_comm_size": self.adet_comm_size,
            "bdet_comm_size": self.bdet_comm_size,
            "total_ranks": self.total_ranks,
        }


# --------------------------------------------------------------------------------------
# MPI helpers that work whether or not mpi4py is installed
# --------------------------------------------------------------------------------------


def mpi_rank_size() -> tuple[int, int]:
    """``(rank, size)``, or ``(0, 1)`` when mpi4py is absent.

    Phase 1's ``[phase1]`` tier has no mpi4py at all, so every rank-aware print in this
    tutorial goes through here rather than importing ``MPI`` at module scope.
    """
    try:
        from mpi4py import MPI
    except ImportError:
        return 0, 1
    comm = MPI.COMM_WORLD
    return comm.Get_rank(), comm.Get_size()


def is_root() -> bool:
    return mpi_rank_size()[0] == 0


# --------------------------------------------------------------------------------------
# Solvers
# --------------------------------------------------------------------------------------


def build_solver(
    kind: str,
    problem: Problem,
    sbd_params: SBDParams | None = None,
    grid: MPIGrid | None = None,
    *,
    device: str = "auto",
    temp_dir: str | None = None,
    keep_temp_dir: bool = False,
) -> tuple[Callable | None, dict[str, Any]]:
    """Return ``(sci_solver, metadata)`` for ``diagonalize_fermionic_hamiltonian``.

    ``sci_solver is None`` is meaningful: qiskit-addon-sqd falls back to its own
    ``solve_sci_batch`` in that case, which is exactly what the ``pyscf`` backend wants.
    """
    if kind == "pyscf":
        return None, {"backend": "pyscf", "note": "qiskit-addon-sqd built-in solve_sci_batch"}

    if kind != "sbd":
        raise SystemExit(f"unknown solver {kind!r}; choose 'pyscf' or 'sbd'")

    from functools import partial

    try:
        from sbd.device_config import DeviceConfig
        from sbd.sbd_solver import solve_sci_batch
    except ImportError as exc:
        raise SystemExit(
            "solver 'sbd' needs the sbd-eigensolver package, which is not installed "
            f"({exc}).\n"
            "  pip install -e '.[phase1-sbd]'   # needs a C++ compiler, a system MPI and OpenMP\n"
            "Run scripts/check_env.py for a per-tier diagnosis, or use --solver pyscf to "
            "stay on the wheels-only path."
        ) from None

    resolved = device
    if resolved == "auto":
        resolved = "gpu" if DeviceConfig._check_cuda() else "cpu"
    if resolved == "gpu":
        device_config = DeviceConfig.gpu()
    elif resolved in ("gpu-omp", "gpu-nvidia-omp"):
        device_config = DeviceConfig.gpu_omp()
    else:
        device_config = DeviceConfig.cpu()

    sbd_params = sbd_params or SBDParams()
    grid = grid or MPIGrid()
    sbd_config = {**sbd_params.as_dict(), **{
        "adet_comm_size": grid.adet_comm_size,
        "bdet_comm_size": grid.bdet_comm_size,
        "task_comm_size": grid.task_comm_size,
    }}

    solver = partial(
        solve_sci_batch,
        sbd_config=sbd_config,
        device_config=device_config,
        temp_dir=temp_dir,
        clean_temp_dir=not keep_temp_dir,
        # Hand SBD the FCIDUMP directly instead of round-tripping the tensors through a
        # temp file. This assumes the path is visible to every rank -- true for a laptop,
        # and true on HPC as long as it is not node-local /tmp.
        fcidump_path=str(problem.fcidump),
    )
    return solver, {"backend": "sbd", "device": resolved, "sbd_config": sbd_config}


# --------------------------------------------------------------------------------------
# Samples
# --------------------------------------------------------------------------------------


def load_bit_array(problem: Problem, counts_path: Path | str | None, num_samples: int = 100_000):
    """Load measured bitstrings, or synthesize Hamming-weight-correct stand-ins.

    Supported inputs:

    * ``.json`` -- a ``{bitstring: count}`` dict, as saved from a Qiskit primitive result.
    * ``.npz`` -- an archive holding one 2-D boolean/uint8 array of shape
      ``(shots, 2 * norb)``. This is the shape the saved hardware pools use; the key is
      discovered rather than hardcoded because the pools were written by several
      different scripts.
    * ``None`` -- uniform random strings at the target alpha/beta Hamming weights, via
      ``generate_counts_bipartite_hamming``. Useful for a dependency-free walkthrough, but
      it is *not* a quantum sample and will not reproduce any published energy.
    """
    from qiskit.primitives import BitArray

    num_bits = 2 * problem.norb

    if counts_path is None:
        from qiskit_addon_sqd.counts import generate_counts_bipartite_hamming

        rng = np.random.default_rng(0)
        counts = generate_counts_bipartite_hamming(
            num_samples,
            num_bits,
            hamming_right=problem.nelec[0],
            hamming_left=problem.nelec[1],
            rand_seed=rng,
        )
        return BitArray.from_counts(counts, num_bits=num_bits), {
            "source": "synthetic",
            "num_samples": num_samples,
        }

    path = Path(counts_path).expanduser()
    if not path.is_file():
        raise SystemExit(f"--counts file not found: {path}\nSee data/README.md for how to fetch it.")

    if path.suffix == ".json":
        raw = json.loads(path.read_text())
        counts = {str(k): float(v) for k, v in raw.items()}
        bit_array = BitArray.from_counts(counts, num_bits=num_bits)
    elif path.suffix == ".npz":
        with np.load(path) as archive:
            candidates = [
                key
                for key in archive.files
                if archive[key].ndim == 2 and archive[key].shape[1] == num_bits
            ]
            if not candidates:
                shapes = {k: archive[k].shape for k in archive.files}
                raise SystemExit(
                    f"{path} holds no 2-D array with {num_bits} columns "
                    f"(expected shape (shots, {num_bits})). Arrays present: {shapes}"
                )
            key = candidates[0]
            bit_array = BitArray.from_bool_array(archive[key].astype(bool))
    else:
        raise SystemExit(f"unsupported --counts extension {path.suffix!r}; use .json or .npz")

    return bit_array, {
        "source": str(path),
        "num_samples": int(bit_array.num_shots),
    }


# --------------------------------------------------------------------------------------
# The loop
# --------------------------------------------------------------------------------------


@dataclass
class SQDOutcome:
    """Everything a report needs from one SQD run."""

    energy_electronic: float
    energy_total: float
    ecore: float
    subspace_dim: int
    iterations: list[dict[str, Any]] = field(default_factory=list)
    wall_time_s: float = 0.0


def run_sqd(
    problem: Problem,
    bit_array,
    params: SQDParams,
    sci_solver: Callable | None = None,
    *,
    on_iteration: Callable[[int, list[dict[str, Any]]], None] | None = None,
) -> SQDOutcome:
    """Run the SQD self-consistent loop. Identical in every phase.

    Args:
        problem: Hamiltonian and active space.
        bit_array: Sampled bitstrings, from :func:`load_bit_array`.
        params: Outer-loop knobs.
        sci_solver: ``None`` for the built-in PySCF solver, or the collective SBD solver
            from :func:`build_solver`.
        on_iteration: Called on every rank after each iteration with
            ``(iteration_number, per_batch_records)``. Guard your own printing with
            :func:`is_root`; this is not filtered, because a collective solver means every
            rank reaches this point and swallowing non-root output here would hide
            rank-specific failures.
    """
    from qiskit_addon_sqd.fermion import SCIResult, diagonalize_fermionic_hamiltonian

    include_configurations = None
    if params.include_hf:
        # The lowest-index determinant. Not necessarily the true HF determinant unless the
        # basis is canonically ordered, but any single determinant's own diagonal energy
        # is a hard lower bound on what a subspace containing it can reach -- so if
        # forcing it in moves the answer, the sampled pool was missing it.
        include_configurations = (
            [(1 << problem.nelec[0]) - 1],
            [(1 << problem.nelec[1]) - 1],
        )

    history: list[dict[str, Any]] = []

    def callback(results: list[SCIResult]) -> None:
        iteration = len(history) + 1
        records = []
        for index, result in enumerate(results):
            records.append(
                {
                    "batch": index,
                    "energy_electronic": float(result.energy),
                    "energy_total": problem.total_energy(result.energy),
                    "subspace_dim": int(np.prod(result.sci_state.amplitudes.shape)),
                }
            )
        entry = {"iteration": iteration, "batches": records}
        history.append(entry)
        if on_iteration is not None:
            on_iteration(iteration, records)

    rng = np.random.default_rng(params.seed)
    start = time.perf_counter()
    result = diagonalize_fermionic_hamiltonian(
        problem.hcore,
        problem.eri,
        bit_array,
        samples_per_batch=params.samples_per_batch,
        norb=problem.norb,
        nelec=problem.nelec,
        num_batches=params.num_batches,
        max_iterations=params.max_iterations,
        energy_tol=params.energy_tol,
        occupancies_tol=params.occupancies_tol,
        carryover_threshold=params.carryover_threshold,
        max_dim=params.max_dim,
        include_configurations=include_configurations,
        sci_solver=sci_solver,
        symmetrize_spin=params.symmetrize_spin,
        callback=callback,
        seed=rng,
    )
    wall = time.perf_counter() - start

    return SQDOutcome(
        energy_electronic=float(result.energy),
        energy_total=problem.total_energy(result.energy),
        ecore=problem.ecore,
        subspace_dim=int(np.prod(result.sci_state.amplitudes.shape)),
        iterations=history,
        wall_time_s=wall,
    )
