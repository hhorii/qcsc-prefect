"""Shared command line for Phase 1 and Phase 2.

Both phases take the same flags and produce the same report. They are separate entry
points only so that the session has two commands to show on a slide; the difference
between them is ``--solver`` and whether you prefix the command with ``mpirun``.

Flag naming follows the three parameter groups in :mod:`qdc26_qcsc.workload`:
``--samples_per_batch``-style flags belong to the SQD loop, ``--sbd_*`` to the eigensolver,
``--*_comm_size`` to the MPI grid. The banner prints them grouped and labelled, because
these layers have confusingly similar knob names.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .problem import load_problem
from .report import Report
from .systems import get_system, load_references, system_names
from .workload import (
    MPIGrid,
    SBDParams,
    SQDParams,
    build_solver,
    load_bit_array,
    mpi_rank_size,
    run_sqd,
)

__all__ = ["build_parser", "run_from_args", "main"]


def build_parser(prog: str, description: str, default_solver: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=description,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    what = parser.add_argument_group("system (the science -- identical in every phase)")
    what.add_argument("--system", default="fe2s2", choices=system_names())
    what.add_argument("--fcidump", type=Path, default=None, help="override the registry path")
    what.add_argument(
        "--counts",
        type=Path,
        default=None,
        help="measured bitstrings (.json counts or .npz bool array); omit for synthetic",
    )
    what.add_argument(
        "--num_samples",
        type=int,
        default=100_000,
        help="how many synthetic bitstrings to generate when --counts is omitted",
    )

    where = parser.add_argument_group("execution (the only thing that changes per phase)")
    where.add_argument("--solver", default=default_solver, choices=["pyscf", "sbd"])
    where.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "gpu", "gpu-omp"],
        help="SBD device selection; ignored by --solver pyscf",
    )
    where.add_argument("--task_comm_size", type=int, default=1)
    where.add_argument("--adet_comm_size", type=int, default=1)
    where.add_argument("--bdet_comm_size", type=int, default=1)
    where.add_argument("--temp_dir", default=None, help="scratch for SBD; must be rank-visible")
    where.add_argument("--keep_temp_dir", action="store_true")

    loop = parser.add_argument_group("SQD loop")
    loop.add_argument("--samples_per_batch", type=int, default=1000)
    loop.add_argument("--num_batches", type=int, default=1)
    loop.add_argument("--max_iterations", type=int, default=5)
    loop.add_argument("--energy_tol", type=float, default=1e-8)
    loop.add_argument("--occupancies_tol", type=float, default=1e-5)
    loop.add_argument("--carryover_threshold", type=float, default=1e-4)
    loop.add_argument("--max_dim", type=int, default=None)
    loop.add_argument("--no_symmetrize_spin", action="store_true")
    loop.add_argument("--include_hf", action="store_true")
    loop.add_argument("--seed", type=int, default=42)

    sbd = parser.add_argument_group("SBD eigensolver (ignored by --solver pyscf)")
    sbd.add_argument("--sbd_method", type=int, default=0, help="0 = matrix-free, 1 = store H")
    sbd.add_argument("--sbd_eps", type=float, default=1e-8)
    sbd.add_argument("--sbd_max_it", type=int, default=100)
    sbd.add_argument("--sbd_max_nb", type=int, default=10)
    sbd.add_argument("--sbd_max_time", type=float, default=3600.0)
    sbd.add_argument("--sbd_bit_length", type=int, default=64)

    out = parser.add_argument_group("output")
    out.add_argument("--report", type=Path, default=None, help="where to write the JSON report")
    return parser


def run_from_args(args: argparse.Namespace, phase: str) -> Report:
    """Do the run. Shared by both phases, so neither can drift from the other."""
    rank, size = mpi_rank_size()
    root = rank == 0

    system = get_system(args.system)
    grid = MPIGrid(args.task_comm_size, args.adet_comm_size, args.bdet_comm_size)
    if args.solver == "sbd":
        grid.validate(size)
    elif size > 1:
        raise SystemExit(
            f"--solver pyscf under {size} MPI ranks would run the same serial "
            f"diagonalization {size} times over. Use --solver sbd for a multi-rank run, "
            f"or drop mpirun."
        )

    sqd_params = SQDParams(
        samples_per_batch=args.samples_per_batch,
        num_batches=args.num_batches,
        max_iterations=args.max_iterations,
        energy_tol=args.energy_tol,
        occupancies_tol=args.occupancies_tol,
        carryover_threshold=args.carryover_threshold,
        max_dim=args.max_dim,
        symmetrize_spin=not args.no_symmetrize_spin,
        include_hf=args.include_hf,
        seed=args.seed,
    )
    sbd_params = SBDParams(
        method=args.sbd_method,
        eps=args.sbd_eps,
        max_it=args.sbd_max_it,
        max_nb=args.sbd_max_nb,
        max_time=args.sbd_max_time,
        bit_length=args.sbd_bit_length,
    )

    problem = load_problem(system, args.fcidump)
    bit_array, samples_meta = load_bit_array(problem, args.counts, args.num_samples)
    solver, solver_meta = build_solver(
        args.solver,
        problem,
        sbd_params,
        grid,
        device=args.device,
        temp_dir=args.temp_dir,
        keep_temp_dir=args.keep_temp_dir,
    )

    if root:
        print("=" * 78)
        print(f"QDC 2026 QCSC tutorial -- {phase}")
        print("=" * 78)
        print(f"system       : {system.describe()}")
        print(f"FCIDUMP      : {problem.fcidump}")
        print(f"ecore        : {problem.ecore:.10f} Ha")
        print(f"samples      : {samples_meta['source']} ({samples_meta['num_samples']:,} shots)")
        print(f"solver       : {solver_meta['backend']}")
        print(f"SQD loop     : {sqd_params.banner()}")
        if args.solver == "sbd":
            print(f"SBD solver   : {sbd_params.banner()}")
            print(f"MPI grid     : {grid.banner()}")
        print("-" * 78)

    def on_iteration(iteration: int, records: list[dict]) -> None:
        if not root:
            return
        best = min(r["energy_total"] for r in records)
        dims = ", ".join(f"{r['subspace_dim']:,}" for r in records)
        print(f"  iter {iteration:>3}  best E = {best:.10f} Ha   dim = {dims}", flush=True)

    outcome = run_sqd(problem, bit_array, sqd_params, solver, on_iteration=on_iteration)

    report = Report(
        phase=phase,
        system={
            "name": system.name,
            "label": system.label,
            "norb": system.norb,
            "nelec": system.nelec,
            "ms2": system.ms2,
            "num_qubits": system.num_qubits,
            "full_ci_dim": system.full_ci_dim,
            "fcidump": str(problem.fcidump),
            "ecore": problem.ecore,
        },
        solver=solver_meta,
        execution={
            "mpi_ranks": size,
            "mpi_grid": grid.as_dict() if args.solver == "sbd" else None,
            "temp_dir": args.temp_dir,
        },
        samples=samples_meta,
        sqd_params=sqd_params.as_dict(),
        sbd_params=sbd_params.as_dict() if args.solver == "sbd" else None,
        result={
            "energy_electronic": outcome.energy_electronic,
            "energy_total": outcome.energy_total,
            "ecore": outcome.ecore,
            "subspace_dim": outcome.subspace_dim,
            "wall_time_s": outcome.wall_time_s,
        },
        iterations=outcome.iterations,
        references=load_references(system),
    )

    if root:
        print("-" * 78)
        for line in report.summary_lines():
            print(line)
        if args.report is not None:
            print(f"report             : {report.write(args.report)}")
        print("=" * 78)

    # SBD holds MPI state; release it so the interpreter exits cleanly under mpirun.
    if args.solver == "sbd":
        try:
            import sbd

            sbd.finalize()
        except Exception:  # noqa: BLE001 -- finalize is best-effort teardown
            pass

    return report


def main(argv: list[str] | None = None, *, phase: str = "phase1", default_solver: str = "pyscf"):
    parser = build_parser(
        prog=f"qdc26-{phase}",
        description=f"SQD on a chosen active space -- {phase}",
        default_solver=default_solver,
    )
    return run_from_args(parser.parse_args(argv), phase)
