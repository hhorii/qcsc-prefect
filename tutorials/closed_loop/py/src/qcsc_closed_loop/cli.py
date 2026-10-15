"""Command-line entry point shared by ``run.py`` and the notebook."""

from __future__ import annotations

import argparse
import sys

from .closed_loop import LoopConfig, run_closed_loop
from .report import iteration_table, recovery_table, save_report
from .systems import SYSTEMS, list_systems

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    defaults = LoopConfig()
    parser = argparse.ArgumentParser(
        prog="closed_loop",
        description="Closed-loop SQD with orbital optimization (RHF).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--system", default=defaults.system, choices=sorted(SYSTEMS))
    parser.add_argument("--list-systems", action="store_true", help="print the registry and exit")
    parser.add_argument("--solver", default=defaults.solver, choices=["pyscf", "sbd"])
    parser.add_argument("--sampler", default=defaults.sampler, choices=["ffsim", "uniform"])
    parser.add_argument("--shots", type=int, default=defaults.shots)
    parser.add_argument("--subspace-dim", type=int, default=defaults.subspace_dim)
    parser.add_argument("--lucj-layers", type=int, default=defaults.n_lucj_layers)
    parser.add_argument("--n-batches", type=int, default=defaults.n_batches)
    parser.add_argument(
        "--sampling-iterations",
        type=int,
        default=defaults.max_sampling_iterations,
        help="outer loop: circuit evaluations",
    )
    parser.add_argument(
        "--recovery-iterations",
        type=int,
        default=defaults.max_recovery_iterations,
        help="inner loop: configuration-recovery passes per sample",
    )
    parser.add_argument(
        "--recovery-energy-tol",
        type=float,
        default=defaults.recovery_energy_tol,
    )
    parser.add_argument("--energy-tol", type=float, default=defaults.energy_tol)
    parser.add_argument("--grad-tol", type=float, default=defaults.grad_tol)
    parser.add_argument("--trust-radius", type=float, default=defaults.trust_radius)
    parser.add_argument("--trust-radius-max", type=float, default=defaults.trust_radius_max)
    parser.add_argument("--trust-radius-min", type=float, default=defaults.trust_radius_min)
    parser.add_argument(
        "--no-orbital-opt",
        dest="orbital_opt",
        action="store_false",
        help="run plain SQD, for an A/B comparison against the OO loop",
    )
    parser.add_argument(
        "--no-refresh-cc",
        dest="refresh_cc",
        action="store_false",
        help="keep the circuit frozen instead of re-running CCSD in the rotated basis",
    )
    parser.add_argument("--carryover-threshold", type=float, default=defaults.carryover_threshold)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--report", default=None, help="write a JSON report to this path")
    parser.add_argument("--quiet", dest="verbose", action="store_false")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_systems:
        print(list_systems())
        return 0

    config = LoopConfig(
        system=args.system,
        solver=args.solver,
        sampler=args.sampler,
        shots=args.shots,
        subspace_dim=args.subspace_dim,
        n_lucj_layers=args.lucj_layers,
        n_batches=args.n_batches,
        max_sampling_iterations=args.sampling_iterations,
        max_recovery_iterations=args.recovery_iterations,
        recovery_energy_tol=args.recovery_energy_tol,
        energy_tol=args.energy_tol,
        grad_tol=args.grad_tol,
        trust_radius=args.trust_radius,
        trust_radius_max=args.trust_radius_max,
        trust_radius_min=args.trust_radius_min,
        orbital_opt=args.orbital_opt,
        refresh_cc=args.refresh_cc,
        carryover_threshold=args.carryover_threshold,
        seed=args.seed,
        verbose=args.verbose,
    )
    print(config.banner())
    print()
    result = run_closed_loop(config)
    print()
    print(iteration_table(result))
    print()
    print(recovery_table(result))
    if args.report:
        path = save_report(result, args.report)
        print(f"\nreport written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
