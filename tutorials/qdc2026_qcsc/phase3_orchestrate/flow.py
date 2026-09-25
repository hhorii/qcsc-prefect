#!/usr/bin/env python3
"""Phase 3 -- orchestrate. Submit the Phase 2 payload to whatever target the blocks name.

    python phase3_orchestrate/flow.py --system fe4s4 --ranks 32

This file contains no chemistry and no eigensolver. It builds an argument list for
``phase2_scaleout/run_mpi.py`` and hands it to ``run_job_from_blocks``, which resolves the
Prefect blocks and dispatches to local execution, Slurm, Fugaku or Miyabi. Retargeting is a
block edit (``create_blocks.py``), not a code change -- which is the claim the session makes
about portability, made checkable.

Prefect lives here and only here. ``qdc26_qcsc.problem`` and ``qdc26_qcsc.workload`` must
stay importable without it (``tests/test_prefect_free.py`` enforces that), so this module
deliberately does not import them.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

SYSTEM_CHOICES = ("n2", "fe2s2", "fe4s4")


def mpi_grid(ranks: int, task: int | None, adet: int | None, bdet: int | None) -> tuple[int, int, int]:
    """Choose an SBD decomposition whose product is exactly ``ranks``.

    Default: put every rank on the alpha-string axis. That is the safe choice because
    alpha-string partitioning makes no assumption about the beta space, and for the
    spin-symmetric singlets in this tutorial the two axes are the same size anyway. Any
    axis given explicitly is respected and the remainder goes to ``adet``.
    """
    fixed_task = task or 1
    fixed_bdet = bdet or 1
    if adet is not None:
        fixed_adet = adet
    else:
        remaining, leftover = divmod(ranks, fixed_task * fixed_bdet)
        if leftover:
            raise SystemExit(
                f"cannot split {ranks} ranks with task_comm_size={fixed_task} and "
                f"bdet_comm_size={fixed_bdet}: {ranks} is not divisible by "
                f"{fixed_task * fixed_bdet}."
            )
        fixed_adet = remaining
    product = fixed_task * fixed_adet * fixed_bdet
    if product != ranks:
        raise SystemExit(
            f"MPI grid {fixed_task}x{fixed_adet}x{fixed_bdet} = {product} ranks, but "
            f"--ranks is {ranks}."
        )
    return fixed_task, fixed_adet, fixed_bdet


def payload_args(args: argparse.Namespace) -> list[str]:
    """The exact flags Phase 2 would have been given by hand.

    Keeping these in the flow rather than in the command block's ``default_args`` means the
    science parameters of a submission are visible in the Prefect run, which matters when
    someone asks afterwards which subspace size produced a number.
    """
    task, adet, bdet = mpi_grid(args.ranks, args.task_comm_size, args.adet_comm_size,
                               args.bdet_comm_size)
    argv = [
        "--system", args.system,
        "--solver", "sbd",
        "--task_comm_size", str(task),
        "--adet_comm_size", str(adet),
        "--bdet_comm_size", str(bdet),
        "--samples_per_batch", str(args.samples_per_batch),
        "--num_batches", str(args.num_batches),
        "--max_iterations", str(args.max_iterations),
        "--seed", str(args.seed),
    ]
    if args.max_dim is not None:
        argv += ["--max_dim", str(args.max_dim)]
    if args.counts is not None:
        argv += ["--counts", str(args.counts)]
    if args.remote_report is not None:
        argv += ["--report", str(args.remote_report)]
    return argv


def build_flow():
    """Define the flow lazily so ``--help`` works without Prefect installed."""
    try:
        from prefect import flow, get_run_logger, task
        from qcsc_prefect_executor import run_job_from_blocks
    except ImportError as exc:
        raise SystemExit(
            f"Phase 3 needs the orchestration tier ({exc}).\n"
            "  pip install -e '.[phase3]'"
        ) from None

    @task(name="qdc26-sqd-hpc-task", retries=0)
    async def submit(
        *,
        command_block: str,
        execution_block: str,
        hpc_block: str,
        work_dir: str,
        user_args: list[str],
        walltime: str | None,
        num_nodes: int | None,
        timeout_seconds: float | None,
    ):
        logger = get_run_logger()
        logger.info("submitting: %s", " ".join(user_args))
        overrides: dict[str, object] = {}
        if walltime:
            overrides["walltime"] = walltime
        if num_nodes:
            overrides["num_nodes"] = num_nodes
        return await run_job_from_blocks(
            command_block_name=command_block,
            execution_profile_block_name=execution_block,
            hpc_profile_block_name=hpc_block,
            work_dir=Path(work_dir),
            script_filename="qdc26_sqd.sh",
            user_args=user_args,
            timeout_seconds=timeout_seconds,
            metrics_artifact_key="qdc26-sqd-metrics",
        )

    @flow(name="qdc26-qcsc-sqd")
    async def qdc26_sqd_flow(
        *,
        command_block: str,
        execution_block: str,
        hpc_block: str,
        work_dir: str,
        user_args: list[str],
        walltime: str | None = None,
        num_nodes: int | None = None,
        timeout_seconds: float | None = None,
        report: str | None = None,
    ):
        result = await submit(
            command_block=command_block,
            execution_block=execution_block,
            hpc_block=hpc_block,
            work_dir=work_dir,
            user_args=user_args,
            walltime=walltime,
            num_nodes=num_nodes,
            timeout_seconds=timeout_seconds,
        )
        logger = get_run_logger()
        logger.info("job finished: %r", result)
        if report:
            # A local breadcrumb pointing at the remote artifact. The authoritative report
            # is the JSON that run_mpi.py wrote on the target, in the same schema every
            # other phase uses; this just records how it was launched.
            Path(report).parent.mkdir(parents=True, exist_ok=True)
            Path(report).write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "phase": "phase3",
                        "submission": {
                            "command_block": command_block,
                            "execution_block": execution_block,
                            "hpc_block": hpc_block,
                            "work_dir": work_dir,
                            "user_args": user_args,
                        },
                        "result_repr": repr(result),
                    },
                    indent=2,
                )
                + "\n"
            )
        return result

    return qdc26_sqd_flow


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qdc26-phase3",
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    science = parser.add_argument_group("system (identical to Phase 1 and Phase 2)")
    science.add_argument("--system", default="fe4s4", choices=SYSTEM_CHOICES)
    science.add_argument("--counts", type=Path, default=None, help="path ON THE TARGET system")
    science.add_argument("--samples_per_batch", type=int, default=1000)
    science.add_argument("--num_batches", type=int, default=1)
    science.add_argument("--max_iterations", type=int, default=5)
    science.add_argument("--max_dim", type=int, default=None)
    science.add_argument("--seed", type=int, default=42)

    where = parser.add_argument_group("target")
    where.add_argument("--command-block", default="cmd-qdc26-sqd")
    where.add_argument("--execution-block", default="exec-qdc26-sqd")
    where.add_argument("--hpc-block", default="hpc-qdc26")
    where.add_argument("--work-dir", default="/shared/qdc26/work", help="on the target system")
    where.add_argument("--ranks", type=int, default=32, help="total MPI ranks to decompose")
    where.add_argument("--task_comm_size", type=int, default=None)
    where.add_argument("--adet_comm_size", type=int, default=None)
    where.add_argument("--bdet_comm_size", type=int, default=None)
    where.add_argument("--walltime", default=None, help="override the execution block")
    where.add_argument("--num-nodes", type=int, default=None, help="override the execution block")
    where.add_argument("--timeout", type=float, default=None, help="seconds to wait for the job")

    out = parser.add_argument_group("output")
    out.add_argument("--remote-report", type=Path, default=None,
                     help="where run_mpi.py writes its JSON, ON THE TARGET")
    out.add_argument("--report", type=Path, default=None,
                     help="local breadcrumb describing this submission")
    out.add_argument("--print-args", action="store_true",
                     help="show the payload arguments and exit without submitting")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    user_args = payload_args(args)

    print(f"payload: run_mpi.py {' '.join(user_args)}")
    if args.print_args:
        return 0

    qdc26_sqd_flow = build_flow()
    asyncio.run(
        qdc26_sqd_flow(
            command_block=args.command_block,
            execution_block=args.execution_block,
            hpc_block=args.hpc_block,
            work_dir=args.work_dir,
            user_args=user_args,
            walltime=args.walltime,
            num_nodes=args.num_nodes,
            timeout_seconds=args.timeout,
            report=str(args.report) if args.report else None,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
