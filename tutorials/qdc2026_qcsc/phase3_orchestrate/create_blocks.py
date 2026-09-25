#!/usr/bin/env python3
"""Register the three Prefect blocks Phase 3 needs, from a TOML file.

    cp phase3_orchestrate/blocks.example.toml phase3_orchestrate/blocks.toml
    # edit the [hpc] section for your allocation
    python phase3_orchestrate/create_blocks.py --config phase3_orchestrate/blocks.toml

Blocks are server-side configuration, so this is the one place where "which supercomputer"
is written down. Flipping ``hpc_target`` between ``local``, ``slurm``, ``fugaku`` and
``miyabi`` and re-running this script is the whole of the Phase 3 demo -- the payload,
the Hamiltonian and the SQD loop are untouched.

No secrets here. The TOML holds paths, queue names and node counts; credentials
(``IBM_API_KEY``, ``IBM_CRN``, ``IBM_BACKEND``, SSH config) come from the environment only,
and ``blocks.toml`` is gitignored.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "blocks.toml"


def load_config(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(
            f"config not found: {path}\n"
            f"Start from the committed template:\n"
            f"  cp {HERE / 'blocks.example.toml'} {path}"
        )
    with path.open("rb") as handle:
        return tomllib.load(handle)


async def register(config: dict, *, overwrite: bool) -> list[str]:
    try:
        from qcsc_prefect_blocks.common.blocks import (
            CommandBlock,
            ExecutionProfileBlock,
            HPCProfileBlock,
        )
    except ImportError as exc:
        raise SystemExit(
            f"Phase 3 needs the orchestration tier ({exc}).\n"
            "  pip install -e '.[phase3]'"
        ) from None

    command = config["command"]
    execution = config["execution"]
    hpc = config["hpc"]

    saved: list[str] = []

    command_block = CommandBlock(
        command_name=command["name"],
        executable_key=command["executable_key"],
        description=command.get("description"),
        default_args=list(command.get("default_args", [])),
    )
    await command_block.save(command["name"], overwrite=overwrite)
    saved.append(f"CommandBlock          {command['name']}")

    exec_block = ExecutionProfileBlock(
        profile_name=execution["name"],
        # The executor rejects a profile whose command_name disagrees with the command
        # block, so derive it rather than letting the TOML repeat (and drift from) it.
        command_name=command["name"],
        resource_class=execution.get("resource_class", "cpu"),
        num_nodes=execution.get("num_nodes", 1),
        mpiprocs=execution.get("mpiprocs", 1),
        ompthreads=execution.get("ompthreads"),
        walltime=execution.get("walltime", "00:05:00"),
        mem=execution.get("mem"),
        launcher=execution.get("launcher", "single"),
        mpi_options=list(execution.get("mpi_options", [])),
        modules=list(execution.get("modules", [])),
        pre_commands=list(execution.get("pre_commands", [])),
        environments=dict(execution.get("environments", {})),
    )
    await exec_block.save(execution["name"], overwrite=overwrite)
    saved.append(f"ExecutionProfileBlock {execution['name']}")

    slurm = hpc.get("slurm", {})
    fugaku = hpc.get("fugaku", {})
    hpc_block = HPCProfileBlock(
        hpc_target=hpc.get("hpc_target", "local"),
        queue_cpu=hpc.get("queue_cpu", "regular-c"),
        queue_gpu=hpc.get("queue_gpu", "regular-g"),
        project_cpu=hpc.get("project_cpu", ""),
        project_gpu=hpc.get("project_gpu", ""),
        executable_map=dict(hpc.get("executable_map", {})),
        slurm_qpu=slurm.get("qpu"),
        slurm_memory=slurm.get("memory"),
        slurm_ntasks=slurm.get("ntasks"),
        slurm_gres=slurm.get("gres") or None,
        gfscache=fugaku.get("gfscache") or None,
        spack_modules=list(fugaku.get("spack_modules", [])),
        mpi_options_for_pjm=list(fugaku.get("mpi_options_for_pjm", [])),
        pjm_resources=list(fugaku.get("pjm_resources", [])),
    )
    await hpc_block.save(hpc["name"], overwrite=overwrite)
    saved.append(f"HPCProfileBlock       {hpc['name']}")

    return saved


def sanity_check(config: dict) -> list[str]:
    """Catch the mistakes that otherwise surface as a queued job that deadlocks."""
    warnings = []
    execution = config["execution"]
    hpc = config["hpc"]

    ranks = execution.get("num_nodes", 1) * execution.get("mpiprocs", 1)
    ntasks = hpc.get("slurm", {}).get("ntasks")
    if hpc.get("hpc_target") == "slurm" and ntasks and ntasks != ranks:
        warnings.append(
            f"[hpc.slurm].ntasks = {ntasks} but num_nodes * mpiprocs = {ranks}. "
            "flow.py derives the SBD MPI grid from the rank count, so these must agree."
        )

    key = config["command"]["executable_key"]
    if key not in hpc.get("executable_map", {}):
        warnings.append(
            f"executable_key {key!r} is not in [hpc.executable_map]; submission will fail "
            "with a KeyError."
        )

    if hpc.get("hpc_target") in {"slurm", "fugaku", "miyabi"} and not (
        hpc.get("project_cpu") or hpc.get("project_gpu")
    ):
        warnings.append(
            "no project/group/account set; most schedulers reject a job without one."
        )

    for name in ("IBM_API_KEY", "IBM_CRN"):
        if name not in os.environ:
            warnings.append(
                f"{name} is not set in this shell. Needed only if the flow samples on real "
                "hardware rather than reusing a saved pool."
            )
    return warnings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="fail instead of replacing blocks that already exist",
    )
    parser.add_argument("--dry-run", action="store_true", help="validate only, register nothing")
    args = parser.parse_args(argv)

    config = load_config(args.config)

    print(f"config: {args.config}")
    print(f"target: {config['hpc'].get('hpc_target')}")
    ranks = config["execution"].get("num_nodes", 1) * config["execution"].get("mpiprocs", 1)
    print(f"ranks : {ranks} ({config['execution'].get('num_nodes')} nodes "
          f"x {config['execution'].get('mpiprocs')} procs)")

    warnings = sanity_check(config)
    for warning in warnings:
        print(f"[warn] {warning}", file=sys.stderr)

    if args.dry_run:
        print("dry run: nothing registered")
        return 0

    saved = asyncio.run(register(config, overwrite=not args.no_overwrite))
    print()
    for line in saved:
        print(f"saved  {line}")
    print()
    print("Now run the flow:")
    print(f"  python phase3_orchestrate/flow.py --system fe4s4 \\")
    print(f"      --command-block {config['command']['name']} \\")
    print(f"      --execution-block {config['execution']['name']} \\")
    print(f"      --hpc-block {config['hpc']['name']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
