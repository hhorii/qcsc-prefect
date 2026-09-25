"""One JSON schema for all three phases.

The demo's punchline is a side-by-side comparison: same system, same algorithm, three
execution backends. That comparison only holds up if the three phases emit the *same*
record, so this module owns the schema and every ``run*.py`` goes through it. If a field
belongs to only one phase it goes under ``execution``, which is the part that is allowed
to differ.

Stdlib only, so a report can be written even when the run failed early.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = ["SCHEMA_VERSION", "Report", "collect_provenance"]

SCHEMA_VERSION = 1

#: Packages whose versions decide whether a number is reproducible. Missing ones are
#: recorded as null rather than omitted -- "pyscf: null" is itself a useful fact when
#: comparing a Phase 3 run against a laptop run.
_TRACKED_PACKAGES = (
    "numpy",
    "qiskit",
    "qiskit-addon-sqd",
    "pyscf",
    "ffsim",
    "mpi4py",
    "sbd-eigensolver",
    "prefect",
    "qcsc-prefect",
)


def _package_versions() -> dict[str, str | None]:
    from importlib.metadata import PackageNotFoundError, version

    out: dict[str, str | None] = {}
    for name in _TRACKED_PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def _git_sha(start: Path | None = None) -> str | None:
    """Short SHA of the checkout this code came from, or ``None`` outside a repo."""
    cwd = str(start or Path(__file__).resolve().parent)
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() or None


def collect_provenance() -> dict[str, Any]:
    """Machine, interpreter, packages, checkout -- everything needed to explain a number."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "git_sha": _git_sha(),
        "packages": _package_versions(),
        # Scheduler identity, when there is one. Makes a Phase 3 report traceable back to
        # the queue entry without the orchestrator having to inject anything.
        "job": {
            key: os.environ[key]
            for key in (
                "SLURM_JOB_ID",
                "SLURM_JOB_NAME",
                "SLURM_NNODES",
                "SLURM_NTASKS",
                "PJM_JOBID",
                "PJM_JOBNAME",
                "PBS_JOBID",
            )
            if key in os.environ
        },
    }


@dataclass
class Report:
    """The record every phase writes.

    ``phase`` and ``execution`` are the only fields expected to differ between an
    otherwise-identical laptop run and supercomputer run. Diffing two reports and finding
    changes anywhere else means the science moved, which is exactly what this tutorial
    claims does *not* happen.
    """

    phase: str
    system: dict[str, Any]
    solver: dict[str, Any]
    execution: dict[str, Any]
    samples: dict[str, Any]
    sqd_params: dict[str, Any]
    sbd_params: dict[str, Any] | None = None
    result: dict[str, Any] = field(default_factory=dict)
    iterations: list[dict[str, Any]] = field(default_factory=list)
    references: dict[str, float] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION
    provenance: dict[str, Any] = field(default_factory=collect_provenance)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "phase": self.phase,
            "system": self.system,
            "solver": self.solver,
            "execution": self.execution,
            "samples": self.samples,
            "sqd_params": self.sqd_params,
            "sbd_params": self.sbd_params,
            "result": self.result,
            "iterations": self.iterations,
            "references": self.references,
            "provenance": self.provenance,
        }

    def write(self, path: Path | str) -> Path:
        """Write atomically, so a killed run never leaves a half-parsed JSON behind."""
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(self.as_dict(), indent=2, sort_keys=False) + "\n")
        tmp.replace(target)
        return target

    def summary_lines(self) -> list[str]:
        """Human-readable tail, printed by every phase so the terminal output matches too."""
        lines = [
            f"phase              : {self.phase}",
            f"system             : {self.system.get('label')} "
            f"({self.system.get('nelec')}e, {self.system.get('norb')}o) "
            f"{self.system.get('num_qubits')}q",
            f"solver             : {self.solver.get('backend')}",
            f"ranks              : {self.execution.get('mpi_ranks')}",
            f"subspace dim       : {self.result.get('subspace_dim'):,}"
            if self.result.get("subspace_dim") is not None
            else "subspace dim       : -",
            f"total energy (Ha)  : {self.result.get('energy_total'):.10f}"
            if self.result.get("energy_total") is not None
            else "total energy (Ha)  : -",
            f"wall time (s)      : {self.result.get('wall_time_s', 0.0):.1f}",
        ]
        energy = self.result.get("energy_total")
        if energy is not None and self.references:
            lines.append("vs classical references:")
            for name, value in sorted(self.references.items(), key=lambda kv: kv[1]):
                delta_mha = (energy - value) * 1000.0
                lines.append(f"  {name:<10} {value:>15.6f}   {delta_mha:+9.1f} mHa")
        return lines
