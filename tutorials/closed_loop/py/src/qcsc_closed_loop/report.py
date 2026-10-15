"""Reporting: a provenance-carrying JSON file, a text table, and a plot."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .closed_loop import ClosedLoopResult

__all__ = [
    "environment_info",
    "iteration_table",
    "recovery_table",
    "save_report",
    "plot_trajectory",
]

_TRACKED_PACKAGES = (
    "numpy",
    "scipy",
    "pyscf",
    "ffsim",
    "qiskit",
    "qiskit-addon-sqd",
    "sbd-eigensolver",
)


def environment_info() -> dict:
    """Interpreter, platform, package versions and git SHA, for reproducibility."""
    packages = {}
    for name in _TRACKED_PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "git_sha": _git_sha(),
    }


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def iteration_table(result: ClosedLoopResult) -> str:
    """Fixed-width trajectory table (``E_oo`` is the non-variational model energy)."""
    header = (
        f"{'it':>3} {'E_diag':>15} {'E_oo(model)':>15} {'E_rediag':>15} "
        f"{'|grad|':>10} {'max|x|':>8} {'OO':>4} {'trust':>7} {'dim':>12} "
        f"{'S^2':>7} {'time[s]':>8}"
    )
    lines = [header, "-" * len(header)]
    for r in result.records:
        lines.append(
            f"{r.iteration:>3} {r.energy_diag:>15.8f} {r.energy_oo_model:>15.8f} "
            f"{r.energy_rediag:>15.8f} {r.oo_grad_norm:>10.2e} {r.oo_max_step:>8.3f} "
            f"{'keep' if r.oo_accepted else 'rej':>4} {r.trust_radius:>7.3f} "
            f"{r.subspace_dim:>12,} {r.spin_square:>7.3f} {r.wall_time:>8.1f}"
        )
    tail = [""]
    if result.hf_energy is not None:
        tail.append(f"RHF        = {result.hf_energy:.8f}")
    if result.ccsd_energy is not None:
        tail.append(f"CCSD       = {result.ccsd_energy:.8f}")
    for name, value in sorted(result.system.references.items()):
        tail.append(f"{name:<10} = {value:.8f}")
    if result.best_energy is not None:
        tail.append(f"best SQD   = {result.best_energy:.8f}")
    tail.append(result.stop_reason)
    return "\n".join(lines + tail)


def recovery_table(result: ClosedLoopResult) -> str:
    """Per-batch detail of the inner recovery loop, one row per pass.

    ``spread`` is the gap between the worst and the best batch of that pass: it
    says how much the choice of subspace was worth, and so whether raising
    ``n_batches`` would buy anything.
    """
    header = (
        f"{'it':>3} {'cr':>3} {'best':>5} {'E_best':>15} {'spread':>10} "
        f"{'dim':>12} {'kept':>8} {'carry':>7} {'S^2':>7} {'time[s]':>8}"
    )
    lines = [header, "-" * len(header)]
    for record in result.records:
        for r in record.recovery:
            spread = max(r.batch_energies) - r.energy
            lines.append(
                f"{record.iteration:>3} {r.recovery_iteration:>3} "
                f"{r.best_batch + 1:>2}/{len(r.batch_energies):<2} "
                f"{r.energy:>15.8f} {spread:>10.2e} {r.subspace_dim:>12,} "
                f"{r.num_unique_strings:>8,} {r.num_carryover:>7,} "
                f"{r.spin_square:>7.3f} {r.wall_time:>8.1f}"
            )
    return "\n".join(lines)


def save_report(result: ClosedLoopResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"environment": environment_info(), **result.to_dict()}
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def plot_trajectory(result: ClosedLoopResult, *, ax=None, reference: str | None = None):
    """Plot the energy trajectory (returns the matplotlib axes)."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    iterations = [r.iteration for r in result.records]
    ax.plot(iterations, [r.energy_diag for r in result.records], "o--", label="E_diag")
    ax.plot(
        iterations,
        [r.energy_rediag for r in result.records],
        "s-",
        label="E_rediag (after OO)",
    )
    if result.hf_energy is not None:
        ax.axhline(result.hf_energy, color="gray", ls=":", label="RHF")
    if result.ccsd_energy is not None:
        ax.axhline(result.ccsd_energy, color="tab:green", ls=":", label="CCSD")
    ref_value = result.system.references.get(reference) if reference else None
    if ref_value is not None:
        ax.axhline(ref_value, color="k", ls="-", lw=1, label=reference)

    ax.set_xlabel("iteration")
    ax.set_ylabel("energy [Hartree]")
    ax.set_title(f"Closed-loop SQD + OO: {result.system.name}")
    ax.legend(fontsize="small")
    return ax
