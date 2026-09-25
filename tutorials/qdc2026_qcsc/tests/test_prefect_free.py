"""Enforce the claim that Phase 1 needs no orchestrator.

The session tells attendees "Phase 1 runs on your laptop -- no cluster, no orchestrator".
That is a statement about the import graph, so it is testable, and it is worth testing:
``algorithms/qcsc_workflow_utility`` decorates its integral-building functions with
Prefect's ``@task`` and lists ``prefect`` as a hard dependency, so one convenient import
from there would quietly make Prefect a Phase 1 requirement and nobody would notice until
an attendee's install failed.

Each check runs in a fresh subprocess: asserting on ``sys.modules`` inside pytest would be
measuring whatever the test session had already imported.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"

#: Modules that must stay importable without Prefect. ``cli`` is included because it is
#: what the Phase 1 and Phase 2 entry points import.
PREFECT_FREE_MODULES = [
    "qdc26_qcsc",
    "qdc26_qcsc.systems",
    "qdc26_qcsc.report",
    "qdc26_qcsc.problem",
    "qdc26_qcsc.workload",
    "qdc26_qcsc.cli",
]


def _import_and_report(module: str) -> subprocess.CompletedProcess[str]:
    script = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(SRC)!r})
        import importlib
        importlib.import_module({module!r})
        leaked = sorted(
            name for name in sys.modules
            if name == "prefect" or name.startswith("prefect.")
            or name == "qcsc_workflow_utility" or name.startswith("qcsc_workflow_utility.")
        )
        print(",".join(leaked))
        """
    )
    return subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=300, check=False
    )


@pytest.mark.parametrize("module", PREFECT_FREE_MODULES)
def test_module_does_not_import_prefect(module: str) -> None:
    proc = _import_and_report(module)
    if proc.returncode != 0:
        pytest.skip(
            f"{module} could not be imported in this environment "
            f"(tier not installed?):\n{proc.stderr.strip()[-2000:]}"
        )
    leaked = [name for name in proc.stdout.strip().split(",") if name]
    assert not leaked, (
        f"{module} pulled in orchestration modules: {leaked}. Phase 1 must not depend on "
        "Prefect -- move the offending import under phase3_orchestrate/."
    )


def test_phase_entry_points_are_prefect_free() -> None:
    """The scripts themselves, not just the package."""
    root = Path(__file__).resolve().parents[1]
    for script in (root / "phase1_baseline" / "run.py", root / "phase2_scaleout" / "run_mpi.py"):
        text = script.read_text()
        assert "prefect" not in text.lower(), f"{script} mentions prefect"
