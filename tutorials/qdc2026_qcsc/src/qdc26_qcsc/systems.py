"""System registry: *what* we diagonalize, independent of *where* it is diagonalized.

The claim the QDC 2026 QCSC session makes is that the three phases differ only in the
execution backend -- "not the science". That claim is only credible if the science is a
parameter of every entry point rather than a property of a phase. So every ``run.py`` in
this tutorial takes ``--system {n2,fe2s2,fe4s4}`` and every phase accepts every system;
what changes between phases is whether the chosen system is *tractable* there, not
whether it is *expressible* there.

FCIDUMP files live in the repository (``algorithms/sbd/data/``) and are resolved relative
to the repo root, so a clean checkout runs without a download step. Each path can be
overridden with ``<NAME>_FCIDUMP`` (e.g. ``FE4S4_FCIDUMP=/scratch/…``), matching the
convention already used by ``algorithms/sbd/sweep/``; on an HPC system the FCIDUMP
usually needs to sit on a shared filesystem visible to every MPI rank.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["System", "SYSTEMS", "get_system", "system_names"]


def repo_root() -> Path:
    """Locate the qcsc-prefect checkout that holds ``algorithms/sbd/data/``.

    Walks up from this file, which works for an editable install (the normal case for a
    tutorial). ``QCSC_PREFECT_ROOT`` overrides it, which is what a non-editable install
    or a relocated data directory needs.
    """
    env = os.environ.get("QCSC_PREFECT_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "algorithms" / "sbd" / "data").is_dir():
            return parent
    # Fall back to the layout this file ships in:
    #   <root>/tutorials/qdc2026_qcsc/src/qdc26_qcsc/systems.py
    return here.parents[4]


@dataclass(frozen=True)
class System:
    """One active space, with everything needed to run it and to judge the answer."""

    name: str
    label: str
    norb: int
    nelec: int
    ms2: int
    fcidump_relpath: str
    #: Classical reference energies in Hartree, with provenance in ``source``. Only
    #: values we can point at a document for are recorded here; everything else is left
    #: to ``data/refs.json`` (see :func:`load_references`).
    references: dict[str, float] = field(default_factory=dict)
    reference_source: str = ""
    notes: str = ""

    # --- derived quantities -------------------------------------------------------
    @property
    def nelec_a(self) -> int:
        return (self.nelec + self.ms2) // 2

    @property
    def nelec_b(self) -> int:
        return (self.nelec - self.ms2) // 2

    @property
    def nelec_tuple(self) -> tuple[int, int]:
        return (self.nelec_a, self.nelec_b)

    @property
    def num_qubits(self) -> int:
        """Qubits under Jordan-Wigner: one per spin orbital."""
        return 2 * self.norb

    @property
    def n_alpha_strings(self) -> int:
        return math.comb(self.norb, self.nelec_a)

    @property
    def n_beta_strings(self) -> int:
        return math.comb(self.norb, self.nelec_b)

    @property
    def full_ci_dim(self) -> int:
        """Dimension of the full CI space -- the number this tutorial exists to dodge."""
        return self.n_alpha_strings * self.n_beta_strings

    def fcidump(self) -> Path:
        """Path to the FCIDUMP, honouring ``<NAME>_FCIDUMP``."""
        override = os.environ.get(f"{self.name.upper()}_FCIDUMP")
        if override:
            return Path(override).expanduser()
        return repo_root() / self.fcidump_relpath

    def describe(self) -> str:
        return (
            f"{self.label}: ({self.nelec}e, {self.norb}o) MS2={self.ms2} "
            f"-> {self.num_qubits} qubits, "
            f"{self.n_alpha_strings:,} alpha strings, "
            f"full-CI dim {self.full_ci_dim:.3e}"
        )


SYSTEMS: dict[str, System] = {
    "n2": System(
        name="n2",
        label="N2",
        norb=18,
        nelec=14,
        ms2=0,
        fcidump_relpath="algorithms/sbd/data/fcidump_N2_MO.txt",
        notes=(
            "Install smoke test. Not the smallest active space here -- its full-CI space "
            "(1.0e9) is actually larger than Fe2S2's -- but it is closed-shell and only "
            "weakly correlated, so the SQD loop converges in a few iterations at a small "
            "subspace size. Use it to prove the plumbing works, never to make a point "
            "about strong correlation or about HPC."
        ),
    ),
    "fe2s2": System(
        name="fe2s2",
        label="[2Fe-2S]",
        norb=20,
        nelec=30,
        ms2=0,
        fcidump_relpath="algorithms/sbd/data/fe2s2_40q.fcidump",
        notes=(
            "The laptop-scale open-shell Fe-S system. Same physics as Fe4S4 (strongly "
            "correlated, multireference, needs a broken-symmetry UHF reference) at a "
            "subspace size a single process can hold. Classical anchors -- UHF, UCCSD, "
            "CCSD(T), HCI, DMRG -- are reproducible with "
            "algorithms/sbd/sweep/build_fe2s2_refs.py."
        ),
    ),
    "fe4s4": System(
        name="fe4s4",
        label="[4Fe-4S]",
        norb=36,
        nelec=54,
        ms2=0,
        fcidump_relpath="algorithms/sbd/data/fcidump_Fe4S4_MO.txt",
        references={
            "UHF": -325.998743,
            "UCCSD": -326.867807,
            "CCSD(T)": -327.176189,
        },
        reference_source="docs/2026-07-08/FE4S4_FINAL_RESULTS.md",
        notes=(
            "The session's headline system. Full CI is ~8.9e15 determinants, so exact "
            "classical diagonalization is out of reach and the subspace itself stops "
            "fitting in one process -- which is the whole argument for Phase 2 and 3. "
            "This is the FCIDUMP behind the paper's SQD trajectories."
        ),
    ),
}


def system_names() -> list[str]:
    return list(SYSTEMS)


def get_system(name: str) -> System:
    try:
        return SYSTEMS[name]
    except KeyError:
        raise SystemExit(
            f"unknown --system {name!r}; choose one of {', '.join(SYSTEMS)}"
        ) from None


def load_references(system: System, refs_path: Path | None = None) -> dict[str, float]:
    """Merge the hardcoded references with a generated ``refs.json``, if one exists.

    The generated file wins on conflict: it is the one the user can regenerate and
    therefore the one whose provenance they control.
    """
    import json

    refs = dict(system.references)
    if refs_path is None:
        refs_path = Path(__file__).resolve().parents[2] / "data" / f"refs_{system.name}.json"
    if refs_path.is_file():
        refs.update({str(k): float(v) for k, v in json.loads(refs_path.read_text()).items()})
    return refs
