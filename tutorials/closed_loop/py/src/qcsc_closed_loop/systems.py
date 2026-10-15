"""Registry of molecular systems used by the closed-loop tutorials.

A *system* is just a FCIDUMP file plus the metadata we need to size the run
(number of orbitals/electrons) and to judge the result (reference energies).
Everything here is plain dataclasses -- no Prefect, no pydantic.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path


def repo_root(start: Path | None = None) -> Path:
    """Walk up from ``start`` until the qcsc-prefect checkout root is found."""
    here = (start or Path(__file__).resolve()).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "algorithms" / "sbd" / "data").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not locate the qcsc-prefect repository root "
        "(looked for algorithms/sbd/data above %s)" % here
    )


def tutorial_root() -> Path:
    """Directory of this variant (``tutorials/closed_loop/py``)."""
    return Path(__file__).resolve().parents[2]


def shared_data_root() -> Path:
    """``tutorials/closed_loop/data``, shared by the py/mpi4py/prefect variants."""
    return tutorial_root().parent / "data"


@dataclass(frozen=True)
class System:
    """One target molecule/active space."""

    name: str
    description: str
    norb: int
    nelec: int
    ms2: int = 0
    #: FCIDUMP location, relative to the repository root ...
    fcidump_relpath: str | None = None
    #: ... or relative to the shared tutorial data directory.
    fcidump_tutorial_relpath: str | None = None
    #: Known reference energies in Hartree (e.g. ``{"rhf": ..., "fci": ...}``).
    references: dict[str, float] = field(default_factory=dict)
    #: Exact ffsim simulation of the LUCJ circuit is affordable.
    exact_sim_supported: bool = True
    notes: str = ""

    # --- derived quantities -------------------------------------------------
    @property
    def nelec_a(self) -> int:
        return (self.nelec + self.ms2) // 2

    @property
    def nelec_b(self) -> int:
        return (self.nelec - self.ms2) // 2

    @property
    def nelec_pair(self) -> tuple[int, int]:
        return (self.nelec_a, self.nelec_b)

    @property
    def num_qubits(self) -> int:
        return 2 * self.norb

    @property
    def n_alpha_strings(self) -> int:
        return math.comb(self.norb, self.nelec_a)

    @property
    def full_ci_dim(self) -> int:
        return self.n_alpha_strings * math.comb(self.norb, self.nelec_b)

    @property
    def statevector_bytes(self) -> int:
        """Memory for one complex128 statevector in the fixed-particle sector."""
        return 16 * self.full_ci_dim

    def fcidump_path(self) -> Path:
        """Resolve the FCIDUMP path, honouring the ``<NAME>_FCIDUMP`` override."""
        override = os.environ.get(f"{self.name.upper()}_FCIDUMP")
        if override:
            return Path(override).expanduser().resolve()
        if self.fcidump_relpath is not None:
            return repo_root() / self.fcidump_relpath
        if self.fcidump_tutorial_relpath is not None:
            return shared_data_root() / self.fcidump_tutorial_relpath
        raise ValueError(f"System {self.name!r} declares no FCIDUMP path")

    def summary(self) -> str:
        gib = self.statevector_bytes / 1024**3
        return (
            f"{self.name}: {self.description}\n"
            f"  active space   : {self.nelec}e, {self.norb}o (ms2={self.ms2}) "
            f"-> {self.num_qubits} qubits\n"
            f"  full CI dim    : {self.full_ci_dim:,} "
            f"(statevector {gib:.3f} GiB)\n"
            f"  exact sampling : {'yes' if self.exact_sim_supported else 'no (use --sampler uniform)'}"
        )


SYSTEMS: dict[str, System] = {
    "n2": System(
        name="n2",
        description="N2 at equilibrium, (10e,10o) active space -- the default tutorial system",
        norb=10,
        nelec=10,
        fcidump_tutorial_relpath="n2_10o.fcidump",
        references={
            # RHF/cc-pVDZ in the full basis, and the exact solution inside this
            # active space.  "casci" is the floor for this tutorial: orbital
            # rotations *within* a fixed active space leave the full CI energy
            # invariant, so OO cannot push below it -- what it does is make the
            # sampled determinant subspace reach it with fewer determinants.
            "rhf": -108.95415531,
            "casci": -109.04801890,
        },
        notes="Tracked in ../data/; regenerate with `python scripts/build_n2_fcidump.py`.",
    ),
    "fe2s2": System(
        name="fe2s2",
        description="[Fe2S2] cluster, (30e,20o) active space -> 40 qubits",
        norb=20,
        nelec=30,
        fcidump_relpath="algorithms/sbd/data/fe2s2_40q.fcidump",
        notes=(
            "Exact LUCJ simulation needs ~4 GiB per statevector (peak noticeably "
            "higher); on a laptop use --sampler uniform."
        ),
    ),
    "n2_18o": System(
        name="n2_18o",
        description="N2 in the original 18-orbital active space (from algorithms/sbd/data)",
        norb=18,
        nelec=14,
        fcidump_relpath="algorithms/sbd/data/fcidump_N2_MO.txt",
        exact_sim_supported=False,
        notes="Statevector is ~16 GiB; exact sampling is refused. Use --sampler uniform.",
    ),
}


def get_system(name: str) -> System:
    try:
        return SYSTEMS[name]
    except KeyError:
        raise KeyError(
            f"Unknown system {name!r}. Available: {', '.join(sorted(SYSTEMS))}"
        ) from None


def list_systems() -> str:
    return "\n".join(SYSTEMS[name].summary() for name in sorted(SYSTEMS))
