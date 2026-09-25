"""System registry: *what* we diagonalize, independent of *where* it is diagonalized.

The claim the QDC 2026 QCSC session makes is that the three phases differ only in the
execution backend -- "not the science". That claim is only credible if the science is a
parameter of every entry point rather than a property of a phase. So every ``run.py`` in
this tutorial takes ``--system {n2,fe2s2,fe4s4}`` and every phase accepts every system;
what changes between phases is whether the chosen system is *tractable* there, not
whether it is *expressible* there.

FCIDUMP paths are resolved relative to the repo root. The small ones are committed, so a
clean checkout runs ``n2`` and ``fe2s2`` with no download step; Fe4S4's is 9.6 MB and is
fetched instead (``python scripts/fetch_data.py fe4s4_fcidump``). Each path can be
overridden with ``<NAME>_FCIDUMP`` (e.g. ``FE4S4_FCIDUMP=/scratch/…``), matching the
convention already used by ``algorithms/sbd/sweep/``; on an HPC system the FCIDUMP
usually needs to sit on a shared filesystem visible to every MPI rank.

Each entry records the SHA-256 of the file it was validated against, because the header
check in :mod:`qdc26_qcsc.problem` cannot see integrals: two files can both say
``NORB=36, NELEC=54, MS2=0`` and hold different numbers, and the run would report a
plausible-looking energy that matches no published value. ``known_bad_sha256`` names the
wrong files we know about by name, so a mismatch reads as a diagnosis rather than as a
hex string.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "System",
    "SYSTEMS",
    "get_system",
    "system_names",
    "load_references",
    "require_fcidump",
    "sha256_of",
]

#: Set to skip the FCIDUMP checksum verification in :func:`require_fcidump`. The escape
#: hatch exists for a deliberately modified integral file (a different geometry, a
#: re-localized active space); it is not for silencing a surprise.
SKIP_CHECKSUM_ENV = "QDC26_SKIP_FCIDUMP_CHECKSUM"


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
    #: SHA-256 of the FCIDUMP this entry's numbers were produced with. ``None`` means we
    #: have not pinned one, which is a gap rather than a policy.
    sha256: str | None = None
    #: ``{sha256: what it actually is}`` for files that are the *wrong* FCIDUMP for this
    #: system. Lets :func:`require_fcidump` say which wrong file you have.
    known_bad_sha256: dict[str, str] = field(default_factory=dict)
    #: ``scripts/fetch_data.py`` asset name, when the FCIDUMP is a fetched release asset
    #: rather than a committed file. Drives the hint in :func:`require_fcidump`.
    fetch_asset: str | None = None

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
        sha256="a7e3228e7bac4b783ba46620cb351cf52f733d270b9f7c887ecf88a37ae0828f",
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
        sha256="bd6ef31773f7b082171f73faa6c98924948e2c250b6fbec74504d64361c8c6c7",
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
        # Fetched, not committed: 9.6 MB is too much to carry in git, and pointing at the
        # in-repo algorithms/sbd/data/ copy would be worse than useless -- that file is an
        # older Fe4S4 integral set with a byte-identical header, so nothing but a checksum
        # can tell it apart from the one the paper's numbers came from.
        fcidump_relpath="tutorials/qdc2026_qcsc/data/fcidump/fcidump_Fe4S4_MO.txt",
        sha256="0b840102a4894fee4648944f2bf3bb5d85828deb4b7e71b964136bbc4c9e01ce",
        known_bad_sha256={
            "9a74e2035f76218f1d02aa641a5be256c0b685f0382b1612fc261117dd1b6e93": (
                "the older Fe4S4 integrals still tracked at "
                "algorithms/sbd/data/fcidump_Fe4S4_MO.txt -- same header, different "
                "numbers, and not the file this registry entry's reference energies were "
                "produced with. Fetch the published asset instead of copying that one."
            ),
        },
        fetch_asset="fe4s4_fcidump",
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
            "This is the FCIDUMP behind the paper's SQD trajectories; fetch it with "
            "`python scripts/fetch_data.py fe4s4_fcidump`."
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


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file, read in chunks so a 9.6 MB FCIDUMP is not held twice in memory."""
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def require_fcidump(system: System, path: Path | None = None) -> Path:
    """Return the FCIDUMP path for ``system``, failing loudly if it is absent or wrong.

    Two failures are worth distinguishing, because the fix differs:

    * **Missing.** For a fetched system the fix is a download command, not a bug report,
      so we print that command.
    * **Present but not the file the registry was validated against.** This is the
      dangerous one. The header check in :mod:`qdc26_qcsc.problem` compares
      ``NORB``/``NELEC``/``MS2`` only, and two Fe4S4 integral files can agree on all
      three while holding different numbers -- the run then converges to a perfectly
      plausible energy that matches no published value. ``known_bad_sha256`` lets us say
      *which* wrong file it is instead of printing two hex strings and leaving the reader
      to guess.

    Set ``QDC26_SKIP_FCIDUMP_CHECKSUM=1`` when the mismatch is deliberate -- a different
    geometry, a re-localized active space. Expect the energies to stop matching the
    references, which is the point.

    Args:
        system: Registry entry.
        path: Explicit override; skips ``<NAME>_FCIDUMP`` resolution but is still checked.

    Returns:
        The resolved, existing, verified path.

    Raises:
        SystemExit: On a missing file or a checksum mismatch.
    """
    resolved = Path(path).expanduser() if path is not None else system.fcidump()

    if not resolved.is_file():
        lines = [f"FCIDUMP not found for system {system.name!r}: {resolved}"]
        if system.fetch_asset:
            # Name the registry's file, not resolved.name: when an override pointed
            # somewhere wrong, the reader needs to know what they were meant to have.
            lines += [
                "",
                f"This one is not committed ({Path(system.fcidump_relpath).name} is too "
                f"large for git). Fetch it:",
                f"    python scripts/fetch_data.py {system.fetch_asset}",
            ]
        else:
            lines.append(
                "Expected it in the repository checkout -- is this a shallow or partial clone?"
            )
        lines += [
            "",
            "If your copy lives elsewhere (a shared filesystem, a scratch directory), set",
            f"    {system.name.upper()}_FCIDUMP=<path>",
            "or point QCSC_PREFECT_ROOT=<repo root> at the checkout.",
        ]
        raise SystemExit("\n".join(lines))

    if system.sha256 is None or os.environ.get(SKIP_CHECKSUM_ENV):
        return resolved

    actual = sha256_of(resolved)
    if actual == system.sha256:
        return resolved

    lines = [
        f"FCIDUMP checksum mismatch for system {system.name!r}: {resolved}",
        f"  expected sha256 {system.sha256}",
        f"  actual   sha256 {actual}",
    ]
    diagnosis = system.known_bad_sha256.get(actual)
    if diagnosis:
        lines += ["", f"That file is {diagnosis}"]
    else:
        lines += [
            "",
            "This is not a file we recognize. The header check cannot catch a wrong "
            "integral file with a matching header, so the run would have reported an "
            "energy that looks reasonable and means nothing.",
        ]
    if system.fetch_asset:
        lines += [
            "",
            "Re-fetch the validated file:",
            f"    python scripts/fetch_data.py {system.fetch_asset} --force",
        ]
    lines += [
        "",
        f"If the difference is deliberate, set {SKIP_CHECKSUM_ENV}=1 -- and do not expect "
        f"the reference energies to apply.",
    ]
    raise SystemExit("\n".join(lines))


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
