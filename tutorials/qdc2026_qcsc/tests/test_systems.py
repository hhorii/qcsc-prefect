"""The registry must agree with the files on disk.

A FCIDUMP whose header disagrees with the registry produces a plausible-looking wrong
energy rather than an error, so this is checked eagerly. The header parse here is
deliberately a dumb regex rather than a PySCF call: these tests must pass at the
``[phase1]`` tier and below, including on a machine where nothing is installed yet.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qdc26_qcsc.systems import SYSTEMS, get_system, repo_root  # noqa: E402

HEADER_RE = re.compile(r"NORB\s*=\s*(\d+)\s*,\s*NELEC\s*=\s*(\d+)\s*,\s*MS2\s*=\s*(\d+)", re.I)


def read_header(path: Path) -> tuple[int, int, int]:
    with path.open() as handle:
        head = handle.read(4096)
    match = HEADER_RE.search(head)
    if match is None:
        raise AssertionError(f"could not parse a FCIDUMP header from {path}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def test_repo_root_contains_data_dir() -> None:
    assert (repo_root() / "algorithms" / "sbd" / "data").is_dir()


@pytest.mark.parametrize("name", sorted(SYSTEMS))
def test_fcidump_present_and_header_matches(name: str) -> None:
    system = get_system(name)
    path = system.fcidump()
    assert path.is_file(), f"{name}: FCIDUMP missing at {path}"
    norb, nelec, ms2 = read_header(path)
    assert (norb, nelec, ms2) == (system.norb, system.nelec, system.ms2), (
        f"{name}: header says ({norb}, {nelec}, {ms2}) but the registry says "
        f"({system.norb}, {system.nelec}, {system.ms2})"
    )


@pytest.mark.parametrize("name", sorted(SYSTEMS))
def test_derived_quantities(name: str) -> None:
    system = get_system(name)
    assert system.nelec_a + system.nelec_b == system.nelec
    assert system.nelec_a - system.nelec_b == system.ms2
    assert system.num_qubits == 2 * system.norb
    assert system.full_ci_dim == math.comb(system.norb, system.nelec_a) * math.comb(
        system.norb, system.nelec_b
    )


def test_fe4s4_is_beyond_exact_diagonalization() -> None:
    """The premise of the whole session: Fe4S4's full CI space is astronomically large.

    If this ever stops holding -- someone shrinks the active space -- the session needs a
    new headline system, so fail loudly rather than quietly demoing something tractable.
    """
    fe4s4 = get_system("fe4s4")
    assert fe4s4.n_alpha_strings == math.comb(36, 27) == 94_143_280
    assert fe4s4.full_ci_dim > 1e15


def test_fe2s2_fits_a_laptop_story() -> None:
    """Fe2S2 is the laptop stand-in: same physics, ~5 orders of magnitude smaller."""
    fe2s2 = get_system("fe2s2")
    assert fe2s2.n_alpha_strings == math.comb(20, 15) == 15_504
    assert fe2s2.full_ci_dim < get_system("fe4s4").full_ci_dim / 1e6
