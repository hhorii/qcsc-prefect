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

from qdc26_qcsc.systems import (  # noqa: E402
    SYSTEMS,
    get_system,
    repo_root,
    require_fcidump,
    sha256_of,
)

HEADER_RE = re.compile(r"NORB\s*=\s*(\d+)\s*,\s*NELEC\s*=\s*(\d+)\s*,\s*MS2\s*=\s*(\d+)", re.I)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(filename: str):
    """Import a ``scripts/`` file by path.

    They are deliberately not a package: both must be runnable with a bare ``python3`` on a
    machine where nothing is installed. Registering the module in ``sys.modules`` before
    executing it is not optional -- a frozen dataclass in an unregistered module fails to
    resolve its own annotations.
    """
    import importlib.util

    name = f"_qdc26_script_{filename.replace('.', '_')}"
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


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
    if not path.is_file():
        if system.fetch_asset:
            pytest.skip(
                f"{name}: FCIDUMP not fetched yet "
                f"(python scripts/fetch_data.py {system.fetch_asset})"
            )
        pytest.fail(f"{name}: FCIDUMP missing at {path}")
    norb, nelec, ms2 = read_header(path)
    assert (norb, nelec, ms2) == (system.norb, system.nelec, system.ms2), (
        f"{name}: header says ({norb}, {nelec}, {ms2}) but the registry says "
        f"({system.norb}, {system.nelec}, {system.ms2})"
    )


@pytest.mark.parametrize("name", sorted(SYSTEMS))
def test_fcidump_checksum_matches_registry(name: str) -> None:
    """The header check above cannot see integrals; this is what actually pins the file.

    Skipped rather than failed when the file is absent -- a fetched asset is allowed to be
    missing, and a committed one has already failed the test above.
    """
    system = get_system(name)
    path = system.fcidump()
    if not path.is_file():
        pytest.skip(f"{name}: FCIDUMP not present at {path}")
    assert system.sha256 is not None, f"{name}: no checksum pinned in the registry"
    actual = sha256_of(path)
    assert actual == system.sha256, (
        f"{name}: {path} is not the file the registry was validated against.\n"
        f"  {system.known_bad_sha256.get(actual, 'unrecognized file')}"
    )


def test_known_bad_checksums_are_not_the_expected_one() -> None:
    """A typo that listed the good checksum as bad would make every run fail confusingly."""
    for name, system in SYSTEMS.items():
        assert system.sha256 not in system.known_bad_sha256, (
            f"{name}: the pinned checksum also appears in known_bad_sha256"
        )


def test_check_env_fcidump_table_matches_the_registry() -> None:
    """``check_env.py`` duplicates the FCIDUMP paths because it must run before the install.

    A duplicate is fine; a *stale* duplicate sends people to the wrong file, so pin it here.
    """
    module = load_script("check_env.py")
    expected = {
        name: (system.fcidump_relpath, system.fetch_asset)
        for name, system in SYSTEMS.items()
    }
    assert module.FCIDUMPS == expected


def test_fetch_data_asset_agrees_with_the_registry() -> None:
    """The downloader and the registry must pin the same bytes to the same place.

    If they disagree, ``fetch_data.py`` reports success and the very next run reports a
    checksum mismatch -- a confusing loop for a demo machine to be stuck in.
    """
    module = load_script("fetch_data.py")
    for name, system in SYSTEMS.items():
        if system.fetch_asset is None:
            continue
        asset = module.ASSETS.get(system.fetch_asset)
        assert asset is not None, f"{name}: no {system.fetch_asset!r} entry in fetch_data.py"
        assert asset.sha256 == system.sha256, f"{name}: checksums disagree"
        assert asset.dest.resolve() == (repo_root() / system.fcidump_relpath).resolve(), (
            f"{name}: fetch_data.py downloads to {asset.dest}, but the registry reads "
            f"{repo_root() / system.fcidump_relpath}"
        )


def test_require_fcidump_explains_how_to_fetch(tmp_path: Path) -> None:
    """A missing fetched file must produce the download command, not a bare stat error."""
    fe4s4 = get_system("fe4s4")
    assert fe4s4.fetch_asset == "fe4s4_fcidump"
    with pytest.raises(SystemExit) as excinfo:
        require_fcidump(fe4s4, tmp_path / "nonexistent.txt")
    message = str(excinfo.value)
    assert "fetch_data.py fe4s4_fcidump" in message


def test_require_fcidump_names_the_wrong_file(tmp_path: Path) -> None:
    """The failure mode this whole mechanism exists for: right header, wrong integrals."""
    fe4s4 = get_system("fe4s4")
    decoy = tmp_path / "fcidump_Fe4S4_MO.txt"
    decoy.write_text("&FCI NORB=36,NELEC=54,MS2=0,\n&END\n")
    with pytest.raises(SystemExit) as excinfo:
        require_fcidump(fe4s4, decoy)
    assert "checksum mismatch" in str(excinfo.value)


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
