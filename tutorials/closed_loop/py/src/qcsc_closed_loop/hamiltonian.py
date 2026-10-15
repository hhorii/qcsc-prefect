"""FCIDUMP -> RHF -> CCSD, without Prefect.

This mirrors ``qcsc_workflow_utility.chem.compute_molecular_integrals_from_fcidump``
(see ``algorithms/qcsc_workflow_utility/src/qcsc_workflow_utility/chem.py``) but
returns a plain frozen dataclass so the tutorial has no workflow dependencies.
"""

from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Hamiltonian:
    """Electronic structure data in a (molecular) orbital basis.

    Attributes:
        one_body_tensor: ``h1[p, q]`` in the MO basis.
        two_body_tensor: ``h2[p, q, r, s]`` in chemist notation ``(pq|rs)``.
        nuclear_repulsion_energy: constant energy offset (``ECORE`` of the FCIDUMP).
        num_orbitals: number of spatial orbitals.
        num_electrons: ``(n_alpha, n_beta)``.
        t2: CCSD doubles amplitudes, used to seed the LUCJ ansatz.
        initial_occupancy: per-spin natural occupancies, used by configuration recovery.
        hf_energy: the mean-field energy in this basis (useful as a sanity floor).
        ccsd_energy: the CCSD total energy in this basis, if CCSD was run.
    """

    one_body_tensor: np.ndarray
    two_body_tensor: np.ndarray
    nuclear_repulsion_energy: float
    num_orbitals: int
    num_electrons: tuple[int, int]
    t2: np.ndarray | None = None
    initial_occupancy: tuple[np.ndarray, np.ndarray] | None = None
    hf_energy: float | None = None
    ccsd_energy: float | None = None
    spin_sq: float = 0.0

    def replace(self, **changes) -> "Hamiltonian":
        return dataclasses.replace(self, **changes)


def load_hamiltonian(
    fcidump_file: str | Path,
    *,
    run_ccsd: bool = True,
    verbose: int = 0,
) -> Hamiltonian:
    """Read a FCIDUMP, converge RHF, and (optionally) run CCSD for ``t2``."""
    from pyscf import ao2mo, cc, scf, tools

    fcidump_file = str(fcidump_file)
    fcidump = tools.fcidump.read(fcidump_file)
    mol_data = tools.fcidump.to_scf(fcidump_file)
    mol_data.verbose = verbose

    mf = scf.newton(mol_data)
    mf.verbose = verbose
    # FCIDUMP integrals carry no usable point-group information.
    mf.symmetry = False

    norb = int(fcidump["NORB"])
    nelec = int(fcidump["NELEC"])
    ms2 = int(fcidump.get("MS2", 0))
    num_elec_a = (nelec + ms2) // 2
    num_elec_b = (nelec - ms2) // 2

    # Start from a clean closed-shell guess; the generic FCIDUMP guess is poor.
    dm0 = np.zeros((norb, norb))
    for i in range(num_elec_a):
        dm0[i, i] = 2.0
    with warnings.catch_warnings():
        # The Mole that ``fcidump.to_scf`` builds overrides ``energy_nuc``, and
        # PySCF warns about that while serializing it. Harmless here.
        warnings.filterwarnings("ignore", message=r"Function mol\.dumps drops attribute")
        mf.kernel(dm0=dm0)
    if not mf.converged:
        raise RuntimeError(f"RHF did not converge for {fcidump_file}")

    mo_coeff = mf.mo_coeff
    h1 = mo_coeff.T @ mf.get_hcore() @ mo_coeff
    h2 = ao2mo.full(mf._eri, mo_coeff, compact=False).reshape((norb,) * 4)

    t2 = None
    ccsd_energy = None
    if run_ccsd:
        with warnings.catch_warnings():
            # The Mole that ``fcidump.to_scf`` builds overrides ``energy_nuc``,
            # which PySCF warns about while dumping flags. Harmless here.
            warnings.filterwarnings(
                "ignore", message=r"Function mol\.dumps drops attribute"
            )
            ccsd = cc.CCSD(mf)
            ccsd.verbose = verbose
            _, _, t2 = ccsd.kernel()
        ccsd_energy = float(ccsd.e_tot)

    occ = _natural_occupancies(mf, norb)

    return Hamiltonian(
        one_body_tensor=np.ascontiguousarray(h1),
        two_body_tensor=np.ascontiguousarray(h2),
        nuclear_repulsion_energy=float(fcidump["ECORE"]),
        num_orbitals=norb,
        num_electrons=(num_elec_a, num_elec_b),
        t2=t2,
        initial_occupancy=occ,
        hf_energy=float(mf.e_tot),
        ccsd_energy=ccsd_energy,
    )


def _natural_occupancies(mf, norb: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-spin occupancies from the mean-field 1-RDM (closed shell)."""
    import scipy.linalg

    occ, _ = scipy.linalg.eigh(mf.make_rdm1())
    occ = (occ / 2.0)[::-1]
    occ = np.clip(np.asarray(occ, dtype=float), 0.0, 1.0)
    return (occ.copy(), occ.copy())


def electronic_energy(
    ham: Hamiltonian,
    rdm1: np.ndarray,
    rdm2: np.ndarray,
) -> float:
    """Total energy from spin-summed RDMs.

    ``rdm1[p, q] = <p^ q>`` and ``rdm2`` is in the same chemist-ordered
    ``(pq|rs)`` convention as :attr:`Hamiltonian.two_body_tensor`.
    """
    e1 = float(np.einsum("pq,pq->", ham.one_body_tensor, rdm1))
    e2 = 0.5 * float(np.einsum("pqrs,pqrs->", ham.two_body_tensor, rdm2))
    return ham.nuclear_repulsion_energy + e1 + e2


def _fake_mean_field(ham: Hamiltonian, verbose: int = 0):
    """An RHF object whose orbitals are *exactly* the current basis.

    Follows PySCF's "customizing the Hamiltonian" recipe (the number of AOs is
    inferred from the shape of ``get_hcore``).  Crucially we do **not** call
    ``mf.kernel()``: converging SCF here would re-canonicalize the orbitals and
    throw away the rotation that orbital optimization just found.  Instead the
    MO coefficients are fixed to the identity.
    """
    from pyscf import ao2mo, gto, scf

    norb = ham.num_orbitals
    num_elec_a, num_elec_b = ham.num_electrons
    if num_elec_a != num_elec_b:
        raise ValueError("Only closed-shell systems are supported")

    mol = gto.M(verbose=verbose)
    mol.nelectron = num_elec_a + num_elec_b
    mol.incore_anyway = True

    h1 = np.asarray(ham.one_body_tensor, dtype=float)
    mf = scf.RHF(mol)
    mf.verbose = verbose
    mf.get_hcore = lambda *args: h1
    mf.get_ovlp = lambda *args: np.eye(norb)
    mf._eri = ao2mo.restore(8, np.asarray(ham.two_body_tensor, dtype=float), norb)

    mo_occ = np.zeros(norb)
    mo_occ[:num_elec_a] = 2.0
    mf.mo_coeff = np.eye(norb)
    mf.mo_occ = mo_occ
    fock = mf.get_fock(dm=mf.make_rdm1())
    mf.mo_energy = np.diag(fock)
    mf.converged = True
    mf.e_tot = float(mf.energy_elec(dm=mf.make_rdm1())[0]) + ham.nuclear_repulsion_energy
    return mf


def refresh_ccsd(ham: Hamiltonian, *, verbose: int = 0) -> Hamiltonian:
    """Re-run CCSD **in the current orbital basis** and update ``t2``.

    Used after an orbital rotation: the old ``t2`` amplitudes describe the old
    basis, so the LUCJ circuit of the next iteration must be re-seeded.  The
    mean-field energy in this basis is also recorded, which is a useful check
    that the rotation did not wreck the reference determinant.
    """
    from pyscf import cc

    with warnings.catch_warnings():
        # The hand-made Mole carries non-serializable overrides; PySCF warns
        # about that while dumping flags, which is harmless here.
        warnings.filterwarnings("ignore", message=r"Function mol\.dumps drops attribute")
        mf = _fake_mean_field(ham, verbose=verbose)
        ccsd = cc.CCSD(mf)
        ccsd.verbose = verbose
        _, _, t2 = ccsd.kernel()
    return ham.replace(
        t2=t2,
        hf_energy=float(mf.e_tot),
        # mf.e_tot already carries the nuclear repulsion.
        ccsd_energy=float(ccsd.e_tot),
    )
