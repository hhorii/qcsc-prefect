#!/usr/bin/env python
"""Generate the small N2 active-space FCIDUMP used by the tutorial.

N2 at its equilibrium bond length in cc-pVDZ, with a (10e,10o) active space
taken around the Fermi level (the 1s cores are frozen).  That is small enough
that the LUCJ circuit can be simulated exactly on a laptop and that PySCF can
produce an exact FCI reference for comparison.

    python scripts/build_n2_fcidump.py            # -> data/n2_10o.fcidump
    python scripts/build_n2_fcidump.py --fci      # also print the FCI reference
"""

from __future__ import annotations

import argparse
from pathlib import Path

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data" / "n2_10o.fcidump"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bond-length", type=float, default=1.0975, help="N-N distance [Angstrom]")
    parser.add_argument("--basis", default="cc-pvdz")
    parser.add_argument("--norb", type=int, default=10, help="active spatial orbitals")
    parser.add_argument("--nelec", type=int, default=10, help="active electrons")
    parser.add_argument("--fci", action="store_true", help="also compute the exact FCI energy")
    args = parser.parse_args(argv)

    from pyscf import gto, mcscf, scf, tools

    mol = gto.M(
        atom=f"N 0 0 0; N 0 0 {args.bond_length}",
        basis=args.basis,
        symmetry=False,
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    print(f"RHF/{args.basis} = {mf.e_tot:.8f} Hartree")

    # CASCI defines the active space and gives us the active-space integrals.
    casci = mcscf.CASCI(mf, args.norb, args.nelec)
    h1, ecore = casci.get_h1eff()
    h2 = casci.get_h2eff()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tools.fcidump.from_integrals(
        str(args.output),
        h1,
        h2,
        args.norb,
        args.nelec,
        nuc=ecore,
        ms=0,
        tol=1e-12,
    )
    print(f"wrote {args.output} ({args.nelec}e, {args.norb}o)")

    if args.fci:
        casci.verbose = 0
        casci.kernel()
        print(f"CASCI({args.nelec}e,{args.norb}o) = {casci.e_tot:.8f} Hartree")
        print(
            "Put this value into systems.py as the 'casci' reference for "
            "system 'n2' so the loop can be judged against it."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
