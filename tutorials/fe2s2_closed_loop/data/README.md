# Data

FCIDUMP files used by this tutorial. `systems.py` resolves them; any one can be
overridden with an environment variable, e.g. `N2_FCIDUMP=/path/to/file`.

## `n2_10o.fcidump` (tracked in the repository, 29 KB)

N2 at 1.0975 Å in cc-pVDZ, RHF orbitals, (10e,10o) CASCI active space with the
1s cores folded into `ECORE`. It is committed alongside the Fe2S2 FCIDUMP so
that the tutorial runs without a PySCF generation step first. The generator is
kept for provenance and for building other active spaces; regenerating with the
defaults reproduces the committed file byte for byte:

```bash
python scripts/build_n2_fcidump.py --fci
```

Other active spaces, written somewhere else so the tracked file stays put:

```bash
python scripts/build_n2_fcidump.py --norb 12 --nelec 12 --output /tmp/n2_12o.fcidump
```

Reference energies in this active space, used by `systems.py`:

| quantity | value [Hartree] |
|---|---|
| RHF/cc-pVDZ (full basis) | −108.95415531 |
| CASCI(10e,10o) — exact in this space | −109.04801890 |
| CASSCF(10e,10o) — for context only | −109.12944664 |

CASSCF is *not* a target for this tutorial: it rotates against the frozen core
and virtual orbitals, which the FCIDUMP no longer contains. CASCI is the floor.

## `fe2s2_40q.fcidump` (in the repository)

Lives at [`algorithms/sbd/data/fe2s2_40q.fcidump`](../../../algorithms/sbd/data/fe2s2_40q.fcidump)
(`NORB=20, NELEC=30, MS2=0`, ~0.9 MB). It was restored onto this branch from
`qdc2026-qcsc-tutorial`:

```bash
git checkout qdc2026-qcsc-tutorial -- algorithms/sbd/data/fe2s2_40q.fcidump
```

No published reference energy is registered for it. Exact simulation of the LUCJ
circuit needs ~3.6 GiB per statevector; on a laptop use `--sampler uniform`.

## Other FCIDUMPs in the repository

`algorithms/sbd/data/` also holds `fcidump_N2_MO.txt` (NORB=18, NELEC=14,
registered as system `n2_18o`) and `fcidump_Fe4S4_MO.txt` (NORB=36, NELEC=54,
not registered — far beyond exact simulation).
