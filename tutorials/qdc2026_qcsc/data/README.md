# Data

## The three systems, and where each FCIDUMP comes from

| `--system` | File | Size | Header | Where |
|---|---|---|---|---|
| `n2` | `fcidump_N2_MO.txt` | 0.2 MB | `NORB=18, NELEC=14, MS2=0` | committed, [`../../../algorithms/sbd/data/`](../../../algorithms/sbd/data/) |
| `fe2s2` | `fe2s2_40q.fcidump` | 1.0 MB | `NORB=20, NELEC=30, MS2=0` | committed, same directory |
| `fe4s4` | `fcidump_Fe4S4_MO.txt` | 9.6 MB | `NORB=36, NELEC=54, MS2=0` | **fetched** into `fcidump/` (gitignored) |

So `n2` and `fe2s2` run on a clean checkout with no download step. `fe4s4` needs one command:

```bash
python ../scripts/fetch_data.py fe4s4_fcidump     # or: make data-fe4s4
```

9.6 MB of ASCII integrals is more than belongs in a git history that everyone who clones the
repository has to carry, and the file changes when the active space is re-derived. Fetching it
also keeps it out of the way of the *older* Fe4S4 FCIDUMP still tracked at
`algorithms/sbd/data/fcidump_Fe4S4_MO.txt`, which matters more than the size does — see below.

Override any path with `<SYSTEM>_FCIDUMP`, e.g.
`FE4S4_FCIDUMP=/shared/qdc26/fcidump_Fe4S4_MO.txt` — on HPC the file has to sit somewhere
every MPI rank can open.

## Why every FCIDUMP is checksummed

The registry in [`../src/qdc26_qcsc/systems.py`](../src/qdc26_qcsc/systems.py) records both the
expected header **and** the SHA-256 of the file each entry's numbers were produced with, and
`require_fcidump` checks both before anything is read.

The header check alone is not enough, and this is not hypothetical. There are two Fe4S4
integral files in circulation. Both say `NORB=36, NELEC=54, MS2=0`. Only one produced the
UHF/UCCSD/CCSD(T) values this tutorial compares against. Run against the other and SQD
converges happily to an energy that looks entirely reasonable and matches nothing published —
the worst possible failure for a demo, because nothing appears to be wrong. The checksum is
the only check that separates them, so the registry names the wrong one by its hash and
`require_fcidump` reports it as a diagnosis rather than as two hex strings:

```
FCIDUMP checksum mismatch for system 'fe4s4': …/data/fcidump/fcidump_Fe4S4_MO.txt
  expected sha256 0b840102…
  actual   sha256 9a74e203…

That file is the older Fe4S4 integrals still tracked at
algorithms/sbd/data/fcidump_Fe4S4_MO.txt -- same header, different numbers, …
```

If a mismatch is deliberate — a different geometry, a re-localized active space — set
`QDC26_SKIP_FCIDUMP_CHECKSUM=1`, and expect the reference energies to stop applying.

## What else is not in the repository

**Measured hardware sample pools.** Tens of MB of NumPy archive each, which does not belong
in version control. Published as GitHub release assets alongside the Fe4S4 FCIDUMP:

```bash
python ../scripts/fetch_data.py --list
python ../scripts/fetch_data.py fe4s4_kingston
```

Downloads are verified against a recorded SHA-256. An asset whose checksum is not yet
recorded in the script refuses to download rather than pulling an unverified binary onto a
demo machine — if you already hold the file, drop it in `samples/` and record its checksum.

| Asset | Contents |
|---|---|
| `fe4s4_fcidump` | The `[4Fe-4S]` active-space integrals above: (54e, 36o) MS2=0 → 72 qubits, from a broken-symmetry UHF reference. |
| `fe4s4_kingston` | `[4Fe-4S]` 72q pool from `ibm_kingston`: 5 × 10⁶ shots → 1,955,531 kept (reset mitigation + DD-XY4 + measurement twirling, ~40% retention). The pool behind [`FE4S4_FINAL_RESULTS.md`](../../../docs/2026-07-08/FE4S4_FINAL_RESULTS.md). |

Both are staged with `QDC26_DATA_REPO` / `QDC26_DATA_TAG` if you need to pull them from a fork
before the upstream release is public.

## Synthetic samples

With `--counts` omitted, runs generate uniform random bitstrings at the correct α/β Hamming
weights via `generate_counts_bipartite_hamming`. This exercises the entire pipeline and
**will not reproduce any published energy** — it is not a quantum sample. Every report
records `samples.source`, so a synthetic run is never mistaken for a measured one after the
fact.

## Reference energies

`refs_<system>.json` holds classical anchors and is generated, not committed:

```bash
make refs SYSTEM=fe2s2
```

That reuses the repo's existing Prefect-free generator,
[`algorithms/sbd/sweep/build_fe2s2_refs.py`](../../../algorithms/sbd/sweep/build_fe2s2_refs.py),
which computes UHF, RHF, UCCSD, CCSD(T), HCI and DMRG from a FCIDUMP header. It is
molecule-agnostic despite the name. HCI is skipped above `HCI_MAX_NORB` (default 24) because
selected CI on a 36-orbital space hangs for hours, and DMRG needs `block2`, so a partial
`refs.json` is normal and the tooling reads whatever keys are present.

Fe4S4 anchors are hardcoded in `systems.py` from
[`FE4S4_FINAL_RESULTS.md`](../../../docs/2026-07-08/FE4S4_FINAL_RESULTS.md) (UHF −325.998743,
UCCSD −326.867807, CCSD(T) −327.176189 Ha). A generated `refs_fe4s4.json` overrides them,
because the file you can regenerate is the one whose provenance you control.
