# Data

## What is already in the repository

The FCIDUMPs are committed, in [`../../../algorithms/sbd/data/`](../../../algorithms/sbd/data/).
A clean checkout runs every phase with no download step.

| `--system` | File | Size | Header |
|---|---|---|---|
| `n2` | `fcidump_N2_MO.txt` | 0.2 MB | `NORB=18, NELEC=14, MS2=0` |
| `fe2s2` | `fe2s2_40q.fcidump` | 1.0 MB | `NORB=20, NELEC=30, MS2=0` |
| `fe4s4` | `fcidump_Fe4S4_MO.txt` | 9.6 MB | `NORB=36, NELEC=54, MS2=0` |

`fcidump_Fe4S4_MO.txt` is the FCIDUMP behind the paper's SQD trajectories. Override any path
with `<SYSTEM>_FCIDUMP`, e.g. `FE4S4_FCIDUMP=/shared/qdc26/fcidump_Fe4S4_MO.txt` — on HPC the
file has to sit somewhere every MPI rank can open.

The registry in [`../src/qdc26_qcsc/systems.py`](../src/qdc26_qcsc/systems.py) records the
expected header for each system and `load_problem` refuses a file that disagrees. A silent
mismatch here yields a plausible-looking wrong energy, which is worse than a crash.

## What is not, and why

**Measured hardware sample pools.** Tens of MB of NumPy archive each, which does not belong
in version control. They are published as GitHub release assets:

```bash
python ../scripts/fetch_data.py --list
python ../scripts/fetch_data.py fe4s4_kingston
```

Downloads are verified against a recorded SHA-256. An asset whose checksum is not yet
recorded in the script refuses to download rather than pulling an unverified binary onto a
demo machine — if you already hold the file, drop it in `samples/` and record its checksum.

| Asset | Contents |
|---|---|
| `fe4s4_kingston` | `[4Fe-4S]` 72q pool from `ibm_kingston`: 5 × 10⁶ shots → 1,955,531 kept (reset mitigation + DD-XY4 + measurement twirling, ~40% retention). The pool behind [`FE4S4_FINAL_RESULTS.md`](../../../docs/2026-07-08/FE4S4_FINAL_RESULTS.md). |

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
