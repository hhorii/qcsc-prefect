# QDC 2026 — Laptop setup

Getting Phase 1 running on your own machine. Everything here happens in
[`tutorials/qdc2026_qcsc/`](https://github.com/qiskit-community/qcsc-prefect/tree/main/tutorials/qdc2026_qcsc);
paths below are relative to it.

## Run the environment check first

```bash
git clone https://github.com/qiskit-community/qcsc-prefect.git
cd qcsc-prefect/tutorials/qdc2026_qcsc
python3 scripts/check_env.py
```

`check_env.py` uses **only the standard library** and imports nothing heavy, so it runs before
you have installed anything — including on a Python too old for the tutorial itself. It reports
which of the four install tiers this machine can support and, for each thing it cannot find,
the command that fixes it.

Run it before `pip install`, not after. The failure it is designed to prevent is a
twenty-minute `sbd-eigensolver` compile that dies on a missing `mpi.h`.

## Per-OS prerequisites

| OS | `[phase1]` (wheels only) | `[phase1-sbd]` / `[phase2]` (compiles) |
|---|---|---|
| **macOS** (Apple silicon or Intel) | Python ≥ 3.12. Xcode command line tools. | `brew install libomp open-mpi`. Apple clang ships no OpenMP of its own, which is what `libomp` supplies. With no OpenBLAS present the build falls back to Accelerate/vecLib for BLAS/LAPACK, which is fine. |
| **Linux** (x86-64) | Python ≥ 3.12, `pip` | `apt install build-essential libopenmpi-dev libomp-dev` (or the `openmpi-devel` / `libomp-devel` equivalents) |
| **Windows** | **not supported natively — use WSL2** | same, inside WSL2 |

### Windows: WSL2, and why there is no native path

`check_env.py` detects native Windows and exits immediately rather than letting you discover
this halfway through an install. The reason is not a policy choice:

- **pyscf** publishes no Windows wheel (0 of them, as of 2.14.0), is not pure Python, and its
  own OS classifiers list only MacOS / POSIX / Unix.
- **ffsim** likewise publishes no Windows wheel.
- **sbd-eigensolver** has no Windows classifier and no `win32` branch in its `setup.py`.

`mpi4py` does ship Windows wheels, and `qiskit-addon-sqd` and `prefect` are pure Python — but
that is not enough, because every tier that touches the chemistry needs pyscf.

WSL2 is the supported path, and it is a first-class one: inside WSL2 you *are* on Linux, so you
follow the Linux row above with no modifications. `check_env.py` detects WSL2 (via
`microsoft` in `/proc/version`) and labels it as the supported Linux path rather than as
Windows.

```powershell
wsl --install -d Ubuntu          # in an elevated PowerShell, once
```

then, inside the Ubuntu shell:

```bash
sudo apt update
sudo apt install python3.12-venv build-essential libopenmpi-dev libomp-dev
```

Keep the checkout **inside** the WSL2 filesystem (`~/qcsc-prefect`), not under `/mnt/c/`.
Reading a 9.6 MB FCIDUMP across the `/mnt/c` boundary on every rank is slow enough to be
noticeable.

## The four install tiers

They are `pyproject.toml` extras, ordered by what they demand of the machine:

| Tier | Compiler? | MPI? | Gives you |
|---|---|---|---|
| `[phase1]` | no | no | Phase 1 with `qiskit-addon-sqd`'s built-in pyscf selected-CI solver |
| `[phase1-sbd]` | **yes** | **yes** | Phase 1 with the real SBD eigensolver, at one rank |
| `[phase2]` | yes | yes | same dependency set; the difference is `mpirun` and the node count |
| `[phase3]` | no | no | orchestration — submits work, computes nothing locally |

`[phase1]` exists as a deliberate fallback. If the `sbd-eigensolver` build will not go on your
machine, you can still do the entire Phase 1 walkthrough and see real SQD energies; you just
run a different eigensolver underneath. Nothing about the science changes.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[phase1]'                  # start here
python phase1_baseline/run.py --system n2 --report runs/smoke.json
```

`--system n2` is the install smoke test: closed-shell and weakly correlated, so the SQD loop
converges quickly at a small subspace size. It is not the smallest active space (its full-CI
dimension, 1.0 × 10⁹, is actually larger than `fe2s2`'s 2.4 × 10⁸) — it is simply the one
whose *convergence* is quick, which is what you want from a smoke test.

Then the real thing:

```bash
python phase1_baseline/run.py --system fe2s2 --report runs/fe2s2.json
```

`make` wraps all of this — `make check`, `make install-phase1`, `make phase1 SYSTEM=fe2s2`.
`make help` lists the targets.

## Adding the SBD eigensolver

```bash
python3 scripts/check_env.py --require phase1-sbd     # must pass before you try
pip install -e '.[phase1-sbd]'
python phase1_baseline/run.py --system fe2s2 --solver sbd --report runs/fe2s2_sbd.json
```

`sbd-eigensolver` distributes an **sdist only**, so this compiles on your machine. That is the
step most likely to fail, and it is also the step that makes Phase 2 a one-line change — once
SBD runs at one rank here, Phase 2 adds `mpirun` and nothing else.

### The mpi4py ABI trap

`mpi4py`'s wheels bundle no MPI runtime; they bind to a system MPI at import time. If
`sbd-eigensolver` gets compiled against a *different* MPI than the one `mpi4py` binds to, the
symptom is not an install error — it is an abort inside `MPI_Init`, at run time, usually on the
cluster. Rebuild `mpi4py` from source against the MPI you will compile with:

```bash
MPICC=$(which mpicc) pip install --no-binary=mpi4py --force-reinstall --no-cache-dir mpi4py
```

`check_env.py` compares mpi4py's linked MPI (via `otool -L` / `ldd`) against `mpicc -show` and
prints this command if they disagree.

## Why no conda

`venv` + `pip` is the primary and only documented path. Qiskit's own installation guidance is
pip-based, every dependency here has a working wheel or a buildable sdist, and the one thing
conda would plausibly simplify — providing MPI and OpenMP — is better handled by the system
package manager, because on HPC you will be using the site's MPI modules regardless. Adding
conda would mean maintaining a second environment story for no capability gained.

## Data

`n2` and `fe2s2` need no download — their FCIDUMPs are committed under
`algorithms/sbd/data/`. `fe4s4`'s is 9.6 MB and is fetched:

```bash
python scripts/fetch_data.py --list         # what exists, and what you already have
python scripts/fetch_data.py fe4s4_fcidump  # 9.6 MB -> data/fcidump/ (gitignored)
python scripts/fetch_data.py fe4s4_kingston # optional: the measured sample pool
```

`make data-fe4s4` is the same thing. Forget it and the run says so, with the command:

```
FCIDUMP not found for system 'fe4s4': …/data/fcidump/fcidump_Fe4S4_MO.txt

This one is not committed (fcidump_Fe4S4_MO.txt is too large for git). Fetch it:
    python scripts/fetch_data.py fe4s4_fcidump
```

Downloads are SHA-256 verified, and an asset whose checksum is not yet recorded **refuses to
download** rather than pulling an unverified binary onto a demo machine.

The verification is load-bearing rather than decorative. Every registry entry pins the
SHA-256 of the file its reference energies came from, because a FCIDUMP header
(`NORB=36, NELEC=54, MS2=0`) does not identify the integrals underneath it — two Fe4S4 files
with that exact header exist, and only one produced the published numbers. Against the other,
SQD converges to a plausible energy that matches nothing, and nothing looks broken. See
[`data/README.md`](https://github.com/qiskit-community/qcsc-prefect/blob/main/tutorials/qdc2026_qcsc/data/README.md)
for the escape hatch when a mismatch is intentional.

With `--counts` omitted, runs use synthetic bitstrings at the correct α/β Hamming weights.
That exercises the whole pipeline and **will not reproduce any published energy**. Every
report records `samples.source`, so a synthetic run is never mistaken later for a measured
one.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `check_env.py` exits on Windows | no pyscf wheel for Windows | use WSL2 (above) |
| `fatal error: 'omp.h' file not found` (macOS) | Apple clang has no OpenMP | `brew install libomp` |
| `fatal error: 'mpi.h' file not found` | no MPI development headers | `brew install open-mpi` / `apt install libopenmpi-dev` |
| abort inside `MPI_Init` at run time | mpi4py and sbd-eigensolver linked different MPIs | rebuild mpi4py from source (above) |
| `FCIDUMP not found for system 'fe4s4'` | it is fetched, not committed | `python scripts/fetch_data.py fe4s4_fcidump` |
| `FCIDUMP checksum mismatch` | the file is not the one the references came from | re-fetch with `--force`; read what the error names |
| `Failed to open FCIDUMP` on some ranks only | the FCIDUMP is not on a shared filesystem | see [HPC setup](qdc2026_setup_hpc.md) |
| `fe4s4` exhausts memory in Phase 1 | working as intended | that is the motivation for Phase 2 |

## Next

- [Phase 2 and 3 on HPC](qdc2026_setup_hpc.md)
- [Expected results](qdc2026_expected_results.md)
