# QDC 2026 — QCSC Session Tutorial

**One chemistry problem. One algorithm. Three execution backends.**

Sample-based quantum diagonalization (SQD) of the ground-state energy of an iron–sulfur
cluster, starting as a single process on your laptop and ending as a portable job on a
supercomputer — using only current open-source Qiskit and Qiskit Community tooling.

The claim this tutorial exists to demonstrate: **you can start this on your own machine
today, and the exact same code scales to a supercomputer.** Everything here is arranged so
that claim is checkable rather than asserted.

---

## The three phases

| | Phase 1 — baseline | Phase 2 — scale out | Phase 3 — orchestrate |
|---|---|---|---|
| Where | one process, your laptop | many ranks, one cluster | wherever the blocks point |
| Launch | `python run.py` | `mpirun -n N python run_mpi.py` | `python flow.py` |
| Eigensolver | pyscf, or SBD at 1 rank | SBD, MPI | SBD, MPI (remote) |
| Needs | `pip install` | + system MPI, a scheduler | + a Prefect backend |
| Prefect | no | no | yes |

What changes between them is the **execution backend**. What does not change is the
Hamiltonian, the SQD loop, the convergence criteria, or the output schema — those live in
[`src/qdc26_qcsc/`](src/qdc26_qcsc/) and are imported verbatim by all three.

`diff phase1_baseline/run.py phase2_scaleout/run_mpi.py` is two lines. That is the point.

## The systems

The active space is a **parameter**, not a property of a phase. Every entry point takes
`--system`, and every phase accepts every system — what differs is whether a system is
*tractable* there.

| `--system` | Active space | Qubits | Full-CI dimension | Role |
|---|---|---|---|---|
| `n2` | (14e, 18o) | 36 | 1.0 × 10⁹ | install smoke test — closed-shell, weakly correlated |
| `fe2s2` | (30e, 20o) | 40 | 2.4 × 10⁸ | the laptop-scale Fe–S system |
| `fe4s4` | (54e, 36o) | 72 | **8.9 × 10¹⁵** | the headline: beyond exact classical diagonalization |

Fe4S4's full CI space has ~8.9 × 10¹⁵ determinants — 94,143,280 α-strings squared. That
number is the entire argument for Phases 2 and 3. Fe2S2 is the honest laptop stand-in:
genuinely open-shell and strongly correlated (it needs a broken-symmetry UHF reference,
same as Fe4S4), at a subspace size one process can hold.

`n2` and `fe2s2` run on a clean checkout: their FCIDUMPs are committed. `fe4s4`'s is 9.6 MB, so
it is fetched — `make data-fe4s4`, or
`python scripts/fetch_data.py fe4s4_fcidump`. Every FCIDUMP is SHA-256 pinned, which
[`data/README.md`](data/README.md) explains is not a formality: two Fe4S4 integral files exist
with identical `NORB=36, NELEC=54, MS2=0` headers and different numbers.

## Quick start

```bash
git clone https://github.com/qiskit-community/qcsc-prefect
cd qcsc-prefect/tutorials/qdc2026_qcsc

python3 -m venv .venv && . .venv/bin/activate
python scripts/check_env.py           # tells you which tier this machine supports
pip install -e '.[phase1]'
python phase1_baseline/run.py --system n2 --report runs/smoke.json
```

Then the real thing:

```bash
python phase1_baseline/run.py --system fe2s2 --max_iterations 5 --report runs/fe2s2.json
```

`make help` lists every target.

## Install tiers

The extras are ordered by what they demand of the machine, not by phase number. Pick the
lowest one that does what you need.

| Extra | Compiles? | System prerequisites | Solver | Realistic for |
|---|---|---|---|---|
| `[phase1]` | no — wheels only | none | pyscf selected-CI | `n2`, `fe2s2` |
| `[phase1-sbd]` | yes | C++17, system MPI, OpenMP | SBD, 1 rank | `fe2s2`, small `fe4s4` subspaces |
| `[phase2]` | yes | same, plus a scheduler | SBD, N ranks | `fe4s4` |
| `[phase3]` | no — wheels only | a Prefect backend | submits only | `fe4s4` |

`[phase1]` is the fallback that makes this installable anywhere: pyscf, ffsim and
qiskit-addon-sqd all ship wheels or are pure Python, so nothing compiles and no MPI is
needed. It runs the same algorithm — just with a serial in-process eigensolver that runs
out of memory long before Fe4S4 gets interesting. That failure is worth seeing.

`sbd-eigensolver` publishes an **sdist only**, so `[phase1-sbd]` compiles on your machine.
It needs `mpi.h` from the *same* MPI that mpi4py links against — `scripts/check_env.py`
checks for the mismatch, because getting it wrong aborts inside `MPI_Init` at runtime
rather than failing at build time.

### Platform prerequisites

| OS | Setup |
|---|---|
| macOS (Apple silicon) | `brew install libomp open-mpi` — Apple clang ships no OpenMP; with no OpenBLAS present the build falls back to Accelerate/vecLib |
| Linux (x86-64) | `sudo apt install libopenmpi-dev libomp-dev` |
| **Windows** | **WSL2 only.** Install Ubuntu 22.04+, then follow the Linux row exactly |

Native Windows is not supported at any tier: pyscf publishes no Windows wheel and is not
pure Python, ffsim publishes none either, and sbd-eigensolver's build has no Windows
branch. Inside WSL2 everything looks like ordinary Linux, so Windows costs no extra
maintenance — it is the Linux path. `check_env.py` detects native Windows and says so
instead of letting you find out one failed `pip install` at a time.

Python 3.12+ throughout. `conda` is **not** required and is not the recommended path: the
mpi4py wheel bundles no MPI runtime either way, so what you actually need is a system MPI,
which Homebrew and apt provide.

## Layout

```
src/qdc26_qcsc/        the shared core — identical in every phase
  systems.py             the active-space registry (n2, fe2s2, fe4s4)
  problem.py             FCIDUMP -> Hamiltonian. PySCF only, no Prefect
  workload.py            the one SQD loop, and the two solver backends
  report.py              the one JSON schema, so phases are comparable
  cli.py                 the command line shared by Phase 1 and Phase 2
phase1_baseline/       one process
phase2_scaleout/       mpirun, plus submit.slurm and submit.pjsub
phase3_orchestrate/    the Prefect flow and its blocks
scripts/               check_env.py, fetch_data.py — stdlib only, run before installing
data/                  fetched FCIDUMP + sample pools, generated reference energies
tests/                 registry/FCIDUMP agreement, and the no-Prefect rule
```

Two rules the tests enforce, because they are the parts most likely to rot:

- **`problem.py` and `workload.py` must not import Prefect**, directly or transitively.
  "Phase 1 needs no orchestrator" is a statement about the import graph, so
  [`tests/test_prefect_free.py`](tests/test_prefect_free.py) checks it in a subprocess. In
  particular, do not reach for `algorithms/qcsc_workflow_utility` from here — it decorates
  its integral builders with Prefect's `@task`.
- **The registry must agree with the FCIDUMPs — header *and* checksum.** A mismatch produces
  a plausible-looking wrong energy rather than an error, so
  [`tests/test_systems.py`](tests/test_systems.py) fails loudly on it. The checksum is the
  half that matters: a header identifies the active space, not the integrals in it.

## Judging the answer

Every run writes one JSON report in a schema shared by all three phases, so a laptop run
and a supercomputer run diff cleanly. Diffing two reports and finding changes outside
`phase` and `execution` means the science moved — which is exactly what this tutorial
claims does not happen.

Classical anchors for Fe4S4 (from [`docs/2026-07-08/FE4S4_FINAL_RESULTS.md`](../../docs/2026-07-08/FE4S4_FINAL_RESULTS.md)):

| Method | Energy (Ha) |
|---|---|
| UHF | −325.998743 |
| UCCSD | −326.867807 |
| CCSD(T) | −327.176189 |

Regenerate anchors for any system with `make refs SYSTEM=fe2s2`, which reuses the repo's
existing Prefect-free generator (`algorithms/sbd/sweep/build_fe2s2_refs.py`) rather than a
second copy of the same code.

> **Synthetic samples are not quantum samples.** With `--counts` omitted, the run generates
> uniform random bitstrings at the correct α/β Hamming weights. That is enough to exercise
> the whole pipeline and will not reproduce any published energy. Measured hardware pools
> are fetched separately — `python scripts/fetch_data.py --list`.

## Further reading

- [Session overview](../../docs/tutorials/qdc2026_overview.md)
- [Laptop setup](../../docs/tutorials/qdc2026_setup_laptop.md) · [HPC setup](../../docs/tutorials/qdc2026_setup_hpc.md) · [Expected results](../../docs/tutorials/qdc2026_expected_results.md)
- Robledo-Moreno *et al.*, *Science Advances* (2025) — [arXiv:2405.05068](https://arxiv.org/abs/2405.05068)
- [`Qiskit/qiskit-addon-sqd`](https://github.com/Qiskit/qiskit-addon-sqd) · [`Qiskit/sbd-eigensolver-python`](https://github.com/Qiskit/sbd-eigensolver-python)
