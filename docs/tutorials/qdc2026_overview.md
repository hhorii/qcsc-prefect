# QDC 2026 — QCSC Session Tutorial: Overview

**IBM Quantum Developer Conference 2026 · November 11–13, 2026 · Chicago**
Owners: Hiroshi, Seelam, Borja

## Track objective

Show attendees the full developer journey that quantum-centric supercomputing enables: a
chemistry problem out of reach for exact classical diagonalization, scaling from a single
laptop process, to distributed multi-rank execution, to a portable job on real HPC systems —
using only current open-source Qiskit and Qiskit Community tooling.

The takeaway we want an attendee to leave with:

> **You can start this on your own machine today, and the exact same code scales to a
> supercomputer.**

Everything in the tutorial is arranged so that sentence is *checkable* rather than asserted.
The code that builds the Hamiltonian and runs the algorithm is shared verbatim across all
three phases; a test enforces that Phase 1 has no orchestration dependency; and all three
phases emit the same JSON schema so a laptop run and a supercomputer run diff cleanly.

## Scientific workload

Sample-based quantum diagonalization (SQD) of the ground-state energy of the **[4Fe-4S]
cluster** — a (54e, 36o) active space, 72 qubits — with a **UHF reference**, which the
open-shell, strongly correlated Fe–S electronic structure requires.

Why this is not a classical calculation:

| | α-strings | Full-CI dimension |
|---|---|---|
| [2Fe-2S] (30e, 20o) | C(20,15) = 15,504 | 2.4 × 10⁸ |
| **[4Fe-4S] (54e, 36o)** | **C(36,27) = 94,143,280** | **8.9 × 10¹⁵** |

Exact diagonalization of 8.9 × 10¹⁵ determinants is not a matter of waiting longer. SQD
sidesteps it: sample bitstrings from a quantum device, recover physically valid
configurations, diagonalize within the resulting subspace, and iterate. But the *subspace*
itself grows past what one process can hold — which is where the supercomputer enters, and
why this workload is a genuine QCSC story rather than a demo that would have been fine on a
laptop.

## Three-phase architecture

```mermaid
flowchart LR
    subgraph P1["Phase 1 — Baseline"]
        A["python run.py<br/>one process, one laptop"]
    end
    subgraph P2["Phase 2 — Scale out"]
        B["mpirun -n N python run_mpi.py<br/>SBD MPI, Slurm / pjsub"]
    end
    subgraph P3["Phase 3 — Orchestrate"]
        C["python flow.py<br/>Prefect blocks -> any target"]
    end
    A -->|"add mpirun"| B
    B -->|"add a Prefect block"| C
    C --> D["BackendV2 (local)"]
    C --> E["Slurm (QRMI)"]
    C --> F["System API<br/>Fugaku / Miyabi"]
```

| | Phase 1 | Phase 2 | Phase 3 |
|---|---|---|---|
| **Goal** | it runs on your machine | it runs at scale | it runs anywhere |
| **Backend** | in-process | MPI, one cluster | wherever the blocks point |
| **Eigensolver** | pyscf selected-CI, or SBD at 1 rank | `sbd-eigensolver` MPI | same, remote |
| **Prerequisites** | `pip install` | + system MPI, a scheduler | + a Prefect backend |
| **Tooling** | `qiskit-addon-sqd`, `sbd-eigensolver-python` | + `mpi4py`, `mpirun`, `sbatch`/`pjsub`, QRMI | + `qcsc-prefect` |

**Only the execution backend changes.** `diff phase1_baseline/run.py
phase2_scaleout/run_mpi.py` is two lines: the phase label and the default solver. This works
because `diagonalize_fermionic_hamiltonian` is written so every rank runs the outer loop
redundantly and only the `sci_solver` call is collective — so a collective solver scales the
algorithm out with no change to the loop.

## The systems are a parameter

The active space is a flag, not a property of a phase. Every entry point takes `--system`,
and every phase accepts every system.

| `--system` | Qubits | Role in the session |
|---|---|---|
| `n2` | 36 | install smoke test — closed-shell, weakly correlated, converges fast |
| `fe2s2` | 40 | the laptop-scale Fe–S system: genuinely open-shell and strongly correlated, small enough for one process |
| `fe4s4` | 72 | the headline, and the thing that does not fit |

Keeping the system orthogonal to the phase is what lets the demo show `fe4s4` *failing* in
Phase 1 and *succeeding* in Phase 2 — the same command, the same code, a different backend.
If `fe4s4` were hardcoded to Phase 2, the comparison would prove nothing.

## Repositories

| Repository | Role |
|---|---|
| [`Qiskit/qiskit-addon-sqd`](https://github.com/Qiskit/qiskit-addon-sqd) | the SQD loop: sampling, configuration recovery, subspace diagonalization |
| [`Qiskit/sbd-eigensolver-python`](https://github.com/Qiskit/sbd-eigensolver-python) | the distributed eigensolver (SBD: TPB decomposition + Davidson, three-level MPI) |
| [`qiskit-community/qcsc-prefect`](https://github.com/qiskit-community/qcsc-prefect) | orchestration, and the home of this tutorial |

The tutorial lives at [`tutorials/qdc2026_qcsc/`](https://github.com/qiskit-community/qcsc-prefect/tree/main/tutorials/qdc2026_qcsc)
inside `qcsc-prefect`, with its own standalone `pyproject.toml` deliberately outside the
workspace: attendees install that one directory on a laptop without pulling in the HPC
adapter packages.

## Getting started

1. [Laptop setup](qdc2026_setup_laptop.md) — per-OS prerequisites, the four install tiers, and
   the Windows/WSL2 story
2. [HPC setup](qdc2026_setup_hpc.md) — Phase 2 and 3 on Slurm, Fugaku and Miyabi
3. [Expected results](qdc2026_expected_results.md) — what numbers to expect and how to judge them

## Open items for the owners

These are session-planning decisions, not code:

- **Session format** — talk with a live demo, or a hands-on workshop? This drives everything
  about the laptop tier. A hands-on room means `[phase1]` (wheels only, no compiler, no MPI)
  has to work on every attendee machine, and `[phase1-sbd]` becomes a stretch goal rather
  than a requirement.
- **HPC access for Phases 2 and 3** — which allocation, and how do attendees reach it? A live
  Phase 2/3 demo needs a queue that will actually schedule during the session.
- **Timeline** — the one unverified technical risk today is that no `[phase1-sbd]` build has
  been done on all three platforms (macOS, Linux, WSL2). That needs to happen early, because
  it is the step most likely to surprise us.
- **fulqrum** — where, if anywhere, it fits in the three-phase story.

## References

- J. Robledo-Moreno *et al.*, "Chemistry beyond exact solutions on a quantum-centric
  supercomputer", *Science Advances* (2025) — [arXiv:2405.05068](https://arxiv.org/abs/2405.05068)
- P. J. Knowles and N. C. Handy, *Comput. Phys. Commun.* **54**(1), 75 (1989) — the FCIDUMP format
