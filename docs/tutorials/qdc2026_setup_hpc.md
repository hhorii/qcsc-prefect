# QDC 2026 — HPC setup (Phases 2 and 3)

Taking the Phase 1 run to multiple ranks, then to a target chosen by configuration rather than
by code. Paths are relative to
[`tutorials/qdc2026_qcsc/`](https://github.com/qiskit-community/qcsc-prefect/tree/main/tutorials/qdc2026_qcsc).

## What actually changes

Start by diffing the two entry points, because the answer is the whole point of the session:

```console
$ diff phase1_baseline/run.py phase2_scaleout/run_mpi.py
```

The phase label and the default solver. The Hamiltonian construction, the SQD outer loop and
the convergence criteria are shared verbatim from `src/qdc26_qcsc/`.

This is possible because `qiskit-addon-sqd`'s `diagonalize_fermionic_hamiltonian` is written so
that **every rank runs the outer loop redundantly and only the `sci_solver` call is
collective**. SBD's `solve_sci_batch` is exactly such a collective solver, so handing it in
scales the algorithm out with no change to the loop that surrounds it.

```bash
mpirun -n 4 python phase2_scaleout/run_mpi.py --system fe2s2 --adet_comm_size 4 \
    --report runs/phase2_fe2s2_n4.json
```

## The MPI grid

SBD decomposes three ways, and the product must equal the rank count:

```
task_comm_size × adet_comm_size × bdet_comm_size = number of ranks
```

| Axis | Partitions |
|---|---|
| `adet_comm_size` | the α-determinant set |
| `bdet_comm_size` | the β-determinant set |
| `task_comm_size` | column blocks of the Hamiltonian during `H·v` |

Putting every rank on the α axis (`--adet_comm_size N`, the default in both submit scripts) is
the safe starting point: it assumes nothing about the β space's size, and for the spin-symmetric
singlets here the two axes are the same size anyway. Tune from there once you have a baseline
to compare against.

A grid whose product does not match the rank count **aborts immediately with a message**.
Deadlocking is what happens if you guess, so the check is deliberate.

## Two things that will bite you

### The FCIDUMP must be on a shared filesystem

SBD is handed the *path* to the FCIDUMP rather than the tensors, to skip a serialization
round-trip — so every rank opens the file itself. Node-local `/tmp` succeeds on rank 0 and
fails everywhere else, with `Failed to open FCIDUMP` from the ranks you were not watching. The
same applies to `--temp_dir`.

```bash
python scripts/fetch_data.py fe4s4_fcidump          # if it is not on this system yet
cp tutorials/qdc2026_qcsc/data/fcidump/fcidump_Fe4S4_MO.txt /shared/qdc26/data/
export FE4S4_FCIDUMP=/shared/qdc26/data/fcidump_Fe4S4_MO.txt
```

Both submit scripts carry the `export` as a commented-out line for exactly this reason.

The Fe4S4 FCIDUMP is fetched rather than committed, so on a cluster there are two ways to get
it there, and the shared-filesystem rule decides between them: fetch straight into a shared
path (`QCSC_PREFECT_ROOT` pointing at a checkout on `$HOME` usually already is one), or fetch
on the login node and copy. What does *not* work is fetching into a node-local scratch
directory. If the login node has no outbound network — some sites — download it elsewhere and
`scp` it; the checksum in `systems.py` verifies whatever arrives, so a truncated transfer is
caught before it costs an allocation.

### mpi4py and sbd-eigensolver must use the same MPI

The `mpi4py` wheel bundles no MPI runtime; it binds to a system MPI at import. If
`sbd-eigensolver` was compiled against a different one, the job aborts inside `MPI_Init` — at
run time, in the queue, after you waited for the allocation. On a cluster, load the site's MPI
module *first*, then build both against it:

```bash
module load openmpi                 # whatever your site calls it
MPICC=$(which mpicc) pip install --no-binary=mpi4py --force-reinstall --no-cache-dir mpi4py
pip install -e '.[phase2]'
```

`python scripts/check_env.py` compares the two and warns before you queue anything.

## Batch submission

| Script | Scheduler | Targets |
|---|---|---|
| [`phase2_scaleout/submit.slurm`](https://github.com/qiskit-community/qcsc-prefect/blob/main/tutorials/qdc2026_qcsc/phase2_scaleout/submit.slurm) | Slurm (`sbatch`) | local cluster, Slurm + QRMI |
| [`phase2_scaleout/submit.pjsub`](https://github.com/qiskit-community/qcsc-prefect/blob/main/tutorials/qdc2026_qcsc/phase2_scaleout/submit.pjsub) | Fujitsu (`pjsub`) | Fugaku, Miyabi |

Both derive the MPI grid from the resource request, so you edit the scheduler directives and
the grid follows:

```bash
sbatch phase2_scaleout/submit.slurm
SYSTEM=fe4s4 RANKS=32 sbatch phase2_scaleout/submit.slurm
```

`submit.slurm` uses `srun --ntasks` rather than `mpirun`, because `srun` inherits the
allocation instead of re-deriving it. If your site's Open MPI is not built against Slurm's PMI,
swap in `mpirun -n "$RANKS"` — the script says so at the call site.

These scripts exist so you can see what Phase 3 generates for you. Phase 3 replaces them with
a Prefect block.

### Fugaku and Miyabi: plan the environment ahead of time

Neither pyscf nor `sbd-eigensolver` publishes an aarch64 wheel usable on A64FX, so the
virtualenv has to be **built on the login node** against the site's own MPI and BLAS. That is a
one-off setup cost, but it is not something to do live on stage — budget it before the session.
Follow the repo's existing [Python environment (Fugaku)](../howto/howto_setup_python_env_fugaku.md)
guide.

Two Fugaku-specific details in `submit.pjsub`:

- `#PJM -g "GROUP_ID_HERE"` must be set to your group — Fugaku rejects a job without one.
- `#PJM -x PJM_LLIO_GFSCACHE=/vol0004` tells LLIO which global filesystem the job reads. Drop
  this line on Miyabi.

## Phase 3: retargeting is a block edit

```bash
pip install -e '.[phase3]'
cp phase3_orchestrate/blocks.example.toml phase3_orchestrate/blocks.toml
# edit the [hpc] section for your allocation
python phase3_orchestrate/create_blocks.py --config phase3_orchestrate/blocks.toml
python phase3_orchestrate/flow.py --system fe4s4 --ranks 32 --report runs/phase3.json
```

This tier needs **no compiler and no MPI** — it computes nothing locally. It builds an argument
list for `run_mpi.py` and hands it to `run_job_from_blocks`. See what it would submit without
submitting:

```bash
python phase3_orchestrate/flow.py --system fe4s4 --ranks 32 --print-args
```

Three Prefect blocks carry all the configuration:

| Block | Name | Answers |
|---|---|---|
| `CommandBlock` | `cmd-qdc26-sqd` | *what* to run |
| `ExecutionProfileBlock` | `exec-qdc26-sqd` | *how* — nodes, ranks, threads, walltime, launcher |
| `HPCProfileBlock` | `hpc-qdc26` | *where* — target, queue, project, executable map |

`hpc_target` takes `local`, `slurm`, `fugaku` or `miyabi`. Changing that one value and
re-running `create_blocks.py` retargets the whole workflow:

```
BackendV2 (local)  ->  Slurm (QRMI)  ->  System API (Fugaku / Miyabi)
```

The payload, the Hamiltonian and the SQD loop are untouched. That is the portability claim, and
it is why the configuration lives in TOML rather than in Python.

### Sizing

`num_nodes × mpiprocs` in the execution block must agree with `--ranks` on the flow, because
the flow derives the `task × adet × bdet` decomposition from the rank count.
`create_blocks.py --dry-run` checks for the mismatch, and `flow.py` refuses a grid whose
product does not match.

### Credentials

**Nothing secret goes in `blocks.toml`.** It holds paths, queue names and node counts.
Credentials come from the environment only — `IBM_API_KEY`, `IBM_CRN`, `IBM_BACKEND`, and
whatever SSH configuration your target needs. `blocks.toml` is gitignored;
`blocks.example.toml` is committed and must stay secret-free.

### Where the answer is

The authoritative report is the JSON that `run_mpi.py` writes **on the target**, in the same
schema every other phase uses — `--remote-report` places it. `--report` writes a local
breadcrumb recording how the job was launched, which is what you want when someone asks six
weeks later which subspace size produced a number.

## Prefect stays in Phase 3

`qdc26_qcsc.problem` and `qdc26_qcsc.workload` must remain importable without Prefect, so
`phase3_orchestrate/` is the only place it appears. `tests/test_prefect_free.py` enforces this
by importing each module in a fresh subprocess and asserting no `prefect*` or
`qcsc_workflow_utility*` module entered `sys.modules`.

The specific hazard the test guards against: `qcsc_workflow_utility.chem` imports
`from prefect import get_run_logger, task` and decorates its integral builders with `@task`.
It is a perfectly good module — it just cannot be on Phase 1's import path, or the laptop tier
inherits an orchestration dependency it does not need.

## Next

[Expected results](qdc2026_expected_results.md) — what numbers to expect and how to judge them.
