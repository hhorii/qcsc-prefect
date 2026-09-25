# Phase 2 — Scale out

The same run, under `mpirun`.

```bash
pip install -e '.[phase2]'          # compiles sbd-eigensolver; check_env.py first
mpirun -n 4 python phase2_scaleout/run_mpi.py --system fe2s2 --adet_comm_size 4 \
    --report runs/phase2_fe2s2_n4.json
```

Start by diffing the entry points:

```console
$ diff phase1_baseline/run.py phase2_scaleout/run_mpi.py
```

The phase label and the default solver. That is the entire delta — the Hamiltonian, the SQD
loop and the convergence criteria are shared verbatim from `src/qdc26_qcsc/`.

This works because `diagonalize_fermionic_hamiltonian` is written so that every rank runs
the outer loop redundantly and **only the `sci_solver` call is collective**. SBD's
`solve_sci_batch` is such a collective solver, so the scale-out needs no change to the loop.

## The MPI grid

SBD decomposes three ways, and the product must equal the rank count:

```
task_comm_size × adet_comm_size × bdet_comm_size = number of ranks
```

- `adet_comm_size` partitions the α-determinant set
- `bdet_comm_size` partitions the β-determinant set
- `task_comm_size` distributes column blocks of the Hamiltonian during `H·v`

Putting every rank on the α axis (`--adet_comm_size N`) is the safe default: it makes no
assumption about the β space's size, and for the spin-symmetric singlets here the two axes
are the same size anyway. Tune from there once you have a baseline to compare against.

A grid whose product does not match the rank count aborts immediately with a message, rather
than deadlocking. Deadlocking is what happens if you guess.

## Batch submission

| File | Scheduler | Systems |
|---|---|---|
| [`submit.slurm`](submit.slurm) | Slurm (`sbatch`) | local cluster, Slurm + QRMI |
| [`submit.pjsub`](submit.pjsub) | Fujitsu (`pjsub`) | Fugaku, Miyabi |

Both derive the MPI grid from the resource request, so you edit the scheduler directives and
the grid follows. Phase 3 generates the equivalent from a Prefect block — these scripts
exist so you can see what it is generating for you.

## Two things that will bite you

**The FCIDUMP must be on a shared filesystem.** Every rank opens it directly (SBD is handed
the path rather than the tensors, to skip a serialization round-trip). Node-local `/tmp`
succeeds on rank 0 and fails everywhere else. Same for `--temp_dir`. Point
`FE4S4_FCIDUMP` / `FE2S2_FCIDUMP` at a shared path if the repo checkout is not on one.

**mpi4py and sbd-eigensolver must use the same MPI.** The mpi4py wheel bundles no MPI
runtime — it binds to a system MPI at import. If sbd-eigensolver was compiled against a
different one, the job aborts inside `MPI_Init`, at runtime, on the cluster. Rebuild mpi4py
from source against the MPI you will compile with:

```bash
MPICC=$(which mpicc) pip install --no-binary=mpi4py --force-reinstall --no-cache-dir mpi4py
```

`python scripts/check_env.py` compares the two and warns before you queue anything.

## Next

[Phase 3 — orchestrate](../phase3_orchestrate/README.md).
