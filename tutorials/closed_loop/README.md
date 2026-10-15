# Closed-loop SQD tutorials

Ground-state energies of **N2** and **Fe2S2** from a closed loop that alternates
sample-based quantum diagonalization (SQD) with **orbital optimization (OO)**,
on an RHF reference.

The same algorithm is presented three times, at three levels of infrastructure.
Start with `py/`; the other two change how the work is distributed, not what it
computes.

| variant | what it adds | eigensolver | batches | status |
|---|---|---|---|---|
| [`py/`](py) | the algorithm, one process | PySCF or `sbd-eigensolver` | sequential | **ready** |
| `mpi4py/` | the batches of each recovery pass across MPI ranks | `sbd-eigensolver` | parallel | planned |
| `prefect/` | Prefect on Slurm, sampling real hardware via QRMI | `sbd-eigensolver` | parallel | planned |

## The algorithm, in one box

```
for each sampling iteration:          # outer -- costs one circuit evaluation
    sample the LUCJ circuit (seeded from CCSD t2)
    for each recovery iteration:      # inner -- free, reuses the same sample
        configuration recovery + Hamming-weight post-selection
        subsample n_batches determinant subspaces
        diagonalize all of them, keep the lowest energy
        feed that batch's occupancies/carryover into the next pass
    orbital optimization on the best batch's RDMs, rotate, re-diagonalize
```

It is derived from [`algorithms/sbd`](../../algorithms/sbd)
(`sbd/main.py::riken_sqd_de`) with the LUCJ parameter optimization removed —
so there are no walkers and no differential evolution — and orbital
optimization added in its place. [`py/README.md`](py/README.md) explains every
step, why the loop is nested, why batches are drawn and the lowest kept, and why
the orbital step is gated on a re-diagonalization.

This is ordinary SQD on an RHF reference. The BS-UHF-SQD variant is separate
in-progress work on the `qdc2026-qcsc-tutorial` branch.

## Shared data

[`data/`](data) holds the Hamiltonians all three variants read, so a run can be
compared across them:

* `n2_10o.fcidump` — N2 at 1.0975 Å, cc-pVDZ, (10e,10o) active space. Tracked in
  the repository; small enough that PySCF gives an exact in-space reference to
  judge the loop against.
* Fe2S2 (30e,20o, 40 qubits) is read from `algorithms/sbd/data/fe2s2_40q.fcidump`.

See [`data/README.md`](data/README.md) for provenance and regeneration.

## Getting started

```bash
cd py
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e '.[tutorial,dev]'
python run.py --system n2
```

Or open [`py/notebooks/closed_loop.ipynb`](py/notebooks/closed_loop.ipynb),
which walks through one pass by hand and then writes the whole nested loop out
in one cell.
