# Phase 1 — Baseline

One process. One laptop. No scheduler, no orchestrator, no cluster account.

```bash
pip install -e '.[phase1]'
python phase1_baseline/run.py --system n2     --report runs/smoke.json    # verify the install
python phase1_baseline/run.py --system fe2s2  --report runs/fe2s2.json    # the real thing
```

## Two solvers, both in-process

```bash
--solver pyscf   # qiskit-addon-sqd's built-in selected-CI. Wheels only. Start here.
--solver sbd     # sbd-eigensolver at one rank. Needs the [phase1-sbd] tier.
```

Running `--solver sbd` at a single rank is the whole purpose of this phase. It is the same
eigensolver Phase 2 runs on hundreds of ranks, so once it works here, Phase 2 adds only
`mpirun`. Nothing else changes.

## Try the failure

```bash
python phase1_baseline/run.py --system fe4s4 --samples_per_batch 5000
```

Expect this to exhaust memory or run unacceptably long. Fe4S4's full CI space is 8.9 × 10¹⁵
determinants, and even the *sampled subspace* stops fitting in one process well before the
energy is converged. This is the motivation for the rest of the session, so it is worth
showing rather than hiding.

## Flags, grouped

The three parameter layers have knobs with confusingly similar names, so the run banner
prints them grouped and labelled. Read them that way:

- **SQD loop** — `--samples_per_batch`, `--num_batches`, `--max_iterations`, `--energy_tol`,
  `--occupancies_tol`, `--carryover_threshold`, `--max_dim`. These control the outer
  self-consistent configuration-recovery loop and, through it, the subspace dimension.
- **SBD eigensolver** — `--sbd_method` (0 = matrix-free, 1 = store H), `--sbd_eps`,
  `--sbd_max_it`, `--sbd_max_nb`, `--sbd_bit_length`. Ignored by `--solver pyscf`.
- **MPI grid** — `--task_comm_size`, `--adet_comm_size`, `--bdet_comm_size`. All 1 here;
  Phase 2 is where they matter.

`--samples_per_batch` and `--num_batches` are the two knobs to reach for first: together
they set how large a subspace gets diagonalized, which is what actually decides both the
energy and the runtime.

## Samples

With `--counts` omitted you get uniform random bitstrings at the correct α/β Hamming
weights — enough to exercise the pipeline, not enough to reproduce a published energy. Pass
`--counts path.json` (a `{bitstring: count}` dict) or `--counts pool.npz` to use measured
data; see [`../data/README.md`](../data/README.md).

Add `--include_hf` to force the lowest-index determinant into the subspace. Any single
determinant's own diagonal energy is a hard lower bound on what a subspace containing it
can reach, so if forcing it in moves the answer, your sampled pool was missing it.

## Next

[Phase 2 — scale out](../phase2_scaleout/README.md).
