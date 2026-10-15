# `closed_loop/py` — closed-loop SQD with orbital optimization, in one process

Ground-state energies of **N2** and **Fe2S2** from a closed loop that alternates
sample-based quantum diagonalization (SQD) with **orbital optimization (OO)**.
Everything runs locally in a single Python process: no MPI, no Prefect, no
Slurm, no hardware. This is the variant to read first; `../mpi4py` and
`../prefect` scale the same loop out.

```
            ┌──────────────────────────── outer: sampling ──────────────────┐
            │                                                              │
   t2 ──> LUCJ circuit ──> ffsim exact sim ──> bitstrings                   │
                                                  │                         │
            ┌───────────────── inner: configuration recovery ───────────┐   │
            │                                     │                    │   │
            │              configuration recovery + post-selection      │   │
            │                                     │                    │   │
            │              n_batches determinant subspaces              │   │
            │                                     │                    │   │
            │              diagonalize all, keep the lowest energy      │   │
            │                                     │                    │   │
            └──── occupancies + carryover ────────┘                    │   │
                                                  │                        │
                                        E_diag, RDMs (best batch)          │
                                                  │                        │
            └── rotate integrals <── orbital optimization ──────────────────┘
```

## What this is, and what it is not

This loop is derived from [`algorithms/sbd`](../../../algorithms/sbd)
(`sbd/main.py::riken_sqd_de`), with two deliberate changes:

| | `algorithms/sbd` | this tutorial |
|---|---|---|
| ansatz parameters | optimized by differential evolution over **walkers** | fixed, seeded from CCSD `t2` |
| orbital basis | fixed | **optimized every sampling iteration** |
| orchestration | Prefect flow + blocks | a plain Python loop |
| eigensolver | native `diag` binary on HPC | `sbd-eigensolver` or PySCF, in-process |
| sampling | IBM Quantum runtime | exact local simulation (ffsim) |

There are no walkers and no parameter optimization here. The reference for the
OO part is the `ylt/feature/cr-oo-in-cc-out` branch of `qcsc-prefect-kunalroy332`,
whose `orbital_opt.py` handles UHF, JAX gradients and self-consistent macro
iterations; this tutorial keeps only the spin-restricted (RHF) path, written out
in [`src/qcsc_closed_loop/orbital_opt.py`](src/qcsc_closed_loop/orbital_opt.py)
in about 200 lines so it can be read end to end.

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e '.[tutorial,dev]'

python scripts/check_env.py                  # what is installed / runnable
pytest                                       # 15 tests, ~3 s

python run.py --system n2 --sampling-iterations 10 --recovery-iterations 3 \
    --n-batches 3 --subspace-dim 2500 --shots 50000 --report runs/n2.json
```

The notebook [`notebooks/closed_loop.ipynb`](notebooks/closed_loop.ipynb) walks
through one pass by hand, then **writes the whole nested loop out in one cell**
so the control flow is visible in one place, and then runs the library version
of the same thing. It imports the *same* `src/qcsc_closed_loop` modules the
script uses, so the algorithm has only one implementation; the loop in the
notebook duplicates it on purpose, for reading.

## The loop is doubly nested

See [`closed_loop.py`](src/qcsc_closed_loop/closed_loop.py) for the code.

**Outer loop — sampling.** Each iteration costs one circuit evaluation.

1. **sample** — build the LUCJ circuit from the CCSD `t2` amplitudes
   (`UCJOpSpinBalanced.from_t_amplitudes`, heavy-hex interaction pairs, exactly
   as in `algorithms/sbd/sbd/lucj.py`), simulate it *exactly* with ffsim in the
   fixed-particle-number sector, and sample `--shots` bitstrings.

**Inner loop — configuration recovery.** Each pass reuses that one sample, so
it draws no new shots.

2. **recover** — repair particle-number violations using the current average
   occupancies, then post-select on Hamming weight per spin.
3. **subsample** — draw `--n-batches` determinant subspaces from the same
   post-selected pool. Hartree-Fock is always included (it anchors the reference
   determinant) and so are the carryover determinants.
4. **diagonalize** — selected-CI ground state in *every* batch; keep the lowest
   energy, and feed that batch's occupancies and carryover determinants into the
   next recovery pass.

**Back in the outer loop** — orbital optimization on the best batch's RDMs.

5. **optimize orbitals** — with the RDMs held *fixed*, minimize
   `E(U) = E_nuc + Tr[(Uᵀh₁U)γ₁] + ½ Σ (Uᵀh₂U)γ₂` over `U = exp(skew(x))`
   using L-BFGS-B with an analytic gradient.
6. **rotate and verify** — rotate the integrals by `U`, re-diagonalize the
   *same* subspace in the new basis, and keep the rotation only if that energy
   improved; then re-run CCSD in the new basis so the next circuit is seeded
   correctly (`--no-refresh-cc` to keep the circuit frozen instead).

### Why the recovery loop is worth having

Configuration recovery is a classical repair step whose quality depends on the
orbital occupancies — and those come out of the diagonalization. So the first
pass over a fresh sample recovers with stale occupancies, and every subsequent
pass does better. Since no new shots are drawn, the inner loop is nearly free
compared with the outer one; at the tutorial's scale it typically gains more
than the next sampling iteration would.

The inner loop is **not** monotone: a later pass can land on a worse subspace,
because the draws are random. The loop therefore keeps the *best* pass of the
inner loop, not the last one, and hands that batch's RDMs to the optimizer.
`--recovery-energy-tol` stops the inner loop once the pass-to-pass energy stops
moving.

### Why several batches

Every batch is an independent draw from the same post-selected pool, so every
batch is variational in its own subspace and the minimum over batches is simply
the best estimate — not cherry-picked noise. More batches means more chances
that one subspace captures the important determinants. The `spread` column of
the recovery table (worst batch minus best batch) says whether raising
`--n-batches` would buy anything: if it is tiny, the subspace size is the real
limit.

Batches are diagonalized here in one solver call that PySCF walks sequentially.
That single call is the hook the `mpi4py` variant replaces with an MPI
distribution over ranks — a backend change, not a rewrite of the loop.

If the pool of unique configurations is barely larger than `--subspace-dim` the
draws exhaust it and the batches come out identical. That is harmless, but
batching buys nothing until there are more unique configurations than one
subspace can hold — raise `--shots` first.

### Why orbital optimization runs in the outer loop only

A rotation changes what an orbital occupancy *means*. Rotating inside the
recovery loop would invalidate the occupancies and carryover determinants that
loop is accumulating, so the orbital basis is held fixed for the whole inner
loop and rotated once it has settled: one OO step per sampling iteration.

### Which number is the answer

`E_rediag`. The OO objective value (`E_oo(model)` in the table) is **not
variational**: the RDMs are frozen while the orbitals move, so that number can
drop below the true energy and must never be quoted. Re-diagonalizing in the
rotated basis is a genuine variational estimate, and it is what the loop reports
and converges on.

### Why the orbital step is gated

With RDMs measured in a small sampled subspace the fixed-RDM model is noisy, and
early on it asks for a step as large as the trust radius allows. Taken
unconditionally, such a step can move the basis far enough to devalue the
determinants accumulated in the previous basis, and the loop wanders instead of
descending. So the loop is an ordinary trust-region iteration: a step is kept
only if `E_rediag ≤ E_diag`, the trust radius grows by 1.5× on acceptance and
halves on rejection, and the radius shrinking below `--trust-radius-min` is the
signal that the orbital basis has converged. The `OO` column of the output table
shows `keep`/`rej` per iteration.

## Output tables

`iteration_table` is the outer loop, one row per sampling iteration;
`recovery_table` is the inner loop, one row per recovery pass, with the batch
that won and the spread across batches. `run.py` prints both.

## Systems

| system | active space | qubits | full CI dim | statevector | exact sampling |
|---|---|---|---|---|---|
| `n2` (default) | 10e, 10o | 20 | 63,504 | 1 MiB | yes |
| `fe2s2` | 30e, 20o | 40 | 2.4 × 10⁸ | 3.6 GiB | needs a large machine |
| `n2_18o` | 14e, 18o | 36 | 1.0 × 10⁹ | 15.1 GiB | no — refused |

`python run.py --list-systems` prints this from the registry.

* `n2` uses `../data/n2_10o.fcidump`, which is committed: N2 at 1.0975 Å in
  cc-pVDZ with a (10e,10o) CASCI active space, cores folded into `ECORE`.
  Nothing has to be generated before the first run. It is small enough that
  PySCF gives an exact in-space reference (`casci = -109.04801890`) to judge the
  loop against; `scripts/build_n2_fcidump.py` regenerates it (byte-identically)
  or builds other active spaces.
* `fe2s2` uses `algorithms/sbd/data/fe2s2_40q.fcidump`. Exact simulation needs
  ~3.6 GiB per statevector and noticeably more at peak; on a laptop run it with
  `--sampler uniform`, which draws Hamming-weight-random bitstrings instead of
  simulating the ansatz. That is not a physical ansatz — it exercises the whole
  pipeline, not the quantum part.
* Any system's FCIDUMP can be overridden with `<NAME>_FCIDUMP=/path/to/file`.

## How well does it work?

N2 (10e,10o), 50,000 shots, 10 sampling iterations × 3 recovery passes, same
seed, best `E_rediag` in Hartree:

| subspace dim | `--n-batches` | plain SQD (`--no-orbital-opt`) | SQD + OO | OO gain |
|---|---|---|---|---|
| 900 (1.4 % of full CI) | 1 | −108.98824 | **−108.99049** | 2.24 mHa |
| 900 | 3 | −108.98874 | **−108.99091** | 2.17 mHa |
| 2,500 (3.9 % of full CI) | 1 | −108.98934 | **−108.99180** | 2.46 mHa |
| 2,500 | 3 | −108.99091 | **−108.99101** | 0.10 mHa |

Reference: RHF = −108.95416, CASCI = −109.04802 (exact in this active space).

Read this honestly:

* **OO buys a couple of mHa, not a couple of tens.** It is a real, reproducible
  gain, but at 2,500 determinants the loop still sits ~57 mHa above CASCI. What
  limits the result here is the size of the sampled determinant subspace, not
  the orbital basis.
* **Batching and OO partly substitute for each other.** Look at the last row:
  with three batches, plain SQD already reaches −108.99091, which is what OO
  with a single batch achieves, and OO on top of it adds almost nothing.
  Both knobs are doing the same job from different directions — finding a better
  subspace in the one case, a better basis for a given subspace in the other —
  and at this scale either one gets most of what is available. Do not read the
  0.10 mHa row as "OO stopped working"; read it as "the baseline got better".
* **The orbital basis converges fast.** The requested rotations collapse from
  `max|x| = 0.2` (the trust radius) to `< 0.001` within a few iterations, and the
  measured orbital gradient falls to ~10⁻⁴. Canonical RHF orbitals are already
  close to stationary for a closed-shell-dominated RDM, so there is not a lot for
  OO to find — which is exactly why the loop should *verify* each step rather
  than assume it.
* **Rotations inside a fixed active space cannot beat CASCI.** The full CI energy
  in an active space is invariant under rotations among the active orbitals, so
  `casci` is the floor for this tutorial. What OO changes is how close a
  *truncated* (sampled) expansion gets to that floor. Reaching CASSCF
  (−109.1294 for N2) would require rotating against the frozen core and virtual
  orbitals, which the FCIDUMP no longer contains.

Run the A/B (`--no-orbital-opt`, `--n-batches 1`) yourself: it is part of the
exercise, and it is the only way to tell a genuine gain from ordinary
iteration-to-iteration sampling noise.

## Eigensolvers

* `--solver pyscf` (default) — `qiskit_addon_sqd.fermion.solve_sci_batch`, i.e.
  PySCF's `selected_ci`. Always available; fine at tutorial scale. Batches are
  walked sequentially.
* `--solver sbd` — [`sbd-eigensolver`](https://github.com/Qiskit/sbd-eigensolver-python),
  the TPB Davidson solver (MPI + OpenMP) that the mpi4py and prefect variants
  use. There are no prebuilt wheels: it needs MPI, BLAS and OpenMP at build
  time. On macOS, `brew install open-mpi libomp cmake` first, then
  `pip install -e '.[sbd]'` (verified here on Python 3.12 / arm64). Both backends
  share the same `solve_sci_batch` signature, take a *list* of batches and
  return `SCIResult`, so the loop body does not change.

On the same subspace the two backends agree to 10⁻¹⁰ Ha, and on the *full* CI
space both reproduce the CASCI reference exactly. They differ in one way worth
knowing: the RDMs SBD returns come from a wavefunction dump, and re-evaluating
the energy from them lands ~10⁻⁵ Ha off the energy SBD reported, where PySCF's
RDMs reproduce it to machine precision. That only affects the OO *model* value,
not the reported `E_rediag` — but it is enough to make the gated OO step reject
more often with `--solver sbd` than with `--solver pyscf`.

Because OO changes the integrals every iteration, the solver is always called
with **tensors**, never with a FCIDUMP path.

### CI strings must be sorted

`diagonalize_batches()` sorts each batch's CI strings before handing them to a
backend, and that is not cosmetic: `pyscf.fci.selected_ci.kernel_fixed_space`
addresses determinants by binary search and returns a **silently wrong** energy
for an unsorted list — not even an upper bound (a shuffled full-CI space came
out 60 mHa *below* the exact energy). SBD sorts internally. Hartree-Fock still
has to be *in* the subspace, but it does not have to be at index 0 of the list
handed to the solver.

## Options worth knowing

```
--sampling-iterations N   outer loop: circuit evaluations
--recovery-iterations N   inner loop: configuration-recovery passes per sample
--n-batches N             independent subspaces per recovery pass; lowest wins
--subspace-dim N          target subspace dimension (sqrt(N) CI strings)
--shots N                 samples drawn from the simulated circuit
--lucj-layers N           LUCJ repetitions
--no-orbital-opt          plain SQD, for the A/B above
--no-refresh-cc           do not re-run CCSD after a rotation (circuit frozen)
--trust-radius X          initial bound on each rotation parameter (default 0.2)
--trust-radius-min X      convergence threshold on the shrinking radius
--recovery-energy-tol X   inner-loop convergence threshold
--sampler uniform         skip the circuit; draw random Hamming-weight bitstrings
--report PATH             JSON report with the trajectory, versions, git SHA
```

If the subspace dimension is pool-limited (fewer unique CI strings were sampled
than the target asks for), the reported `dim` column is smaller than requested —
raise `--shots`.

## Layout

```
src/qcsc_closed_loop/
  systems.py       system registry: active space, FCIDUMP path, references
  hamiltonian.py   FCIDUMP -> RHF -> CCSD; CCSD refresh in a rotated basis
  sampling.py      LUCJ circuit construction, ffsim simulation, uniform fallback
  recovery.py      configuration recovery, post-selection, batch subsampling
  solver.py        eigensolver abstraction (sbd | pyscf), batches + RDMs
  orbital_opt.py   fixed-RDM RHF orbital optimization and integral rotation
  closed_loop.py   the nested loop itself
  report.py        JSON report, iteration/recovery tables, plot
  cli.py           argument parsing
run.py                    CLI entry point
notebooks/                notebook version, with the nested loop written out
scripts/                  FCIDUMP (re)generation, environment check
../data/n2_10o.fcidump    the N2 active-space Hamiltonian (tracked, shared)
tests/                    15 tests (gradient vs finite differences, end-to-end)
```

`algorithms/sbd` is not modified by this tutorial.

## Out of scope

The `../mpi4py` and `../prefect` variants, the fulqrum comparison, and the UHF /
BS-UHF paths. The in-progress BS-UHF-SQD work lives on the
`qdc2026-qcsc-tutorial` branch.
