# QDC 2026 — Expected results

What the runs should produce, and how to tell a correct run from a plausible-looking wrong one.

## Read the reports, not the terminal

Every phase writes the same JSON schema through `src/qdc26_qcsc/report.py`, and prints the same
summary block. The comparison the session is built on — same system, same algorithm, three
backends — only holds up if the three phases emit the *same* record, so the schema is owned in
one place and no entry point formats its own output.

The shape of the summary block (the energy and subspace size here are **illustrative of the
format, not a measured result** — the reference values in the next section are the real ones):

```
phase              : phase2
system             : [4Fe-4S] (54e, 36o) 72q
solver             : sbd
ranks              : 32
subspace dim       : 1,284,196
total energy (Ha)  : -326.8412739851
wall time (s)      : 412.7
vs classical references:
  ccsd_t        -327.176189     +334.9 mHa
  uccsd         -326.867807      +26.5 mHa
  uhf           -325.998743     -842.5 mHa
```

Only two fields are expected to differ between an otherwise-identical laptop run and
supercomputer run: `phase`, and `execution`. **If you diff two reports and find changes
anywhere else, the science moved** — which is exactly what this tutorial claims does not
happen. That diff is the most useful single check in the whole tutorial.

The rest of the record is there so a number stays explainable months later: `provenance`
carries the timestamp, hostname, platform, machine, Python version, git SHA, versions of the
nine packages that decide reproducibility (recorded as `null` when absent, not omitted — "pyscf:
null" is itself a useful fact), and the scheduler's own job identity (`SLURM_JOB_ID`,
`PJM_JOBID`, …) when there is one.

## Reference energies

### [4Fe-4S] (54e, 36o), 72 qubits

Classical anchors, from
[`docs/2026-07-08/FE4S4_FINAL_RESULTS.md`](https://github.com/qiskit-community/qcsc-prefect/tree/main/docs/2026-07-08):

| Method | Total energy (Ha) |
|---|---|
| UHF | −325.998743 |
| UCCSD | −326.867807 |
| CCSD(T) | −327.176189 |

Read these as a ladder rather than as a target. UHF is the reference the samples were drawn
from, so an SQD energy **above** UHF means something is wrong — not merely unconverged.
UCCSD is the honest milestone for a converged SQD run at reachable subspace sizes. CCSD(T) is
further down and is not what a session-length run will reach.

For calibration on how much the subspace matters: a CISD-injected subspace on this system
reaches −326.8055 Ha. The energy is a function of which determinants made it into the
subspace, which is why `--samples_per_batch` and `--num_batches` are the two knobs that
actually move the answer.

### The other two systems

| `--system` | Active space | Qubits | α-strings | Full-CI dimension |
|---|---|---|---|---|
| `n2` | (14e, 18o) | 36 | C(18,7) = 31,824 | 1.0 × 10⁹ |
| `fe2s2` | (30e, 20o) | 40 | C(20,15) = 15,504 | 2.4 × 10⁸ |
| `fe4s4` | (54e, 36o) | 72 | C(36,27) = 94,143,280 | 8.9 × 10¹⁵ |

Reference energies for `n2` and `fe2s2` are generated rather than committed:

```bash
make refs SYSTEM=fe2s2
```

That reuses the repo's existing Prefect-free generator,
`algorithms/sbd/sweep/build_fe2s2_refs.py`, which computes UHF, RHF, UCCSD, CCSD(T), HCI and
DMRG from a FCIDUMP header. It is molecule-agnostic despite the name. HCI is skipped above
`HCI_MAX_NORB` (default 24) because selected CI on a 36-orbital space hangs for hours, and DMRG
needs `block2` — so a **partial `refs.json` is normal** and the tooling reads whatever keys are
present.

## Phase by phase

### Phase 1 — `n2`, the smoke test

Minutes on a laptop, converging at a small subspace. `n2` is not the smallest active space here
— its full-CI dimension is four times `fe2s2`'s — but it is closed-shell and weakly correlated,
so the SQD loop converges fast. That is what makes it a smoke test: if it does not converge,
your install is wrong, not your physics.

### Phase 1 — `fe2s2`, the real thing on a laptop

Genuinely open-shell and strongly correlated, and still small enough for one process. This is
the run to use when demonstrating that the tutorial is not a toy: it is the same code path, the
same eigensolver, the same convergence criteria as the 72-qubit run.

Run it both ways and compare:

```bash
python phase1_baseline/run.py --system fe2s2 --solver pyscf --report runs/fe2s2_pyscf.json
python phase1_baseline/run.py --system fe2s2 --solver sbd   --report runs/fe2s2_sbd.json
```

Two different eigensolvers on the same subspace should agree to the eigensolver tolerance. If
they do not, suspect the subspace construction, not the eigensolver — both are solving the same
matrix.

### Phase 1 — `fe4s4`, the failure worth showing

```bash
python phase1_baseline/run.py --system fe4s4 --samples_per_batch 5000
```

**Expect this to exhaust memory or run unacceptably long.** That is the correct outcome and the
motivation for the rest of the session: Fe4S4's full CI space is 8.9 × 10¹⁵ determinants, and
even the *sampled subspace* stops fitting in one process well before the energy converges.
Showing this is more convincing than asserting it.

### Phase 2 — `fe4s4` at scale

The energy should improve monotonically as the subspace grows, and the SQD outer loop's
self-consistency should settle: the occupancies stop moving, then the energy stops moving.
`--energy_tol` and `--occupancies_tol` are the two convergence criteria, and `iterations` in
the report records the per-iteration trace so you can see which one actually stopped the loop.

Scaling check worth doing before a live demo: the same system and the same SQD parameters at 4,
8 and 16 ranks should produce the *same energy* — only faster. A rank count that changes the
answer means the MPI decomposition is wrong, not that it is more accurate.

### Phase 3 — the same numbers, from somewhere else

The authoritative report is the JSON `run_mpi.py` writes on the target, in this same schema
(`--remote-report` places it). The local `--report` is a breadcrumb recording how the job was
launched. Diffing the remote Phase 3 report against a Phase 2 report of the same size is the
end of the story: `phase` and `execution` differ, and nothing else does.

## Synthetic samples will not reproduce any of this

With `--counts` omitted, runs generate uniform random bitstrings at the correct α/β Hamming
weights via `generate_counts_bipartite_hamming`. This exercises the whole pipeline end to end
and is the right thing for an install check — but it is not a quantum sample, and it **will not
reproduce any published energy**. Expect an energy well above UHF and no useful convergence.

Every report records `samples.source`, so a synthetic run is never mistaken for a measured one
after the fact. For real numbers you need two fetched files — the integrals and the pool:

```bash
python scripts/fetch_data.py --list
python scripts/fetch_data.py fe4s4_fcidump      # required for --system fe4s4 at all
python scripts/fetch_data.py fe4s4_kingston     # the measured samples
```

`fe4s4_kingston` is the `ibm_kingston` pool behind the Fe4S4 reference table above: 5 × 10⁶
shots → 1,955,531 kept (~40 % retention, with reset mitigation, DD-XY4 and measurement
twirling).

## Sanity checks, in order of usefulness

1. **Is the energy below UHF?** If not, stop — the subspace is not capturing the reference
   determinant. Try `--include_hf`, which forces the lowest-index determinant in. Any single
   determinant's own diagonal energy is a hard lower bound on what a subspace containing it can
   reach, so if forcing it in moves the answer, your sampled pool was missing it.
2. **Did you get past the FCIDUMP checks?** If the run started, you did — and that is worth
   knowing, because it is the check with no visible output. `require_fcidump` verifies the
   file's SHA-256 against the registry before anything is read, and `load_problem` then
   cross-checks NORB / NELEC / MS2. The checksum is the one that matters here: the Fe4S4
   energies above were produced with one specific integral file, and a *different* Fe4S4
   FCIDUMP with a byte-identical header exists in this repository's history. Run against that
   one and the comparisons on this page no longer mean anything, with nothing in the output to
   indicate it. A header identifies an active space; only a checksum identifies the integrals
   in it.
3. **Did the subspace dimension grow between iterations?** A flat `subspace_dim` across the
   outer loop means configuration recovery is not adding anything, and the energy will not
   improve no matter how long you wait.
4. **Does `provenance.packages` show what you think it does?** A `sbd-eigensolver: null` in a
   report you believed came from an SBD run means `--solver` silently fell back.

## Back to

- [Overview](qdc2026_overview.md)
- [Laptop setup](qdc2026_setup_laptop.md)
- [HPC setup](qdc2026_setup_hpc.md)
