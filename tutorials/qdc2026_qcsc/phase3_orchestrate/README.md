# Phase 3 — Orchestrate

Submit the Phase 2 payload to whatever target the Prefect blocks name.

```bash
pip install -e '.[phase3]'
cp phase3_orchestrate/blocks.example.toml phase3_orchestrate/blocks.toml
# edit the [hpc] section for your allocation
python phase3_orchestrate/create_blocks.py --config phase3_orchestrate/blocks.toml
python phase3_orchestrate/flow.py --system fe4s4 --ranks 32 --report runs/phase3.json
```

This tier needs **no compiler and no MPI** — it computes nothing locally. It builds an
argument list for `phase2_scaleout/run_mpi.py` and hands it to `run_job_from_blocks`.

Check what it would submit without submitting:

```bash
python phase3_orchestrate/flow.py --system fe4s4 --ranks 32 --print-args
```

## Retargeting is a block edit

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

The payload, the Hamiltonian and the SQD loop are untouched. That is the portability claim,
and it is the reason the blocks live in a TOML file rather than in Python.

## Credentials

**Nothing secret goes in `blocks.toml`.** It holds paths, queue names and node counts.
Credentials come from the environment only — `IBM_API_KEY`, `IBM_CRN`, `IBM_BACKEND`, and
whatever SSH configuration your target needs. `blocks.toml` is gitignored;
`blocks.example.toml` is committed and must stay secret-free.

## Sizing

`num_nodes × mpiprocs` in the execution block must agree with `--ranks` on the flow, because
the flow derives SBD's `task × adet × bdet` decomposition from the rank count.
`create_blocks.py --dry-run` checks for the mismatch, and `flow.py` refuses a grid whose
product does not match.

## Where the answer is

The authoritative report is the JSON that `run_mpi.py` writes **on the target**, in the same
schema every other phase uses — pass `--remote-report` to place it. `--report` writes a local
breadcrumb recording how the job was launched, which is what you want when someone asks six
weeks later which subspace size produced a number.

## Prefect stays here

`qdc26_qcsc.problem` and `qdc26_qcsc.workload` must remain importable without Prefect, so
this directory is the only place it appears. `tests/test_prefect_free.py` enforces that.
