#!/bin/bash
#SBATCH --job-name=qdc26-sqd
#SBATCH --partition=cpu
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=6
#SBATCH --time=01:00:00
#SBATCH --output=runs/slurm-%j.out
#SBATCH --error=runs/slurm-%j.err
#
# Phase 2 on a Slurm cluster.
#
#     sbatch phase2_scaleout/submit.slurm            # defaults below
#     SYSTEM=fe4s4 RANKS=32 sbatch phase2_scaleout/submit.slurm
#
# Edit the #SBATCH block for your allocation: the directives above are the
# resource request, and RANKS below must match --nodes x --ntasks-per-node.
# Phase 3 replaces this file with a Prefect block, which is the point -- this
# script exists so you can see what Phase 3 is generating for you.

set -euo pipefail

SYSTEM=${SYSTEM:-fe4s4}
RANKS=${RANKS:-$((SLURM_NNODES * SLURM_NTASKS_PER_NODE))}
TUTORIAL_DIR=${TUTORIAL_DIR:-$SLURM_SUBMIT_DIR}
VENV=${VENV:-$TUTORIAL_DIR/.venv}

# SBD's three-level decomposition. Everything on the alpha-string axis is the safe
# default; tune it with ADET/BDET/TASK once you have a baseline to compare against.
TASK_COMM=${TASK_COMM:-1}
BDET_COMM=${BDET_COMM:-1}
ADET_COMM=${ADET_COMM:-$((RANKS / (TASK_COMM * BDET_COMM)))}

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}

# Every rank opens the FCIDUMP itself, so it must live on a shared filesystem.
# Node-local /tmp works on rank 0 and fails everywhere else.
# export FE4S4_FCIDUMP=/shared/qdc26/data/fcidump_Fe4S4_MO.txt

cd "$TUTORIAL_DIR"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

echo "host=$(hostname) ranks=$RANKS grid=${TASK_COMM}x${ADET_COMM}x${BDET_COMM}"
echo "omp_num_threads=$OMP_NUM_THREADS system=$SYSTEM"

mkdir -p runs

# srun is preferred over mpirun on a Slurm cluster with PMI support: it inherits the
# allocation instead of re-deriving it. Swap in `mpirun -n "$RANKS"` if your site's
# Open MPI is not built against Slurm's PMI.
srun --ntasks="$RANKS" python phase2_scaleout/run_mpi.py \
    --system "$SYSTEM" \
    --solver sbd \
    --task_comm_size "$TASK_COMM" \
    --adet_comm_size "$ADET_COMM" \
    --bdet_comm_size "$BDET_COMM" \
    --report "runs/phase2_${SYSTEM}_n${RANKS}_${SLURM_JOB_ID}.json" \
    "$@"
