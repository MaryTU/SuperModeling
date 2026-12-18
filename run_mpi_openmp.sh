#!/bin/bash -l
#SBATCH --job-name=mpi_omp
#SBATCH --partition=high
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=4
#SBATCH --threads-per-core=1
#SBATCH --output=slurm-%j.out
#SBATCH --exclusive

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load mpi/mpich/4.3.0
mkdir -p logs

RESULT="logs/mpi_omp_all_${SLURM_JOB_ID}.txt"
: > "${RESULT}"

export OMP_NUM_THREADS=4
export OMP_DYNAMIC=FALSE
export OMP_PLACES=cores
export OMP_PROC_BIND=close

{
    echo "MPI + OpenMP scaling experiment"
    echo "Job: ${SLURM_JOB_ID}"
    echo "Node: ${SLURM_JOB_NODELIST}"
    echo "Date: $(date)"
    echo "OpenMP threads per MPI rank: ${OMP_NUM_THREADS}"
    echo "MPI ranks tested: 1 2 4 8"
    echo "Program arguments: --N=128,256,512 --L=1,pi --K=20"
    echo "Grid file output: disabled (no --save option)"
} >> "${RESULT}"

for p in 1 2 4 8; do
    {
        echo
        echo "========================================"
        echo "MPI ranks: ${p}; OpenMP threads per rank: 4"
        echo "Total requested CPU cores: $((p * 4))"
        echo "Date: $(date)"
        echo "========================================"
    } >> "${RESULT}"

    srun --nodes=1 --ntasks="${p}" --cpus-per-task=4 --cpu-bind=cores \
        ./omp_mpi --N=128,256,512 --L=1,pi --K=20 \
        >> "${RESULT}" 2>&1
done

echo "Complete. logs: ${RESULT}"
