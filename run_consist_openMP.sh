#!/bin/bash -l
#SBATCH --job-name=consist_omp
#SBATCH --partition=high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --threads-per-core=1                    # на логических ядрах
#SBATCH --output=slurm-%j.out
#SBATCH --exclusive

set -euo pipefail
# каталог откуда запустили текущий .sh
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

SERIAL_LOG="logs/consist_serial_${SLURM_JOB_ID}.txt"
OMP_LOG="logs/openmp_all_${SLURM_JOB_ID}.txt"
# создаем или очищаем файлы
: > "${SERIAL_LOG}"
: > "${OMP_LOG}"

export OMP_DYNAMIC=FALSE
export OMP_PLACES=cores
export OMP_PROC_BIND=close

{
    echo "Sequential run"
    echo "Job: ${SLURM_JOB_ID}"
    echo "Node: ${SLURM_JOB_NODELIST}"
    echo "Date: $(date)"
    echo "Command: ./consist"
    echo "----------------------------------------"
} >> "${SERIAL_LOG}"

export OMP_NUM_THREADS=1
srun --nodes=1 --ntasks=1 --cpus-per-task=1 --cpu-bind=cores \
    ./consist >> "${SERIAL_LOG}" 2>&1



for t in 1 2 4 8 16 32; do
    {
        echo
        echo "========================================"
        echo "OpenMP run: OMP_NUM_THREADS=${t}"
        echo "Job: ${SLURM_JOB_ID}"
        echo "Node: ${SLURM_JOB_NODELIST}"
        echo "Date: $(date)"
        echo "========================================"
    } >> "${OMP_LOG}"

    export OMP_NUM_THREADS="${t}"
    srun --nodes=1 --ntasks=1 --cpus-per-task="${t}" --cpu-bind=cores \
        ./openMP >> "${OMP_LOG}" 2>&1
done

echo "Complete. logs: ${SERIAL_LOG} and ${OMP_LOG}"
