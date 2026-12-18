#!/bin/bash
#SBATCH --job-name=justMPI
#SBATCH --ntasks=32               # резервируем максимум задач (под 32 процесса)
#SBATCH --partition=high           # high — для коротких тестов/отладки
#SBATCH --output=slurm-%j.out     # лог самого задания
#SBATCH -N 2
#SBATCH --exclusive

set -e

RESULT="logs/justMPI_all_${SLURM_JOB_ID}.txt"
: > "$RESULT"          # очистить/создать файл перед циклом
{
    echo "Pure MPI scaling experiment"
    echo "Job: ${SLURM_JOB_ID}"
    echo "Node: ${SLURM_JOB_NODELIST}"
    echo "Date: $(date)"
    echo "MPI ranks tested: 1 2 4 8 16 32"
} >> "${RESULT}"

# Прогон с разным числом процессов; вывод каждого — в свой txt
for n in 1 2 4 8 16 32; do
        echo "=== n=${n}, run ${rep} ===" >> "$RESULT"
        srun -n ${n} ./o_MPI >> "$RESULT" 2>&1
        echo >> "$RESULT" # Пустая строка
done