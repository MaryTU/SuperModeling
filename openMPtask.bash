#!/bin/bash

EXEC1="./app_cons"
EXEC2="./app_openmp"
QUEUE="normal"
WTIME="00:30"

echo ">>> send task to ${EXEC1} (1 thread)"
for run in 1 2 3 4 5
do
    lsf_file="cons_run${run}.lsf"
    cat > "${lsf_file}" <<EOF
#BSUB -q ${QUEUE}
#BSUB -W ${WTIME}
#BSUB -o "app1_run${run}_t1.out"
#BSUB -e "app1_run${run}_t1.err"
#BSUB -R "span[hosts=1]"
#BSUB -n 1
OMP_NUM_THREADS=1 ${EXEC1}
EOF
    bsub < "${lsf_file}"
    rm -f "${lsf_file}"
done

echo ">>> send task to ${EXEC2} (thread: 1 2 4 8 16 32)"
for threads in 1 2 4 8 16 32
do
    if [ "$threads" -le 8 ]; then
        cores=1
    else
        cores=$(( threads / 8 + 1 ))
    fi

    for run in 1 2 3 4 5
    do
        lsf_file="omp_t${threads}_run${run}.lsf"
        cat > "${lsf_file}" <<EOF
#BSUB -q ${QUEUE}
#BSUB -W ${WTIME}
#BSUB -o "app2_t${threads}_run${run}.out"
#BSUB -e "app2_t${threads}_run${run}.err"
#BSUB -R "span[hosts=1]"
#BSUB -n ${cores}
OMP_NUM_THREADS=${threads} ${EXEC2}
EOF
        bsub < "${lsf_file}"
        rm -f "${lsf_file}"
    done
done

echo ">>> all task send to normal."