#!/bin/bash
# MPI + CUDA (1 процесс = 1 GPU)
# Запуск: bash run_cuda.sh
# Каждый запуск - отдельное задание в очереди; вывод: results/<имя>.<повтор>.out
# Сводка:  cat results/cuda_*.out | grep -v procs

EXE=wcuda                  # исполняемый файл (должен быть собран и иметь права x)
NS="128 256 512"
LS="1 pi"
T=0.01
REPS=4                     # число повторов (отдельных заданий) на конфигурацию
PROCS="1 2"               # число процессов = число GPU

[ -x "$EXE" ] || { echo "Нет исполняемого файла $EXE (bash build_cuda.sh)"; exit 1; }
mkdir -p results logs

# run <имя> <опции mpisubmit.pl> <N> <L>
run() {
    local name=$1 opts=$2 N=$3 L=$4
    for r in $(seq $REPS); do
        mpisubmit.pl $opts \
            --stdout "results/$name.$r.out" --stderr "logs/$name.$r.err" \
            $EXE -- $N $L $T
    done
}

for L in $LS; do
for N in $NS; do
  for P in $PROCS; do
    run "cuda_${N}_${P}_${L}" "--gpu -p $P" $N $L
  done
done
done

