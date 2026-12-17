#!/bin/bash
# Последовательная программа
# Запуск: bash run_base.sh
# Каждый запуск - отдельное задание в очереди; вывод: results/<имя>.<повтор>.out
# Сводка:  cat results/base_*.out | grep -v procs

EXE=wb                  # исполняемый файл (должен быть собран и иметь права x)
NS="128 256 512"
LS="1 pi"
T=0.01
REPS=4                     # число повторов (отдельных заданий) на конфигурацию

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
  run "base_${N}_${L}" "-p 1" $N $L
done
done
