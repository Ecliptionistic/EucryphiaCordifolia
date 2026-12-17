#!/bin/bash
# MPI + OpenMP
# Запуск: bash run_ompi.sh
# Каждый запуск - отдельное задание в очереди; вывод: results/<имя>.<повтор>.out
# Сводка:  cat results/ompi_*.out | grep -v procs

EXE=wave_ompi                  # исполняемый файл (должен быть собран и иметь права x)
NS="128 256 512"
LS="1 pi"
T=0.01
REPS=4                     # число повторов (отдельных заданий) на конфигурацию
CONFIGS="1:1 1:4 2:4 4:4 8:4"   # процессов:нитей на процесс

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
  for cfg in $CONFIGS; do
    P=${cfg%%:*}; TH=${cfg##*:}
    run "ompi_${N}_${P}x${TH}_${L}" "-p $P -t $TH" $N $L
  done
done
done
