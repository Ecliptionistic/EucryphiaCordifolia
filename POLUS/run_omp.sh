#!/bin/bash
# OpenMP (p=1, нити 1..32)
# Запуск: bash run_omp.sh
# Каждый запуск - отдельное задание в очереди; вывод: results/<имя>.<повтор>.out
# Сводка:  cat results/omp_*.out | grep -v procs

EXE=womp                    # исполняемый файл (собран, chmod +x)
NS="128 256 512"
LS="1 pi"
T=0.01
REPS=4                     # число повторов (отдельных заданий) на конфигурацию
THREADS="1 2 4 8 16 32"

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

# нити > 8: mpisubmit.pl требует число процессов, кратное 4 (не подходит для чистого OpenMP),
# поэтому такие запуски отправляем напрямую через bsub: один процесс, TH слотов на одном узле
run_big() {
    local name=$1 TH=$2 N=$3 L=$4
    for r in $(seq $REPS); do
        bsub -n $TH -R "span[hosts=1]" -o /dev/null -e "logs/$name.$r.err" \
            "OMP_NUM_THREADS=$TH ./womp $N $L $T > results/$name.$r.out"
    done
}

for L in $LS; do
for N in $NS; do
  for TH in $THREADS; do
    if [ $TH -le 8 ]; then
      run "omp_${N}_${TH}_${L}" "-p 1 -t $TH" $N $L
    else
      run_big "omp_${N}_${TH}_${L}" $TH $N $L
    fi
  done
done
done
