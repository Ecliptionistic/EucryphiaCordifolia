#!/bin/bash
#SBATCH -p low
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --exclusive
#SBATCH -o omp_results_pi.txt

OMP_NUM_THREADS=1 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01
OMP_NUM_THREADS=1 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01
OMP_NUM_THREADS=1 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01
OMP_NUM_THREADS=1 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01

OMP_NUM_THREADS=4 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01
OMP_NUM_THREADS=4 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01
OMP_NUM_THREADS=4 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01
OMP_NUM_THREADS=4 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01

OMP_NUM_THREADS=8 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01
OMP_NUM_THREADS=8 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01
OMP_NUM_THREADS=8 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01
OMP_NUM_THREADS=8 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01

OMP_NUM_THREADS=16 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01
OMP_NUM_THREADS=16 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01
OMP_NUM_THREADS=16 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01
OMP_NUM_THREADS=16 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01

OMP_NUM_THREADS=32 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01
OMP_NUM_THREADS=32 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01
OMP_NUM_THREADS=32 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01
OMP_NUM_THREADS=32 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01

OMP_NUM_THREADS=48 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01
OMP_NUM_THREADS=48 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01
OMP_NUM_THREADS=48 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01
OMP_NUM_THREADS=48 srun -n1 -c48 --cpu_bind=none ./wave_omp 128 pi 0.01

OMP_NUM_THREADS=1 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01
OMP_NUM_THREADS=1 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01
OMP_NUM_THREADS=1 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01
OMP_NUM_THREADS=1 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01

OMP_NUM_THREADS=4 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01
OMP_NUM_THREADS=4 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01
OMP_NUM_THREADS=4 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01
OMP_NUM_THREADS=4 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01

OMP_NUM_THREADS=8 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01
OMP_NUM_THREADS=8 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01
OMP_NUM_THREADS=8 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01
OMP_NUM_THREADS=8 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01

OMP_NUM_THREADS=16 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01
OMP_NUM_THREADS=16 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01
OMP_NUM_THREADS=16 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01
OMP_NUM_THREADS=16 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01

OMP_NUM_THREADS=32 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01
OMP_NUM_THREADS=32 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01
OMP_NUM_THREADS=32 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01
OMP_NUM_THREADS=32 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01

OMP_NUM_THREADS=48 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01
OMP_NUM_THREADS=48 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01
OMP_NUM_THREADS=48 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01
OMP_NUM_THREADS=48 srun -n1 -c48 --cpu_bind=none ./wave_omp 256 pi 0.01

OMP_NUM_THREADS=1 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01
OMP_NUM_THREADS=1 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01
OMP_NUM_THREADS=1 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01
OMP_NUM_THREADS=1 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01

OMP_NUM_THREADS=4 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01
OMP_NUM_THREADS=4 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01
OMP_NUM_THREADS=4 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01
OMP_NUM_THREADS=4 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01

OMP_NUM_THREADS=8 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01
OMP_NUM_THREADS=8 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01
OMP_NUM_THREADS=8 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01
OMP_NUM_THREADS=8 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01

OMP_NUM_THREADS=16 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01
OMP_NUM_THREADS=16 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01
OMP_NUM_THREADS=16 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01
OMP_NUM_THREADS=16 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01

OMP_NUM_THREADS=32 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01
OMP_NUM_THREADS=32 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01
OMP_NUM_THREADS=32 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01
OMP_NUM_THREADS=32 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01

OMP_NUM_THREADS=48 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01
OMP_NUM_THREADS=48 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01
OMP_NUM_THREADS=48 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01
OMP_NUM_THREADS=48 srun -n1 -c48 --cpu_bind=none ./wave_omp 512 pi 0.01