#!/bin/bash
#SBATCH -p low
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --exclusive
#SBATCH -o omp_results_base.txt

srun -n1 -c48 --cpu_bind=none ./wave 128 1 0.01
srun -n1 -c48 --cpu_bind=none ./wave 128 1 0.01
srun -n1 -c48 --cpu_bind=none ./wave 128 1 0.01
srun -n1 -c48 --cpu_bind=none ./wave 128 1 0.01

srun -n1 -c48 --cpu_bind=none ./wave 256 1 0.01
srun -n1 -c48 --cpu_bind=none ./wave 256 1 0.01
srun -n1 -c48 --cpu_bind=none ./wave 256 1 0.01
srun -n1 -c48 --cpu_bind=none ./wave 256 1 0.01

srun -n1 -c48 --cpu_bind=none ./wave 512 1 0.01
srun -n1 -c48 --cpu_bind=none ./wave 512 1 0.01
srun -n1 -c48 --cpu_bind=none ./wave 512 1 0.01
srun -n1 -c48 --cpu_bind=none ./wave 512 1 0.01

srun -n1 -c48 --cpu_bind=none ./wave 128 pi 0.01
srun -n1 -c48 --cpu_bind=none ./wave 128 pi 0.01
srun -n1 -c48 --cpu_bind=none ./wave 128 pi 0.01
srun -n1 -c48 --cpu_bind=none ./wave 128 pi 0.01

srun -n1 -c48 --cpu_bind=none ./wave 256 pi 0.01
srun -n1 -c48 --cpu_bind=none ./wave 256 pi 0.01
srun -n1 -c48 --cpu_bind=none ./wave 256 pi 0.01
srun -n1 -c48 --cpu_bind=none ./wave 256 pi 0.01

srun -n1 -c48 --cpu_bind=none ./wave 512 pi 0.01
srun -n1 -c48 --cpu_bind=none ./wave 512 pi 0.01
srun -n1 -c48 --cpu_bind=none ./wave 512 pi 0.01
srun -n1 -c48 --cpu_bind=none ./wave 512 pi 0.01