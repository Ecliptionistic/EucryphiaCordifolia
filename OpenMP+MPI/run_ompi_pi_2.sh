#!/bin/bash
#SBATCH -p low
#SBATCH -N 1
#SBATCH --ntasks=48
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH -o ompi_results_pi_2.txt

module load mpi/mpich/4.3.0

srun -n32 --cpu_bind=none ./wave_ompi 512 pi 0.01
srun -n32 --cpu_bind=none ./wave_ompi 512 pi 0.01
srun -n32 --cpu_bind=none ./wave_ompi 512 pi 0.01
srun -n32 --cpu_bind=none ./wave_ompi 512 pi 0.01

srun -n48 --cpu_bind=none ./wave_ompi 512 pi 0.01
srun -n48 --cpu_bind=none ./wave_ompi 512 pi 0.01
srun -n48 --cpu_bind=none ./wave_ompi 512 pi 0.01
srun -n48 --cpu_bind=none ./wave_ompi 512 pi 0.01