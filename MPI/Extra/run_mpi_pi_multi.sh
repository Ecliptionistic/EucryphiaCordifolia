#!/bin/bash
#SBATCH -p low
#SBATCH -N 2
#SBATCH --ntasks=48
#SBATCH --cpus-per-task=1
#SBATCH --ntasks-per-node=24
#SBATCH --exclusive
#SBATCH -o mpi_results_pi_multi.txt

module load mpi/mpich/4.3.0

srun -n1 --cpu_bind=none ./wave_mpi 128 pi 0.01
srun -n1 --cpu_bind=none ./wave_mpi 128 pi 0.01
srun -n1 --cpu_bind=none ./wave_mpi 128 pi 0.01
srun -n1 --cpu_bind=none ./wave_mpi 128 pi 0.01

srun -n4 --cpu_bind=none ./wave_mpi 128 pi 0.01
srun -n4 --cpu_bind=none ./wave_mpi 128 pi 0.01
srun -n4 --cpu_bind=none ./wave_mpi 128 pi 0.01
srun -n4 --cpu_bind=none ./wave_mpi 128 pi 0.01

srun -n8 --cpu_bind=none ./wave_mpi 128 pi 0.01
srun -n8 --cpu_bind=none ./wave_mpi 128 pi 0.01
srun -n8 --cpu_bind=none ./wave_mpi 128 pi 0.01
srun -n8 --cpu_bind=none ./wave_mpi 128 pi 0.01

srun -n16 --cpu_bind=none ./wave_mpi 128 pi 0.01
srun -n16 --cpu_bind=none ./wave_mpi 128 pi 0.01
srun -n16 --cpu_bind=none ./wave_mpi 128 pi 0.01
srun -n16 --cpu_bind=none ./wave_mpi 128 pi 0.01

srun -n32 --cpu_bind=none ./wave_mpi 128 pi 0.01
srun -n32 --cpu_bind=none ./wave_mpi 128 pi 0.01
srun -n32 --cpu_bind=none ./wave_mpi 128 pi 0.01
srun -n32 --cpu_bind=none ./wave_mpi 128 pi 0.01

srun -n48 --cpu_bind=none ./wave_mpi 128 pi 0.01
srun -n48 --cpu_bind=none ./wave_mpi 128 pi 0.01
srun -n48 --cpu_bind=none ./wave_mpi 128 pi 0.01
srun -n48 --cpu_bind=none ./wave_mpi 128 pi 0.01

srun -n1 --cpu_bind=none ./wave_mpi 256 pi 0.01
srun -n1 --cpu_bind=none ./wave_mpi 256 pi 0.01
srun -n1 --cpu_bind=none ./wave_mpi 256 pi 0.01
srun -n1 --cpu_bind=none ./wave_mpi 256 pi 0.01

srun -n4 --cpu_bind=none ./wave_mpi 256 pi 0.01
srun -n4 --cpu_bind=none ./wave_mpi 256 pi 0.01
srun -n4 --cpu_bind=none ./wave_mpi 256 pi 0.01
srun -n4 --cpu_bind=none ./wave_mpi 256 pi 0.01

srun -n8 --cpu_bind=none ./wave_mpi 256 pi 0.01
srun -n8 --cpu_bind=none ./wave_mpi 256 pi 0.01
srun -n8 --cpu_bind=none ./wave_mpi 256 pi 0.01
srun -n8 --cpu_bind=none ./wave_mpi 256 pi 0.01

srun -n16 --cpu_bind=none ./wave_mpi 256 pi 0.01
srun -n16 --cpu_bind=none ./wave_mpi 256 pi 0.01
srun -n16 --cpu_bind=none ./wave_mpi 256 pi 0.01
srun -n16 --cpu_bind=none ./wave_mpi 256 pi 0.01

srun -n32 --cpu_bind=none ./wave_mpi 256 pi 0.01
srun -n32 --cpu_bind=none ./wave_mpi 256 pi 0.01
srun -n32 --cpu_bind=none ./wave_mpi 256 pi 0.01
srun -n32 --cpu_bind=none ./wave_mpi 256 pi 0.01

srun -n48 --cpu_bind=none ./wave_mpi 256 pi 0.01
srun -n48 --cpu_bind=none ./wave_mpi 256 pi 0.01
srun -n48 --cpu_bind=none ./wave_mpi 256 pi 0.01
srun -n48 --cpu_bind=none ./wave_mpi 256 pi 0.01

srun -n1 --cpu_bind=none ./wave_mpi 512 pi 0.01
srun -n1 --cpu_bind=none ./wave_mpi 512 pi 0.01
srun -n1 --cpu_bind=none ./wave_mpi 512 pi 0.01
srun -n1 --cpu_bind=none ./wave_mpi 512 pi 0.01

srun -n4 --cpu_bind=none ./wave_mpi 512 pi 0.01
srun -n4 --cpu_bind=none ./wave_mpi 512 pi 0.01
srun -n4 --cpu_bind=none ./wave_mpi 512 pi 0.01
srun -n4 --cpu_bind=none ./wave_mpi 512 pi 0.01

srun -n8 --cpu_bind=none ./wave_mpi 512 pi 0.01
srun -n8 --cpu_bind=none ./wave_mpi 512 pi 0.01
srun -n8 --cpu_bind=none ./wave_mpi 512 pi 0.01
srun -n8 --cpu_bind=none ./wave_mpi 512 pi 0.01

srun -n16 --cpu_bind=none ./wave_mpi 512 pi 0.01
srun -n16 --cpu_bind=none ./wave_mpi 512 pi 0.01
srun -n16 --cpu_bind=none ./wave_mpi 512 pi 0.01
srun -n16 --cpu_bind=none ./wave_mpi 512 pi 0.01

srun -n32 --cpu_bind=none ./wave_mpi 512 pi 0.01
srun -n32 --cpu_bind=none ./wave_mpi 512 pi 0.01
srun -n32 --cpu_bind=none ./wave_mpi 512 pi 0.01
srun -n32 --cpu_bind=none ./wave_mpi 512 pi 0.01

srun -n48 --cpu_bind=none ./wave_mpi 512 pi 0.01
srun -n48 --cpu_bind=none ./wave_mpi 512 pi 0.01
srun -n48 --cpu_bind=none ./wave_mpi 512 pi 0.01
srun -n48 --cpu_bind=none ./wave_mpi 512 pi 0.01