#!/bin/bash
#SBATCH -p low
#SBATCH -N 2
#SBATCH --exclusive
#SBATCH -o ompi_results_pi.txt

module load mpi/mpich/4.3.0

export OMP_PLACES=cores
export OMP_PROC_BIND=close

export OMP_NUM_THREADS=1
srun -n1 -c1 --cpu-bind=cores ./wave_ompi 128 pi 0.01
srun -n1 -c1 --cpu-bind=cores ./wave_ompi 128 pi 0.01
srun -n1 -c1 --cpu-bind=cores ./wave_ompi 128 pi 0.01
srun -n1 -c1 --cpu-bind=cores ./wave_ompi 128 pi 0.01

export OMP_NUM_THREADS=4
srun -n1 -c4 --cpu-bind=cores ./wave_ompi 128 pi 0.01
srun -n1 -c4 --cpu-bind=cores ./wave_ompi 128 pi 0.01
srun -n1 -c4 --cpu-bind=cores ./wave_ompi 128 pi 0.01
srun -n1 -c4 --cpu-bind=cores ./wave_ompi 128 pi 0.01

export OMP_NUM_THREADS=4
srun -n2 -c4 --cpu-bind=cores ./wave_ompi 128 pi 0.01
srun -n2 -c4 --cpu-bind=cores ./wave_ompi 128 pi 0.01
srun -n2 -c4 --cpu-bind=cores ./wave_ompi 128 pi 0.01
srun -n2 -c4 --cpu-bind=cores ./wave_ompi 128 pi 0.01

export OMP_NUM_THREADS=4
srun -n4 -c4 --cpu-bind=cores ./wave_ompi 128 pi 0.01
srun -n4 -c4 --cpu-bind=cores ./wave_ompi 128 pi 0.01
srun -n4 -c4 --cpu-bind=cores ./wave_ompi 128 pi 0.01
srun -n4 -c4 --cpu-bind=cores ./wave_ompi 128 pi 0.01

export OMP_NUM_THREADS=4
srun -n8 -c4 --cpu-bind=cores ./wave_ompi 128 pi 0.01
srun -n8 -c4 --cpu-bind=cores ./wave_ompi 128 pi 0.01
srun -n8 -c4 --cpu-bind=cores ./wave_ompi 128 pi 0.01
srun -n8 -c4 --cpu-bind=cores ./wave_ompi 128 pi 0.01

export OMP_NUM_THREADS=4
srun -n12 -c4 --cpu-bind=cores ./wave_ompi 128 pi 0.01
srun -n12 -c4 --cpu-bind=cores ./wave_ompi 128 pi 0.01
srun -n12 -c4 --cpu-bind=cores ./wave_ompi 128 pi 0.01
srun -n12 -c4 --cpu-bind=cores ./wave_ompi 128 pi 0.01

export OMP_NUM_THREADS=1
srun -n1 -c1 --cpu-bind=cores ./wave_ompi 256 pi 0.01
srun -n1 -c1 --cpu-bind=cores ./wave_ompi 256 pi 0.01
srun -n1 -c1 --cpu-bind=cores ./wave_ompi 256 pi 0.01
srun -n1 -c1 --cpu-bind=cores ./wave_ompi 256 pi 0.01

export OMP_NUM_THREADS=4
srun -n1 -c4 --cpu-bind=cores ./wave_ompi 256 pi 0.01
srun -n1 -c4 --cpu-bind=cores ./wave_ompi 256 pi 0.01
srun -n1 -c4 --cpu-bind=cores ./wave_ompi 256 pi 0.01
srun -n1 -c4 --cpu-bind=cores ./wave_ompi 256 pi 0.01

export OMP_NUM_THREADS=4
srun -n2 -c4 --cpu-bind=cores ./wave_ompi 256 pi 0.01
srun -n2 -c4 --cpu-bind=cores ./wave_ompi 256 pi 0.01
srun -n2 -c4 --cpu-bind=cores ./wave_ompi 256 pi 0.01
srun -n2 -c4 --cpu-bind=cores ./wave_ompi 256 pi 0.01

export OMP_NUM_THREADS=4
srun -n4 -c4 --cpu-bind=cores ./wave_ompi 256 pi 0.01
srun -n4 -c4 --cpu-bind=cores ./wave_ompi 256 pi 0.01
srun -n4 -c4 --cpu-bind=cores ./wave_ompi 256 pi 0.01
srun -n4 -c4 --cpu-bind=cores ./wave_ompi 256 pi 0.01

export OMP_NUM_THREADS=4
srun -n8 -c4 --cpu-bind=cores ./wave_ompi 256 pi 0.01
srun -n8 -c4 --cpu-bind=cores ./wave_ompi 256 pi 0.01
srun -n8 -c4 --cpu-bind=cores ./wave_ompi 256 pi 0.01
srun -n8 -c4 --cpu-bind=cores ./wave_ompi 256 pi 0.01

export OMP_NUM_THREADS=4
srun -n12 -c4 --cpu-bind=cores ./wave_ompi 256 pi 0.01
srun -n12 -c4 --cpu-bind=cores ./wave_ompi 256 pi 0.01
srun -n12 -c4 --cpu-bind=cores ./wave_ompi 256 pi 0.01
srun -n12 -c4 --cpu-bind=cores ./wave_ompi 256 pi 0.01

export OMP_NUM_THREADS=1
srun -n1 -c1 --cpu-bind=cores ./wave_ompi 512 pi 0.01
srun -n1 -c1 --cpu-bind=cores ./wave_ompi 512 pi 0.01
srun -n1 -c1 --cpu-bind=cores ./wave_ompi 512 pi 0.01
srun -n1 -c1 --cpu-bind=cores ./wave_ompi 512 pi 0.01

export OMP_NUM_THREADS=4
srun -n1 -c4 --cpu-bind=cores ./wave_ompi 512 pi 0.01
srun -n1 -c4 --cpu-bind=cores ./wave_ompi 512 pi 0.01
srun -n1 -c4 --cpu-bind=cores ./wave_ompi 512 pi 0.01
srun -n1 -c4 --cpu-bind=cores ./wave_ompi 512 pi 0.01

export OMP_NUM_THREADS=4
srun -n2 -c4 --cpu-bind=cores ./wave_ompi 512 pi 0.01
srun -n2 -c4 --cpu-bind=cores ./wave_ompi 512 pi 0.01
srun -n2 -c4 --cpu-bind=cores ./wave_ompi 512 pi 0.01
srun -n2 -c4 --cpu-bind=cores ./wave_ompi 512 pi 0.01

export OMP_NUM_THREADS=4
srun -n4 -c4 --cpu-bind=cores ./wave_ompi 512 pi 0.01
srun -n4 -c4 --cpu-bind=cores ./wave_ompi 512 pi 0.01
srun -n4 -c4 --cpu-bind=cores ./wave_ompi 512 pi 0.01
srun -n4 -c4 --cpu-bind=cores ./wave_ompi 512 pi 0.01

export OMP_NUM_THREADS=4
srun -n8 -c4 --cpu-bind=cores ./wave_ompi 512 pi 0.01
srun -n8 -c4 --cpu-bind=cores ./wave_ompi 512 pi 0.01
srun -n8 -c4 --cpu-bind=cores ./wave_ompi 512 pi 0.01
srun -n8 -c4 --cpu-bind=cores ./wave_ompi 512 pi 0.01

export OMP_NUM_THREADS=4
srun -n12 -c4 --cpu-bind=cores ./wave_ompi 512 pi 0.01
srun -n12 -c4 --cpu-bind=cores ./wave_ompi 512 pi 0.01
srun -n12 -c4 --cpu-bind=cores ./wave_ompi 512 pi 0.01
srun -n12 -c4 --cpu-bind=cores ./wave_ompi 512 pi 0.01

