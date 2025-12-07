#!/bin/bash -l
#SBATCH --job-name=GD_Sweep
#SBATCH --account=<your-account>
#SBATCH --partition=cpu
#SBATCH --qos=default
#SBATCH --nodes=64
#SBATCH --ntasks-per-node=128
#SBATCH --cpus-per-task=1
#SBATCH --time=24:00:00

module purge
module load env/release/2024.1
module load mpi4py          # loads Python, OpenMPI, and dependencies
module load matplotlib
module load SciPy-bundle    # includes pandas and scipy

MAX_ITERS=25000

mpirun -n $SLURM_NTASKS python E1_HyperparameterSweepMPI.py --tol 1e-7 --max_iters $MAX_ITERS --num_starts 100

python G_Plot.py --max_iters $MAX_ITERS