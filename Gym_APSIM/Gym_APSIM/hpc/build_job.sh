#!/bin/bash
#SBATCH -n 1
#SBATCH -J container_build
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH -p main
#SBATCH -q main
#SBATCH --mem=32G
#SBATCH -e job_logs/errors.%A
#SBATCH -o job_logs/output.%A

module load apptainer/1.3.4-1
export APPTAINER_CACHEDIR=/scratch/cjderringer/apptainer_cache
export APPTAINER_TMPDIR=/scratch/cjderringer/apptainer_tmp
apptainer cache clean -f
apptainer build --force $PWD/Gym_APSIM/Gym_APSIM/hpc/gym_apsim_container.sif $PWD/Gym_APSIM/Gym_APSIM/hpc/gym_apsim.def