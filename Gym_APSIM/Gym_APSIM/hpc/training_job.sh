#!/bin/bash
#SBATCH -n 1
#SBATCH -J dqn_training
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH -p gpu
#SBATCH -q gpu
#SBATCH --mem=32G
#SBATCH --gres=gpu:v100:1
#SBATCH -e job_logs/errors.%A
#SBATCH -o job_logs/output.%A

module load apptainer/1.3.4-1
apptainer run --nv  --bind /tmp:/local/tmp --bind $PWD/Gym_APSIM/Gym_APSIM/logging:/Gym_APSIM/Gym_APSIM/logging --bind $PWD/ApsimX/Tests/Simulation/ZMQ-Sync:/ApsimX/Tests/Simulation/ZMQ-Sync $PWD/Gym_APSIM/Gym_APSIM/hpc/gym_apsim_container.sif --reward_func economic_profit
apptainer run --nv  --bind /tmp:/local/tmp --bind $PWD/Gym_APSIM/Gym_APSIM/logging:/Gym_APSIM/Gym_APSIM/logging --bind $PWD/ApsimX/Tests/Simulation/ZMQ-Sync:/ApsimX/Tests/Simulation/ZMQ-Sync $PWD/Gym_APSIM/Gym_APSIM/hpc/gym_apsim_container.sif --reward_func with_N_leaching