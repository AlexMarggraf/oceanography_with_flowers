#!/bin/bash

#SBATCH --job-name=fno_final_rollout          #This is the name of your job
#SBATCH --cpus-per-task=16                 #This is the number of cores reserved
#SBATCH --mem=256G              #This is the memory reserved per core.

#SBATCH --time=24:00:00        #This is the time that your task will run
#SBATCH --qos=a100-1day    #You will run in this queue
#SBATCH --partition=a100
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1

# Paths to STDOUT or STDERR files should be absolute or relative to current working directory
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

#This job runs from the current working directory

#Remember:
#The variable $TMPDIR points to the local hard disks in the computing nodes.
#The variable $HOME points to your home directory.
#The variable $SLURM_JOBID stores the ID number of your job.


#load your required modules below
#################################
module purge
module load CUDA/13.0


#export your required environment variables below
#################################################
export WANDB_MODE=online
export FORCE_CUDA=1
export TORCHINDUCTOR_COMPILE_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

#add your command lines below
#############################
uv run oceanography_with_flowers/train.py --model-path config/fno.yaml --data-path config/pactcs30.yaml
