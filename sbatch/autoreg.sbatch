#!/bin/bash

#SBATCH --job-name=get_forcings_autoreg           #This is the name of your job
#SBATCH --cpus-per-task=16                 #This is the number of cores reserved
#SBATCH --mem=512G             #This is the memory reserved per core.

#SBATCH --time=24:00:00        #This is the time that your task will run
#SBATCH --qos=dokmanic,h200-1day   #You will run in this queue
#SBATCH --partition=dokmanic-h200,h200
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks=1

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
export FORCE_CUDA=1
export TORCHINDUCTOR_COMPILE_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

#add your command lines below
#############################
uv run oceanography_with_flowers/autoreg.py --model-path config/flower.yaml --data-path config/autoreg.yaml
