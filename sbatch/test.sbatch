#!/bin/bash

#SBATCH --job-name=autoreg_test           #This is the name of your job
#SBATCH --cpus-per-task=4                 #This is the number of cores reserved
#SBATCH --mem=64G             #This is the memory reserved per core.

#SBATCH --time=00:30:00        #This is the time that your task will run
#SBATCH --qos=dokmanic,h200-30min   #You will run in this queue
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
uv run oceanography_with_flowers/test.py --model-path config/flower.yaml --data-path config/test.yaml
