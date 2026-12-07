#!/bin/bash

#SBATCH --job-name=lerp                  #This is the name of your job
#SBATCH --cpus-per-task=1                 #This is the number of cores reserved
#SBATCH --mem=256G              #This is the memory reserved per core.

#SBATCH --time=06:00:00        #This is the time that your task will run
#SBATCH --qos=6hours       #You will run in this queue
#SBATCH --partition=scicore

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


#export your required environment variables below
#################################################


#add your command lines below
#############################
uv run scripts/lerp.py --path "/scicore/home/dokman0000/GROUP/pactcs30"
