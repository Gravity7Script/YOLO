#!/bin/bash
#SBATCH --job-name=Event_YOLO_Train   # Job name
#SBATCH --output=logs/train_%j.out     # Standard output log (%j = Job ID)
#SBATCH --error=logs/train_%j.err      # Error log (%j = Job ID)
#SBATCH --nodes=1                      # Run on a single node
#SBATCH --ntasks-per-node=1            # Single task (let PyTorch handle workers)
#SBATCH --cpus-per-task=16             # CPU cores allocated for DataLoader workers
#SBATCH --gres=gpu:2                   # Request 2x GPUs (e.g. H100 / A100)
#SBATCH --mem=64G                      # CPU System RAM memory
#SBATCH --time=8:00:00                # Maximum execution time (HH:MM:SS)

# ----------------------------------------------------------------------
# 1. Environment & Module Setup (Customize based on HPC cluster setup)
# ----------------------------------------------------------------------
# Create logs folder if it doesn't exist
mkdir -p logs

# Example: Load CUDA and Python/Conda modules (if needed by your cluster)
# module load cuda/12.1
# module load anaconda3

# Activate your virtual environment / Conda env
# source activate event_yolo_env

# ----------------------------------------------------------------------
# 2. PyTorch & CUDA Multi-GPU Environment Variables
# ----------------------------------------------------------------------
export CUDA_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Print job information for debugging
echo "=================================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Running on Node: $(hostname)"
echo "GPUs allocated: $CUDA_VISIBLE_DEVICES"
echo "=================================================="

# ----------------------------------------------------------------------
# 3. Launch Training Script
# ----------------------------------------------------------------------
# Option A: Standard execution (If train_test.py manages device=[0,1] internally)
python train_test.py

# Option B: Recommended for Distributed Data Parallel (DDP) multi-GPU
# python -m torch.distributed.run --nproc_per_node=2 train_test.py