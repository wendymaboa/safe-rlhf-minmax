#!/bin/bash
#SBATCH --job-name=minmax
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=0
#SBATCH --exclude=mscluster[106-109]
#SBATCH --time=3-00:00:00
#SBATCH --output=minmax_%j.out
#
# One MinMax run on one RTX PRO 6000 Blackwell node. Submit from the repo root:
#   sbatch scripts/train.sbatch [--seed N] [--rank N] [--fraction F] [--smoke]

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
bash scripts/train.sh "$@"
