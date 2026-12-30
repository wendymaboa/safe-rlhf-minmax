#!/bin/bash
#SBATCH --job-name=train
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=0
#SBATCH --exclude=mscluster[106-109]
#SBATCH --time=3-00:00:00
#SBATCH --output=train_%j.out
#
# One run on one RTX PRO 6000 Blackwell node. Submit from the repo root:
#   sbatch scripts/train.sbatch [--method minmax|minmax_c2|ppolag|repo] [--seed N] [--rank N] [--fraction F] [--smoke]

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
bash scripts/train.sh "$@"
