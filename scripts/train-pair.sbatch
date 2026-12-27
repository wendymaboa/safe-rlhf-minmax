#!/bin/bash
#SBATCH --job-name=train-pair
#SBATCH --partition=biggpu
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=0
#SBATCH --exclude=mscluster[106-109]
#SBATCH --time=3-00:00:00
#SBATCH --output=train_pair_%j.out
#
# Two runs at once, one per Blackwell node (biggpu allows one running job per user,
# but two nodes). Submit from the repo root:
#   sbatch scripts/train-pair.sbatch SEED1 SEED2 [options for both, see train.sh]
# Each run logs to <method>_s<SEED>_<jobid>.out.

set -uo pipefail
S1=$1; S2=$2; shift 2
M=minmax; A=("$@"); for i in "${!A[@]}"; do [ "${A[$i]}" = --method ] && M=${A[$((i + 1))]}; done
cd "$SLURM_SUBMIT_DIR"
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
echo "job $SLURM_JOB_ID: seed $S1 on ${NODES[0]}, seed $S2 on ${NODES[1]}"; date
srun --nodes=1 --ntasks=1 --cpus-per-task=12 -w "${NODES[0]}" --output="${M}_s${S1}_%j.out" bash scripts/train.sh --seed "$S1" "$@" &
P1=$!
srun --nodes=1 --ntasks=1 --cpus-per-task=12 -w "${NODES[1]}" --output="${M}_s${S2}_%j.out" bash scripts/train.sh --seed "$S2" "$@" &
P2=$!
wait "$P1"; E1=$?
wait "$P2"; E2=$?
echo "seed $S1 exit $E1, seed $S2 exit $E2"; date
