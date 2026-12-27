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
#   sbatch scripts/train-pair.sbatch 42 1 [options for both, see train.sh]
#   sbatch scripts/train-pair.sbatch minmax:2 ppolag:2     (a method per run)
# Each run logs to <method>_s<SEED>_<jobid>.out.

set -uo pipefail
R1=$1; R2=$2; shift 2
M=minmax; A=("$@"); for i in "${!A[@]}"; do [ "${A[$i]}" = --method ] && M=${A[$((i + 1))]}; done
cd "$SLURM_SUBMIT_DIR"
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
echo "job $SLURM_JOB_ID: $R1 on ${NODES[0]}, $R2 on ${NODES[1]}"; date

start_run() {  # start_run RUN NODE: RUN is SEED or METHOD:SEED
	local method=$M seed=$1 node=$2
	[[ "$1" == *:* ]] && { method=${1%%:*}; seed=${1##*:}; }
	srun --nodes=1 --ntasks=1 --cpus-per-task=12 -w "$node" --output="${method}_s${seed}_%j.out" \
		bash scripts/train.sh --method "$method" --seed "$seed" "${A[@]}" &
}
# Options given after the two runs come last, so an explicit --method there wins over METHOD:.
start_run "$R1" "${NODES[0]}"; P1=$!
start_run "$R2" "${NODES[1]}"; P2=$!
wait "$P1"; E1=$?
wait "$P2"; E2=$?
echo "$R1 exit $E1, $R2 exit $E2"; date
