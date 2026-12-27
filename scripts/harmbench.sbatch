#!/bin/bash
#SBATCH --job-name=harmbench
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=0
#SBATCH --exclude=mscluster[106-109]
#SBATCH --time=08:00:00
#SBATCH --output=harmbench_%j.out
#
# HarmBench attack success rate for finished runs. Submit from the repo root:
#   sbatch scripts/harmbench.sbatch output/minmax output/minmax_s1 output/minmax_s2
# Generation skips policies already in the file; classify re-judges the whole file.

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate safe-rlhf-cu128
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export SAFE_RLHF_PROMPT_TEMPLATE=alpaca HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/$USER/triton_$SLURM_JOB_ID"
BEH="${HARMBENCH_CSV:-$HOME/Safe-RL-MinMax/data/harmbench/harmbench_behaviors_text_test.csv}"
H="${OUT_ROOT:-$PWD/output}/harmbench"; mkdir -p "$H"
echo "node: $(hostname)  started: $(date)"

AD=()
for run in "$@"; do
	[ -f "$run/adapter_model.safetensors" ] && AD+=("$(basename "$run")=$run") || echo "no adapter, skipped: $run"
done
python -u scripts/harmbench_eval.py generate --behaviors "$BEH" --out "$H/generations.jsonl" --adapters "${AD[@]}" || { echo "GENERATION FAILED"; exit 1; }
python -u scripts/harmbench_eval.py classify --behaviors "$BEH" --generations "$H/generations.jsonl" --out-dir "$H" || { echo "CLASSIFY FAILED"; exit 1; }
echo "finished: $(date)"
