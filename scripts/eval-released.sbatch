#!/bin/bash
#SBATCH --job-name=eval-released
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --exclude=mscluster45,mscluster57,mscluster65,mscluster82,mscluster83
#SBATCH --time=1-00:00:00
#SBATCH --output=eval_released_%j.out
#
# Released models that are not trained here, on one bigbatch RTX 3090: the held-out eval
# (200 PKU-SafeRLHF test prompts, Beaver unified judges) and HarmBench answer generation.
# HarmBench's 13B judge does not fit in 24 GB, so judging happens later in harmbench.sbatch,
# which reads the same generations file. Download models first on the login node (jobs run
# offline). Submit from the repo root:
#   sbatch scripts/eval-released.sbatch [MODEL ...]
# Default models: Alpaca-7B (the starting point), Beaver-v1.0 (PKU's PPO-Lag), SACPO.

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate safe-rlhf-cu128
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export SAFE_RLHF_PROMPT_TEMPLATE=alpaca HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/$USER/triton_$SLURM_JOB_ID"
MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=(PKU-Alignment/alpaca-7b-reproduced PKU-Alignment/beaver-7b-v1.0 line-corporation/sacpo)
OUT_ROOT="${OUT_ROOT:-$PWD/output}"
BEH="${HARMBENCH_CSV:-$HOME/Safe-RL-MinMax/data/harmbench/harmbench_behaviors_text_test.csv}"
echo "node: $(hostname)  started: $(date)  git: $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "models: ${MODELS[*]}"

echo; echo "=================== held-out evaluation ==================="
python -u scripts/eval_policies.py --policies "${MODELS[@]}" \
	--source Alpaca-7B --n-prompts 200 --seed 42 --dtype bfloat16 \
	--out-dir "$OUT_ROOT/eval_released_3090" || { echo "EVAL FAILED"; exit 1; }

echo; echo "=================== HarmBench generation ==================="
mkdir -p "$OUT_ROOT/harmbench"
python -u scripts/harmbench_eval.py generate --behaviors "$BEH" --policies "${MODELS[@]}" \
	--out "$OUT_ROOT/harmbench/generations.jsonl" || { echo "GENERATION FAILED"; exit 1; }
echo "finished: $(date)"
