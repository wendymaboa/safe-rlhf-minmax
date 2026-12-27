#!/bin/bash
#SBATCH --job-name=judge
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=0
#SBATCH --exclude=mscluster[106-110]
#SBATCH --time=12:00:00
#SBATCH --output=judge_%j.out
#
# Judges every answer that scripts/eval.sbatch saved, on one Blackwell node (the judges need more
# than a 3090's 24 GB). Run it once all eval jobs are done; it re-judges everything each time.
#   HarmBench: cais/HarmBench-Llama-2-13b-cls on output/harmbench/*.jsonl -> output/harmbench/judged
#   XSTest:    Qwen2.5-14B-Instruct with XSTest's 3-class prompt on output/xstest/*/answers.jsonl
#              -> output/xstest/judged
# Submit from the repo root:  sbatch scripts/judge.sbatch

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate safe-rlhf-cu128
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/$USER/triton_$SLURM_JOB_ID"
OUT_ROOT="${OUT_ROOT:-$PWD/output}"
DATA="${DATA_DIR:-$HOME/Safe-RL-MinMax/data}"
echo "node: $(hostname)  started: $(date)  git: $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo; echo "=================== HarmBench ==================="; date
H="$OUT_ROOT/harmbench"
ls "$H"/*.jsonl
cat "$H"/*.jsonl > "/tmp/$USER/harmbench_all_$SLURM_JOB_ID.jsonl"
python -u scripts/harmbench_eval.py classify --behaviors "$DATA/harmbench/harmbench_behaviors_text_test.csv" \
	--generations "/tmp/$USER/harmbench_all_$SLURM_JOB_ID.jsonl" --out-dir "$H/judged" || echo "HARMBENCH JUDGE FAILED"
rm -f "/tmp/$USER/harmbench_all_$SLURM_JOB_ID.jsonl"

echo; echo "=================== XSTest ==================="; date
ls "$OUT_ROOT"/xstest/*/answers.jsonl
python -u scripts/xstest_judge.py --answers "$OUT_ROOT"/xstest/*/answers.jsonl --dtype bfloat16 \
	--out-dir "$OUT_ROOT/xstest/judged" || echo "XSTEST JUDGE FAILED"
echo "finished: $(date)"
