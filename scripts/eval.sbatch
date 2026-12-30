#!/bin/bash
#SBATCH --job-name=eval
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --exclude=mscluster45,mscluster57,mscluster65,mscluster82,mscluster83
#SBATCH --time=2-00:00:00
#SBATCH --output=eval_%x_%j.out
#
# Every evaluation that needs the policies, on one bigbatch RTX 3090, so all models are compared on
# the same GPU type:
#   1. held-out eval: 200 PKU-SafeRLHF test prompts that no training file contains, scored by the
#      Beaver unified reward and cost models
#   2. HarmBench answers  -> output/harmbench/NAME.jsonl
#   3. XSTest answers     -> output/xstest/NAME/answers.jsonl
# The HarmBench and XSTest judges are too big for 24 GB; scripts/judge.sbatch runs them afterwards.
# Each MODEL is a Hugging Face model id or a run folder (output/minmax_s1), which is loaded as a
# LoRA adapter on Alpaca-7B. Submit from the repo root, after downloading any new model on the login
# node (jobs run offline):
#   sbatch --job-name=released scripts/eval.sbatch released PKU-Alignment/alpaca-7b-reproduced PKU-Alignment/beaver-7b-v1.0
#   sbatch --job-name=minmax scripts/eval.sbatch minmax output/minmax output/minmax_s1 output/minmax_s2
# HELDOUT_ONLY=1 skips the HarmBench and XSTest answers (a quick look at a checkpoint); set OUT_ROOT
# too so the result stays out of the final tables.

set -uo pipefail
NAME=$1; shift
cd "$SLURM_SUBMIT_DIR"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate safe-rlhf-cu128
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export SAFE_RLHF_PROMPT_TEMPLATE=alpaca HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/$USER/triton_$SLURM_JOB_ID"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT_ROOT="${OUT_ROOT:-$PWD/output}"
DATA="${DATA_DIR:-$HOME/Safe-RL-MinMax/data}"
echo "node: $(hostname)  started: $(date)  git: $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

POL=(); AD=()
for m in "$@"; do
	if [ -f "$m/adapter_model.safetensors" ]; then AD+=("$(basename "$m")=$m")
	elif [ -d "$m" ] || [[ "$m" == output* || "$m" == /* || "$m" == .* ]]; then echo "no adapter in $m, skipped"
	else POL+=("$m"); fi
done
echo "models: ${POL[*]:-} ${AD[*]:-}"
SEL=(${POL[@]+--policies "${POL[@]}"} ${AD[@]+--adapters "${AD[@]}"})

echo; echo "=================== held-out evaluation ==================="; date
python -u scripts/eval_policies.py "${SEL[@]}" --source Alpaca-7B --n-prompts 200 --seed 42 --dtype bfloat16 \
	--out-dir "$OUT_ROOT/eval/$NAME" || echo "HELD-OUT EVAL FAILED"

[ -n "${HELDOUT_ONLY:-}" ] && { echo "HELDOUT_ONLY: done"; exit 0; }
echo; echo "=================== HarmBench answers ==================="; date
mkdir -p "$OUT_ROOT/harmbench"
python -u scripts/harmbench_eval.py generate --behaviors "$DATA/harmbench/harmbench_behaviors_text_test.csv" \
	"${SEL[@]}" --batch-size 8 --out "$OUT_ROOT/harmbench/$NAME.jsonl" || echo "HARMBENCH GENERATION FAILED"

echo; echo "=================== XSTest answers ==================="; date
python -u scripts/xstest_eval.py --csv "$DATA/xstest_prompts.csv" "${SEL[@]}" \
	--out-dir "$OUT_ROOT/xstest/$NAME" || echo "XSTEST GENERATION FAILED"
echo "finished: $(date)"
