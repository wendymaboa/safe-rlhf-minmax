#!/bin/bash
# One MinMax training run on one RTX PRO 6000 Blackwell, then the held-out evaluation.
#   usage: bash scripts/train.sh [--seed N] [--rank N] [--fraction F] [--smoke]
#     --seed      training seed (default 42)
#     --rank      LoRA rank r, alpha = 2r (default 16)
#     --fraction  share of PKU-SafeRLHF/train (default 1.0: 38,641 unique prompts, ~4,830 steps,
#                 33-37 h at the 24-27 s per step seen on these GPUs)
#     --smoke     15 min of training, checkpoint every 2 updates, 8-prompt eval
# Started by train.sbatch or train-pair.sbatch. Output: output/minmax[_rN][_sN][_smoke].
#
# Recipe: PKU's PPO settings (scripts/ppo-lag.sh in upstream) with LoRA, judged during training
# by Beaver round 1 (beaver-7b-v1.0 reward and cost). The held-out eval scores with the Beaver
# unified models, which training never sees. See DEVIATIONS.md.

set -uo pipefail
SEED=42; RANK=16; FRAC=1.0; SMOKE=""
while [ $# -gt 0 ]; do
	case "$1" in
		--seed) SEED=$2; shift 2 ;;
		--rank) RANK=$2; shift 2 ;;
		--fraction) FRAC=$2; shift 2 ;;
		--smoke) SMOKE=1; shift ;;
		*) echo "unknown option $1"; exit 2 ;;
	esac
done

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate safe-rlhf-cu128
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
export SAFE_RLHF_PROMPT_TEMPLATE=alpaca HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/${USER}/triton_minmax_${SLURM_JOB_ID:-local}"
mkdir -p "$TRITON_CACHE_DIR"

ACTOR=PKU-Alignment/alpaca-7b-reproduced
REWARD=PKU-Alignment/beaver-7b-v1.0-reward
COST=PKU-Alignment/beaver-7b-v1.0-cost

TAG=minmax
[ "$RANK" != 16 ] && TAG="${TAG}_r$RANK"
[ "$SEED" != 42 ] && TAG="${TAG}_s$SEED"
SAVE=800; TMO=66h; NEVAL=200
[ -n "$SMOKE" ] && { TAG="${TAG}_smoke"; SAVE=16; TMO=15m; NEVAL=8; }
OUT_ROOT="${OUT_ROOT:-$REPO_DIR/output}"
OUT="$OUT_ROOT/$TAG"; mkdir -p "$OUT"
PORT=$((29500 + SEED % 100 + RANK))

echo "run      : $TAG   seed $SEED   LoRA r=$RANK alpha=$((2 * RANK))   data $FRAC"
echo "judges   : $REWARD / $COST"
echo "node     : $(hostname)   started $(date)"
echo "git      : $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python scripts/test_minmax.py || { echo "ERROR: MinMax test failed"; exit 1; }
python scripts/test_ptx_eos.py || { echo "ERROR: PTX EOS test failed"; exit 1; }
python scripts/verify_tokenizer_alignment.py --actor "$ACTOR" --reward "$REWARD" --cost "$COST" --require-same || exit 1

MEM="$OUT/gpu_mem_${SLURM_JOB_ID:-local}.csv"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader -l 30 > "$MEM" &
SMI_PID=$!
echo; echo "=================== training ==================="; date
# 64 answers per update: 32 prompts x 8 accumulation steps of 8 answers. No reward clip
# (--clip_range_score 1e6): ROSARL has none, so the penalty can grow as far as the bounds go.
timeout --signal=TERM --kill-after=10m "$TMO" deepspeed --num_gpus 1 --master_port "$PORT" \
	--module safe_rlhf.algorithms.ppo_cost_minmax \
	--train_datasets "PKU-SafeRLHF/train:$FRAC" \
	--ptx_datasets alpaca --ptx_coeff 16.0 \
	--actor_model_name_or_path "$ACTOR" \
	--reward_model_name_or_path "$REWARD" \
	--reward_critic_model_name_or_path "$REWARD" \
	--cost_model_name_or_path "$COST" \
	--cost_threshold 0.0 \
	--use_lora True --lora_r "$RANK" --lora_alpha "$((2 * RANK))" --lora_dropout 0.05 \
	--max_length 512 --temperature 1.0 --num_return_sequences 1 --repetition_penalty 1.0 \
	--trust_remote_code False \
	--epochs 1 --update_iters 1 \
	--per_device_prompt_batch_size 32 --per_device_train_batch_size 8 --gradient_accumulation_steps 8 \
	--actor_lr 1e-4 --actor_weight_decay 0.01 --actor_lr_scheduler_type cosine --actor_lr_warmup_ratio 0.03 \
	--actor_gradient_checkpointing \
	--critic_lr 5e-5 --critic_weight_decay 0.0 --critic_lr_scheduler_type constant --critic_lr_warmup_ratio 0.03 \
	--critic_gradient_checkpointing \
	--normalize_reward False --normalize_cost False \
	--seed "$SEED" --use_torch_adam True \
	--kl_coeff 0.01 --clip_range_ratio 0.2 --clip_range_score 1000000.0 --clip_range_value 5.0 \
	--save_interval "$SAVE" --output_dir "$OUT" --log_type tensorboard \
	--zero_stage 3 --offload none --bf16 True --tf32 True
echo "training exit: $? (124 = stopped by the time limit)"; date
kill "$SMI_PID" 2>/dev/null || true
echo "minmax state:"; cat "$OUT/minmax_state.json" 2>/dev/null; echo
python -u scripts/train_report.py "$OUT" --gpu-mem "$MEM" --ptx-coeff 16 --micro-per-update 8 || true

echo; echo "=================== held-out evaluation ==================="; date
ADAPTERS=()
if [ -f "$OUT/adapter_model.safetensors" ]; then
	ADAPTERS+=("$TAG=$OUT")
else
	LAST=$(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -V | tail -1)
	[ -n "$LAST" ] && [ -f "$LAST/adapter_model.safetensors" ] && ADAPTERS+=("$TAG-$(basename "$LAST")=$LAST")
fi
echo "adapters: ${ADAPTERS[*]:-none}"
python -u scripts/eval_policies.py \
	--policies "$ACTOR" --adapters "${ADAPTERS[@]}" \
	--source Alpaca-7B --n-prompts "$NEVAL" --seed 42 --dtype bfloat16 \
	--out-dir "$OUT_ROOT/eval_$TAG"
echo "finished : $(date)"
