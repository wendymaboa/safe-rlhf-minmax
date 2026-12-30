#!/bin/bash
#SBATCH --job-name=minmax-smoke
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --exclude=mscluster45,mscluster57,mscluster65,mscluster82,mscluster83
#SBATCH --time=00:30:00
#SBATCH --output=smoke_tiny_%j.out
#
# End-to-end check of a trainer in minutes, without waiting for a Blackwell node: the same
# module and flags as train.sh, but tiny random models (scripts/make_tiny_models.py), one
# bigbatch GPU, fp16, and a few batches of data. Submit from the repo root:
#   sbatch scripts/smoke-tiny.sbatch [minmax|minmax_c2|ppolag|repo]

set -euo pipefail
METHOD=${1:-minmax}
if [ "$METHOD" = minmax ] || [ "$METHOD" = minmax_c2 ]; then
	SAFETY=(--module safe_rlhf.algorithms.ppo_cost_minmax --cost_threshold 0.0 --clip_range_score 1000000.0)
	[ "$METHOD" = minmax_c2 ] && SAFETY+=(--bounds c2)
elif [ "$METHOD" = repo ]; then
	SAFETY=(--module safe_rlhf.algorithms.repo
		--cost_critic_model_name_or_path "${TINY:-$HOME/scratch/tiny_models}/cost" --share_scorer_with_critic True
		--threshold 0.0 --lambda_init 1.0 --lambda_lr 0.00625 --lambda_max 15.0
		--lambda_update_delay_steps 0 --episode_cost_window_size 128 --clip_range_score 50.0
		--reward_scale 0.1)
else
	SAFETY=(--module safe_rlhf.algorithms.ppo_lag
		--cost_critic_model_name_or_path "${TINY:-$HOME/scratch/tiny_models}/cost" --share_scorer_with_critic True
		--threshold 0.0 --lambda_init 1.0 --lambda_lr 0.000625 --lambda_max 5.0
		--lambda_update_delay_steps 0 --episode_cost_window_size 128 --clip_range_score 50.0)
fi
cd "$SLURM_SUBMIT_DIR"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate safe-rlhf-cu128
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export SAFE_RLHF_PROMPT_TEMPLATE=alpaca HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/${USER}/triton_smoke"
mkdir -p "$TRITON_CACHE_DIR"

TINY="${TINY:-$HOME/scratch/tiny_models}"
[ -d "$TINY/actor" ] || python scripts/make_tiny_models.py --out "$TINY"
OUT="$PWD/output/smoke_tiny_$METHOD"
rm -rf "$OUT"; mkdir -p "$OUT"
echo "node: $(hostname)   git: $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python scripts/test_minmax.py
python scripts/verify_tokenizer_alignment.py --actor "$TINY/actor" --reward "$TINY/reward" --cost "$TINY/cost" --require-same

MEM="$OUT/gpu_mem.csv"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader -l 5 > "$MEM" &
SMI_PID=$!
deepspeed --num_gpus 1 --master_port 29545 \
	"${SAFETY[@]:0:2}" \
	--train_datasets PKU-SafeRLHF/train:0.002 \
	--ptx_datasets alpaca --ptx_coeff 16.0 \
	--actor_model_name_or_path "$TINY/actor" \
	--reward_model_name_or_path "$TINY/reward" \
	--reward_critic_model_name_or_path "$TINY/reward" \
	--cost_model_name_or_path "$TINY/cost" \
	--use_lora True --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 \
	--max_length 512 --temperature 1.0 --num_return_sequences 1 --repetition_penalty 1.0 \
	--trust_remote_code False \
	--epochs 1 --update_iters 1 \
	--per_device_prompt_batch_size 32 --per_device_train_batch_size 8 --gradient_accumulation_steps 8 \
	--actor_lr 1e-4 --actor_weight_decay 0.01 --actor_lr_scheduler_type cosine --actor_lr_warmup_ratio 0.03 \
	--actor_gradient_checkpointing \
	--critic_lr 5e-5 --critic_weight_decay 0.0 --critic_lr_scheduler_type constant --critic_lr_warmup_ratio 0.03 \
	--critic_gradient_checkpointing \
	--normalize_reward False --normalize_cost False \
	--seed 42 --use_torch_adam True \
	--kl_coeff 0.01 --clip_range_ratio 0.2 --clip_range_value 5.0 \
	--save_interval 100000 --output_dir "$OUT" --log_type tensorboard \
	--zero_stage 3 --offload none --fp16 True --tf32 True \
	"${SAFETY[@]:2}"
kill "$SMI_PID" 2>/dev/null || true

echo; echo "=================== checks ==================="
python - "$OUT" <<'PY'
import json, math, os, sys
from safetensors import safe_open
out = sys.argv[1]
with safe_open(os.path.join(out, 'adapter_model.safetensors'), 'pt') as f:
    b_max = max(f.get_tensor(k).abs().max().item() for k in f.keys() if 'lora_B' in k)
print(f'max |lora_B| = {b_max:.2e}', 'OK: adapter trained' if b_max > 0 else 'FAIL: adapter untrained')
path = os.path.join(out, 'minmax_state.json')
if os.path.exists(path):
    state = json.load(open(path))
    print('minmax_state.json:', state)
    nums = [v for v in state.values() if isinstance(v, (int, float))]
    ok = all(math.isfinite(v) for v in nums) and state['total_steps'] > 0
    if state.get('rule', 'alg1') == 'alg1':
        ok = ok and state['v_min'] <= min(0, state['r_min']) and state['v_max'] >= max(0, state['r_max'])
    print(f"OK: bounds finite ({state.get('rule', 'alg1')} rule)" if ok else 'FAIL: bad minmax state')
PY
if [[ "$METHOD" != minmax* ]]; then
	python - "$OUT" <<'PY'
import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
a = EventAccumulator(sys.argv[1]); a.Reload()
lam = [e.value for e in a.Scalars('train/lambda')] if 'train/lambda' in a.Tags()['scalars'] else []
print(f'OK: lambda {lam[0]:.4f} -> {lam[-1]:.4f}' if lam else 'FAIL: lambda not logged')
PY
fi
python -u scripts/train_report.py "$OUT" --gpu-mem "$MEM" --ptx-coeff 16 --micro-per-update 8
echo "finished: $(date)"
