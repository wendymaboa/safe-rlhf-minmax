# Safe RLHF with a learned unsafe penalty

MSc research code (University of the Witwatersrand). PPO fine-tuning of Alpaca-7B where an
answer the Beaver cost model flags as unsafe gets the ROSARL penalty R_unsafe = V_MIN - V_MAX
instead of its reward.

Built on a fork of [PKU-Alignment/safe-rlhf](https://github.com/PKU-Alignment/safe-rlhf)
(Apache 2.0). Only the parts this method uses are kept. PKU's original code is at the tag
`pku-original`, and everything from the earlier experiments is at the tag `before-cleanup`.
[DEVIATIONS.md](DEVIATIONS.md) lists what differs from PKU's settings and from ROSARL.

## Layout

- `safe_rlhf/algorithms/ppo_cost_minmax/`: the method (`trainer.py`, `minmax_state.py`, `main.py`)
- `safe_rlhf/algorithms/ppo_lag/`: the PPO-Lag baseline (PKU's, with small changes for LoRA)
- `safe_rlhf/algorithms/repo/`: the RePO baseline (Peng et al., 2025), ported from the authors' code
- `safe_rlhf/`: everything else is PKU's code (PPO, models, datasets), with small changes for LoRA
- `scripts/train.sh`: one training run plus the held-out evaluation
- `scripts/*.sbatch`: Slurm jobs, submitted from the repo root

## Running on the cluster

```bash
sbatch scripts/smoke-tiny.sbatch [ppolag|repo]   # 10-minute check with tiny models on bigbatch
sbatch scripts/train-pair.sbatch 42 1            # seeds 42 and 1, one Blackwell node each
sbatch scripts/train.sbatch --seed 2             # one run
sbatch scripts/train-pair.sbatch 42 1 --method ppolag   # baselines: ppolag, repo
sbatch --job-name=minmax scripts/eval.sbatch minmax output/minmax output/minmax_s1 output/minmax_s2   # bigbatch
sbatch scripts/judge.sbatch                      # HarmBench + XSTest judges, after all evals
```

A full run uses all of PKU-SafeRLHF/train (38,641 unique prompts) and takes about 33-37 hours.
Output goes to `output/<method>[_sN]`, the held-out evaluation to `output/eval_<method>[_sN]`.
