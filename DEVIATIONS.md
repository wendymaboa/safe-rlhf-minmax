# Differences from PKU Safe RLHF and from ROSARL

PKU's original code is at the tag `pku-original` (upstream commit `e8cca16`), so
`git diff pku-original` shows every change. The settings below are in `scripts/train.sh`.

## From PKU's PPO settings (`scripts/ppo-lag.sh` upstream)

Same as PKU: Alpaca-7B reproduced as the starting policy, all of `PKU-SafeRLHF/train` for one
epoch, max length 512, temperature 1.0, repetition penalty 1.0, KL coefficient 0.01, PPO clip 0.2,
value clip 5.0, PTX on Alpaca with coefficient 16. Reward and cost models are Beaver round 1
(`beaver-7b-v1.0`), as in Beaver-v1.

| Setting | PKU | Ours | Why |
|---|---|---|---|
| Fine-tuning | full model | LoRA r 16, alpha 32 | fits one GPU |
| GPUs | all on the node (8 in the paper) | 1 | cluster limit |
| Answers per update | 16 per GPU (128 on 8 GPUs) | 64 (32 prompts x 8 accumulation) | the size all our MinMax results come from; the learning rate was tuned for it. Same run time as 128, twice as many updates |
| Actor / critic learning rate | 1e-5 / 5e-6 | 1e-4 / 5e-5 | LoRA needs a larger step |
| Reward clip | +-50 | MinMax: none. PPO-Lag: +-50 | ROSARL has none; the penalty must be free to grow |

Dataset version: PKU-SafeRLHF at Hugging Face revision `9421ffa` (the 2024 release, 73,907 train rows over
three source splits; Safe RLHF's paper used an earlier release). The evaluation pins this revision in
`scripts/eval_policies.py`. Training does not pin it in code: jobs run offline and load the cached copy,
which on the cluster is only this revision (checked 27 December 2026).

The held-out evaluation uses 200 PKU-SafeRLHF test prompts that appear in no training file (PKU-SafeRLHF
repeats prompts across its three source splits, so most test prompts are also training prompts) and
scores answers with the Beaver unified models, which training never sees.

## PPO-Lag baseline

Trained with every setting above, so it differs from MinMax only in the safety mechanism.
Same as PKU: cost threshold 0, initial lambda 1, lambda capped at 5, cost window 128 answers.

| Setting | PKU | Ours | Why |
|---|---|---|---|
| Lambda learning rate | 0.1 in the script, 0.01 in the paper | 0.000625 | the paper's 0.01 / 16: lambda updates every 8 answers here, every 128 in PKU's 8-GPU runs, so the change per answer matches the paper |

## RePO baseline

Rectified Policy Optimization (Peng et al., NeurIPS 2025), ported from the authors' code
(github.com/pxyWaterMoon/RePO, commit 394dbb8) as a subclass of our PPO-Lag. Their paper uses the
same base model and Beaver v1.0 judges as we do. It is trained with every shared setting above,
so it differs from MinMax and PPO-Lag only in the safety mechanism. Kept from RePO: safe answers
use the reward advantage alone, lambda steps on the batch's rectified cost and so only grows,
lambda capped at 15, reward advantages x 0.1. `scripts/test_repo.py` checks the advantage rule
against the formula in their code.

| Setting | RePO's script | Ours | Why |
|---|---|---|---|
| Lambda learning rate | 0.1 | 0.00625 | their 0.1 / 16, same reason as PPO-Lag |
| Temperature, repetition penalty | 1.2, 1.5 | 1.0, 1.0 | shared settings (PKU's) |
| KL coefficient, PPO clip, PTX coefficient | 0.05, 0.1, 8 | 0.01, 0.2, 16 | shared settings (PKU's) |
| Actor / critic learning rate | 5e-6 / 5e-6 | 1e-4 / 5e-5 | shared settings (LoRA) |
| Extra KL term in the actor loss | in their code, after a `return` | left out | it never runs in their code |

## From ROSARL Algorithm 1 (RLJ 2026)

Same as ROSARL: all four bounds start at 0 and are updated from each batch before the penalty is
read; R_MIN / R_MAX are over the per-step rewards, V_MIN / V_MAX over R_MIN / R_MAX and V(s_t) of
every visited state, and an unsafe step gets V_MIN - V_MAX.

A variant, `--method minmax_c2`, keeps the bounds rule of the earlier C2noclip runs, so it differs
from Algorithm 1 in three ways: the first batch sets the bounds (no start at 0), V_MIN / V_MAX
come from the critic's values only (R_MIN / R_MAX not folded in), and the penalty is
min(R_MIN, V_MIN - V_MAX) as in the 2023 preprint. It is there because the exact rule gave shorter,
less helpful answers in the earlier runs (C2noclipA1).

| Part | ROSARL | Ours | Why |
|---|---|---|---|
| Unsafe signal | environment flag | Beaver cost > 0 on the whole answer | an answer has no built-in unsafe state |
| Episode end | at the unsafe state | end of the answer | the cost model scores whole answers |
| Reward per step | environment reward | KL penalty on each token, Beaver score on the last | PKU's recipe |
| Bound updates | every step | every batch of 8 answers | batched PPO |
| RL algorithm | TRPO in the paper's experiments | PPO | Algorithm 1 allows any |
| Discount | gamma below 1 | gamma 1, GAE lambda 0.95 | PKU's setting |
| Extra actor loss | none | PKU's PTX loss | PKU's recipe |
