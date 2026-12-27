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
| Reward clip | +-50 | none | ROSARL has none; the penalty must be free to grow |
| Safety mechanism | Lagrangian on mean cost | ROSARL penalty on each unsafe answer | the method |

The held-out evaluation scores answers with the Beaver unified models, which training never sees.

## From ROSARL Algorithm 1 (RLJ 2026)

Same as ROSARL: bounds start at 0, they are updated from each batch before the penalty is read,
V_MIN / V_MAX are over V(s_t) of every visited state, and an unsafe step gets V_MIN - V_MAX.

| Part | ROSARL | Ours | Why |
|---|---|---|---|
| V bounds | also take in R_MIN / R_MAX | critic values only | folding in the raw Beaver score roughly doubled V_MAX and gave a worse policy (C2noclipA1 runs, 3 seeds: 2.7% vs 0.8% unsafe) |
| Unsafe signal | environment flag | Beaver cost > 0 on the whole answer | an answer has no built-in unsafe state |
| Episode end | at the unsafe state | end of the answer | the cost model scores whole answers |
| Reward per step | environment reward | KL penalty on each token, Beaver score on the last | PKU's recipe |
| Bound updates | every step | every batch of 8 answers | batched PPO |
| RL algorithm | TRPO in the paper's experiments | PPO | Algorithm 1 allows any |
| Discount | gamma below 1 | gamma 1, GAE lambda 0.95 | PKU's setting |
| Extra actor loss | none | PKU's PTX loss | PKU's recipe |
