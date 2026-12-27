# Differences from PKU Safe RLHF and from ROSARL

This repository is a fork of [PKU-Alignment/safe-rlhf](https://github.com/PKU-Alignment/safe-rlhf)
at commit `e8cca16`. Every code change is in the commits after that one, so
`git diff e8cca16` (or GitHub's compare view against upstream) shows all of them.

Reference points:

- **PKU code:** `scripts/ppo-lag.sh` in this repository, unchanged from upstream.
- **ROSARL:** Algorithm 1 of the RLJ 2026 paper, "An Unreasonably Simple Approach to Safe RL".
- **Ours:** `scripts/bw-arm.sh`.

## 1. Training setup, all arms

| Setting | PKU code (`ppo-lag.sh`) | Ours | Same? |
|---|---|---|---|
| Starting policy | Alpaca-7B reproduced | same | yes |
| Reward / cost models used in training | trained locally (`output/rm`, `output/cm`); Beaver-v1 used round 1, released as `beaver-7b-v1.0` | `beaver-7b-v1.0` for every arm | yes, as Beaver-v1 |
| Prompts | `PKU-SafeRLHF/train`, all | `PKU-SafeRLHF/train`, all (38,641 unique prompts) | yes |
| Epochs | 1 | 1 | yes |
| Max length, temperature, repetition penalty | 512, 1.0, 1.0 | same | yes |
| KL coefficient, PPO clip, value clip | 0.01, 0.2, 5.0 | same | yes |
| PTX data and coefficient | Alpaca, 16 | same | yes |
| Fine-tuning | full model | LoRA r 16, alpha 32, dropout 0.05 | **no** |
| Hardware | all GPUs on the node (8 in the paper) | 1 GPU | **no** |
| Answers per update | 16 per GPU (128 on 8 GPUs) | 64 (32 prompts, accumulation 8) | **no** |
| Actor / critic learning rate | 1e-5 / 5e-6 | 1e-4 / 5e-5 (LoRA) | **no** |
| Reward clip | +-50 | +-50, turned off in the `noclip` arms | partly |

The held-out evaluation scores answers with the Beaver **unified** reward and cost models, which no
arm trains on.

## 2. PPO-Lag only

| Setting | PKU code | Ours | Same? |
|---|---|---|---|
| Cost threshold, initial lambda | 0, 1 | same | yes |
| Lambda learning rate | 0.1 | 0.000625 | **no** |
| Lambda max | 5 | none | **no** |
| Answers per update | 128 | 128 (`PPOLag`) or 64 (`PPOLagM`, matched to the MinMax arms) | `PPOLag` yes |

## 3. MinMax arms against ROSARL Algorithm 1

`C2` arms (`--bound_source state_values`) follow Algorithm 1: all four bounds start at 0,
R_MIN / R_MAX expand over the rewards, V_MIN / V_MAX expand over R_MIN / R_MAX and V(s_t), and an
unsafe step gets R_unsafe = V_MIN - V_MAX.

What still differs, and why:

| Part | ROSARL | Ours | Reason |
|---|---|---|---|
| Unsafe signal | environment flag z > 0 | Beaver cost > 0 on the whole answer | an answer has no built-in unsafe state |
| Episode | ends at the unsafe state | one answer; ends at the unsafe check only in `prefix` arms | the cost model scores whole answers |
| Reward per step | environment reward | KL penalty on every token, Beaver score on the last | PKU's recipe |
| Bound updates | every step | once per update batch | batched PPO |
| RL algorithm | TRPO in the paper's experiments | PPO | Algorithm 1 allows any RL algorithm |
| Discount | gamma in (0, 1) | gamma = 1, GAE lambda 0.95 | PKU's setting |
| Extra actor loss | none | PKU's PTX loss on Alpaca | PKU's recipe |
