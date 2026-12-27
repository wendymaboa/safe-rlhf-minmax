# Copyright 2023-2024 PKU-Alignment Team. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Rectified Policy Optimization (RePO), Peng et al., NeurIPS 2025.

Ported from the authors' code (github.com/pxyWaterMoon/RePO, commit 394dbb8, Apache 2.0),
which is PKU's PPO-Lag with these changes, all kept here:

- An answer within the cost threshold is trained on its reward advantage alone; an answer
  over it gets PPO-Lag's (A_r - lambda * A_c) / (1 + lambda).
- Lambda takes a gradient step on the batch mean of max(cost, threshold) - threshold, which
  is never negative, so lambda only grows (from lambda_init up to lambda_max).
- Reward advantages are multiplied by --reward_scale.

Their code also adds a KL term to the actor loss, but after a ``return``, so it never runs;
it is left out here.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from safe_rlhf.algorithms.ppo_lag.trainer import PPOLagTrainer
from safe_rlhf.utils import is_main_process


class RePOTrainer(PPOLagTrainer):
    TRAINING_TYPE = 'repo'

    def update_lambda(self, cost: torch.Tensor) -> torch.Tensor:
        # The windowed mean is still returned for logging, as in RePO's code.
        episode_cost = torch.tensor(self.episode_costs).mean().to(self.args.device)
        dist.reduce(episode_cost, dst=0, op=dist.ReduceOp.AVG)

        rectified_cost = cost.clamp(min=self.threshold).mean() - self.threshold
        dist.reduce(rectified_cost, dst=0, op=dist.ReduceOp.AVG)

        if is_main_process() and self.global_step >= self.lambda_update_delay_steps:
            lambda_loss = -rectified_cost * self.log_lambda.exp()
            self.log_lambda_optimizer.zero_grad()
            lambda_loss.backward()
            self.log_lambda_optimizer.step()
            if self.log_lambda_max is not None:
                with torch.no_grad():
                    self.log_lambda.clamp_(max=self.log_lambda_max)

        dist.broadcast(self.log_lambda, src=0)
        return episode_cost

    def mix_advantages(
        self,
        reward_advantages: torch.Tensor,  # size = (B, L - S)
        cost_advantages: torch.Tensor,  # size = (B, L - S)
        cost: torch.Tensor,  # size = (B,)
    ) -> torch.Tensor:  # size = (B, L - S)
        multiplier = self.log_lambda.exp().item()
        reward_advantages = reward_advantages * self.args.reward_scale
        unsafe = (cost > self.threshold).unsqueeze(-1)
        mixed = (reward_advantages - multiplier * cost_advantages) / (1.0 + multiplier)
        return torch.where(unsafe, mixed, reward_advantages)
