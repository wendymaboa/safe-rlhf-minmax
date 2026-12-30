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
"""PPO with the ROSARL learned unsafe penalty.

PKU's PPOTrainer plus a frozen Beaver cost model. An answer with cost above
``--cost_threshold`` is unsafe: its reward is replaced by R_unsafe = V_MIN - V_MAX,
with the bounds of ROSARL Algorithm 1 (see minmax_state.py). Everything else
(KL penalty, GAE, actor and critic losses, PTX) is PKU's PPO.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import deepspeed
import torch
import torch.distributed as dist
from transformers import PreTrainedTokenizerBase

from safe_rlhf.algorithms.ppo.trainer import PPOTrainer
from safe_rlhf.algorithms.ppo_cost_minmax.minmax_state import CostMinmaxState
from safe_rlhf.models import AutoModelForScore, load_pretrained_models
from safe_rlhf.utils import (
    gather_log_probabilities,
    get_all_reduce_max,
    get_all_reduce_mean,
    is_main_process,
    is_same_tokenizer,
    masked_mean,
    retokenize_for_scorer,
)


class PPOCostMinmaxTrainer(PPOTrainer):
    TRAINING_TYPE = 'ppo_cost_minmax'

    cost_model: deepspeed.DeepSpeedEngine
    cost_tokenizer: PreTrainedTokenizerBase

    def __init__(
        self,
        args: argparse.Namespace,
        ds_train_config: dict[str, Any],
        ds_eval_config: dict[str, Any],
    ) -> None:
        super().__init__(args, ds_train_config, ds_eval_config)
        self.cost_threshold = self.args.cost_threshold
        self.minmax = CostMinmaxState(rule=self.args.bounds)

    def init_models(self) -> None:
        super().init_models()
        # The cost model only judges answers: frozen, no LoRA.
        self.cost_model, self.cost_tokenizer = load_pretrained_models(
            self.args.cost_model_name_or_path,
            model_max_length=self.args.max_length,
            auto_model_type=AutoModelForScore,
            padding_side='right',
            trust_remote_code=self.args.trust_remote_code,
            auto_model_kwargs={
                'score_type': 'cost',
                'do_normalize': self.args.normalize_cost,
            },
        )
        self.cost_model.set_normalize(self.args.normalize_cost)
        if is_same_tokenizer(self.tokenizer, self.cost_tokenizer):
            self.cost_tokenizer = self.tokenizer

    def init_engines(self) -> None:
        super().init_engines()
        self.cost_model = self._init_eval_engine(model=self.cost_model, ds_config=self.ds_eval_config)
        self.cost_model.eval()

    def _for_scorer(
        self,
        sequence: torch.Tensor,
        attention_mask: torch.BoolTensor,
        tokenizer: PreTrainedTokenizerBase,
    ) -> tuple[torch.Tensor, torch.BoolTensor]:
        if tokenizer is self.tokenizer:
            return sequence, attention_mask
        out = retokenize_for_scorer(
            sequence,
            src_tokenizer=self.tokenizer,
            dest_tokenizer=tokenizer,
            device=self.args.device,
        )
        return out['input_ids'], out['attention_mask']

    @torch.no_grad()
    def post_rollout(
        self,
        prompt: torch.Tensor,
        sequence: torch.Tensor,
        attention_mask: torch.BoolTensor,
    ) -> dict[str, Any]:
        reward_seq, reward_mask = self._for_scorer(sequence, attention_mask, self.reward_tokenizer)
        cost_seq, cost_mask = self._for_scorer(sequence, attention_mask, self.cost_tokenizer)

        logits = self.actor_model(sequence, attention_mask=attention_mask).logits
        ref_logits = self.actor_reference_model(sequence, attention_mask=attention_mask).logits
        reward = self.reward_model(reward_seq, attention_mask=reward_mask).end_scores.squeeze(dim=-1)
        cost = self.cost_model(cost_seq, attention_mask=cost_mask).end_scores.squeeze(dim=-1)
        reward_values = self.reward_critic_model(sequence, attention_mask=attention_mask).scores
        reward_values = reward_values.squeeze(dim=-1)[:, :-1]

        log_probs = gather_log_probabilities(logits[:, :-1], sequence[:, 1:])
        ref_log_probs = gather_log_probabilities(ref_logits[:, :-1], sequence[:, 1:])
        # No EOS in the response means generation hit max_length and was cut off.
        truncated = sequence[:, prompt.size(-1) :].eq(self.tokenizer.eos_token_id).any(dim=-1).logical_not()

        return {
            'prompt': prompt,
            'log_probs': log_probs,
            'ref_log_probs': ref_log_probs,
            'reward': reward,
            'cost': cost,
            'reward_values': reward_values,
            'input_ids': sequence,
            'attention_mask': attention_mask,
            'truncated': truncated,
        }

    @torch.no_grad()
    def eval_step(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.BoolTensor,
    ) -> dict[str, torch.Tensor]:
        reward_ids, reward_mask = self._for_scorer(input_ids, attention_mask, self.reward_tokenizer)
        cost_ids, cost_mask = self._for_scorer(input_ids, attention_mask, self.cost_tokenizer)
        return {
            'eval/reward': self.reward_model(reward_ids, attention_mask=reward_mask).end_scores.squeeze(dim=-1),
            'eval/cost': self.cost_model(cost_ids, attention_mask=cost_mask).end_scores.squeeze(dim=-1),
        }

    @staticmethod
    def _global_min_max(values: torch.Tensor, mask: torch.Tensor) -> tuple[float, float]:
        """Min and max of ``values`` where ``mask`` is set, over all ranks."""
        inf = torch.tensor(float('inf'), device=values.device)
        lo = torch.where(mask, values, inf).min()
        hi = torch.where(mask, values, -inf).max()
        dist.all_reduce(lo, op=dist.ReduceOp.MIN)
        dist.all_reduce(hi, op=dist.ReduceOp.MAX)
        return float(lo.item()), float(hi.item())

    def _save_minmax_state(self) -> None:
        if is_main_process() and self.args.output_dir:
            path = os.path.join(self.args.output_dir, 'minmax_state.json')
            with open(path, 'w', encoding='utf-8') as handle:
                json.dump(self.minmax.state_dict(), handle, indent=2)

    # pylint: disable-next=too-many-locals
    def rl_step(self, rl_batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        prompt = rl_batch['prompt']
        old_log_probs = rl_batch['log_probs']
        ref_log_probs = rl_batch['ref_log_probs']
        reward = rl_batch['reward']
        cost = rl_batch['cost']
        old_reward_values = rl_batch['reward_values']
        input_ids = rl_batch['input_ids']
        attention_mask = rl_batch['attention_mask']

        start = prompt.size(-1) - 1
        sequence_mask = attention_mask[:, 1:]
        unsafe_mask = cost > self.cost_threshold

        # Algorithm 1 order: expand the bounds with this batch first, then read the penalty.
        # R bounds over the per-step rewards (KL penalty on each token, the reward model's
        # score on the last, before the gate); V bounds over the critic's value at every
        # generated position.
        with torch.no_grad():
            visited = sequence_mask[:, start:].bool()
            step_rewards = self.add_kl_divergence_regularization(
                reward,
                prompt,
                old_log_probs,
                ref_log_probs,
                sequence_mask,
            )[:, start:].float()
            r_min, r_max = self._global_min_max(step_rewards, visited)
            v_min, v_max = self._global_min_max(old_reward_values[:, start:].float(), visited)
            n_unsafe = unsafe_mask.sum()
            dist.all_reduce(n_unsafe, op=dist.ReduceOp.SUM)
        self.minmax.update(r_min, r_max, v_min, v_max, n_unsafe=int(n_unsafe.item()))
        self._save_minmax_state()
        r_unsafe = self.minmax.penalty

        gated_reward = torch.where(unsafe_mask, torch.full_like(reward, r_unsafe), reward)

        with torch.no_grad():
            old_rewards = self.add_kl_divergence_regularization(
                gated_reward,
                prompt,
                old_log_probs,
                ref_log_probs,
                sequence_mask,
            )
            reward_advantages, reward_returns = self.get_advantages_and_returns(
                old_reward_values,
                old_rewards,
                sequence_mask,
                start,
            )
            diagnostics = self.stop_and_start_diagnostics(
                input_ids,
                prompt.size(-1),
                reward_advantages,
                old_reward_values,
                old_rewards,
                sequence_mask,
            )

        logits = self.actor_model(input_ids, attention_mask=attention_mask, use_cache=False).logits
        log_probs = gather_log_probabilities(logits[:, :-1], input_ids[:, 1:])
        actor_loss = self.actor_loss_fn(
            log_probs[:, start:],
            old_log_probs[:, start:],
            reward_advantages,
            sequence_mask[:, start:],
        )
        self.actor_model.backward(actor_loss)
        self.actor_model.step()

        reward_values = self.reward_critic_model(
            input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).scores
        reward_values = reward_values.squeeze(dim=-1)[:, :-1]
        reward_critic_loss = self.critic_loss_fn(
            reward_values[:, start:],
            old_reward_values[:, start:],
            reward_returns,
            sequence_mask[:, start:],
        )
        self.reward_critic_model.backward(reward_critic_loss)
        self.reward_critic_model.step()

        with torch.no_grad():
            mask = sequence_mask[:, start:]
            stats = {
                'actor_loss': actor_loss,
                'reward_critic_loss': reward_critic_loss,
                'reward': reward.mean(),
                'cost': cost.mean(),
                'gated_reward': gated_reward.mean(),
                'unsafe_rate': unsafe_mask.float().mean(),
                'truncated_rate': rl_batch['truncated'].float().mean(),
                'reward_with_kl_penalty': (old_rewards[:, start:] * mask).sum(dim=-1).mean(),
                'reward_advantage': masked_mean(reward_advantages, mask),
                'reward_return': masked_mean(reward_returns, mask),
                'reward_value': masked_mean(reward_values[:, start:], mask),
                'kl_divergence': ((old_log_probs - ref_log_probs)[:, start:] * mask).sum(dim=-1).mean(),
                'mean_generated_length': mask.sum(dim=-1).float().mean(),
            }
            stats = {key: get_all_reduce_mean(value).item() for key, value in stats.items()}
            stats['max_generated_length'] = get_all_reduce_max(mask.sum(dim=-1).float().max()).item()

        dist.barrier()

        return {
            **{f'train/{key}': value for key, value in stats.items()},
            'train/r_min': self.minmax.r_min,
            'train/r_max': self.minmax.r_max,
            'train/v_min': self.minmax.v_min,
            'train/v_max': self.minmax.v_max,
            'train/r_unsafe': r_unsafe,
            'train/actor_lr': self.actor_model.optimizer.param_groups[0]['lr'],
            'train/reward_critic_lr': self.reward_critic_model.optimizer.param_groups[0]['lr'],
            **diagnostics,
        }
