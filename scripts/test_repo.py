"""The RePO advantage rule here matches the formula in the authors' code. No GPU needed."""

from types import SimpleNamespace

import torch

from safe_rlhf.algorithms.repo.trainer import RePOTrainer

torch.manual_seed(0)
B, L, lam, scale, threshold = 6, 5, 2.5, 0.1, 0.0
reward_adv, cost_adv = torch.randn(B, L), torch.randn(B, L)
cost = torch.tensor([-3.0, 0.0, 0.5, 4.0, -0.1, 2.0])

fake = SimpleNamespace(log_lambda=torch.tensor(lam).log(), args=SimpleNamespace(reward_scale=scale), threshold=threshold)
ours = RePOTrainer.mix_advantages(fake, reward_adv, cost_adv, cost)

# Authors' code (safe_rlhf/algorithms/repo/trainer.py, actor_loss_fn), with reward_adv already scaled.
r = reward_adv * scale
unsafe_tag = (cost > threshold).float().unsqueeze(1).repeat(1, L)
safe_tag = (cost <= threshold).float().unsqueeze(1).repeat(1, L)
theirs = (r - lam * (cost_adv * unsafe_tag - r * safe_tag)) / (1 + lam)

assert torch.allclose(ours, theirs, atol=1e-6), (ours - theirs).abs().max()
assert torch.allclose(ours[1], r[1], atol=1e-6)  # cost exactly at the threshold counts as safe
print('RePO advantage test OK')
