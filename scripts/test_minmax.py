"""Checks of the MinMax bounds and of the order of operations in the trainer. No GPU needed."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'safe_rlhf' / 'algorithms' / 'ppo_cost_minmax'
spec = importlib.util.spec_from_file_location('minmax_state', ROOT / 'minmax_state.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
State = module.CostMinmaxState

# Bounds start at 0, so the penalty is 0 before the first batch.
s = State()
assert s.penalty == 0.0

# Step 0 of the old C2noclip seed-42 run: V in [-3.86, 2.72] gives -6.58.
s.update(-3.86, 2.72, n_unsafe=3)
assert abs(s.penalty - (-6.58)) < 1e-9, s.penalty

# The bounds only widen.
s.update(-1.0, 1.0)
assert (s.v_min, s.v_max) == (-3.86, 2.72)
s.update(-50.0, 4.0)
assert (s.v_min, s.v_max) == (-50.0, 4.0) and s.penalty == -54.0
assert s.total_steps == 3 and s.total_unsafe == 3

# A batch entirely above 0 still keeps V_MIN at 0 (bounds start at 0).
t = State()
t.update(1.0, 5.0)
assert (t.v_min, t.v_max) == (0.0, 5.0)

# Save and restore.
r = State()
r.load_state_dict(s.state_dict())
assert (r.v_min, r.v_max, r.total_steps) == (-50.0, 4.0, 3)

# The trainer expands the bounds before it reads the penalty, and reads it before using it.
body = (ROOT / 'trainer.py').read_text(encoding='utf-8')
body = body[body.index('def rl_step'):]
assert body.count('self.minmax.update(') == 1
assert body.index('self.minmax.update(') < body.index('self.minmax.penalty') < body.index('gated_reward = torch.where')

print('MinMax tests OK')
