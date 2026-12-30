"""Checks of the MinMax bounds (ROSARL Algorithm 1) and of the order of operations in the trainer.
No GPU needed."""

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

# Step 0 of the old exact-ROSARL run: r in [-6.906, 3.547], V in [-3.859, 2.719].
# V bounds take in the R bounds, so V is [-6.906, 3.547] and the penalty -10.453.
s.update(-6.906, 3.547, -3.859, 2.719, n_unsafe=3)
assert (s.v_min, s.v_max) == (-6.906, 3.547)
assert abs(s.penalty - (-10.453)) < 1e-9, s.penalty

# The bounds only widen; V follows whichever of R or V(s) is further out.
s.update(-1.0, 1.0, -1.0, 1.0)
assert (s.r_min, s.r_max, s.v_min, s.v_max) == (-6.906, 3.547, -6.906, 3.547)
s.update(-8.0, 9.0, -50.0, 4.0)
assert (s.r_min, s.r_max, s.v_min, s.v_max) == (-8.0, 9.0, -50.0, 9.0) and s.penalty == -59.0
assert s.total_steps == 3 and s.total_unsafe == 3

# A batch entirely above 0 keeps the lower bounds at 0 (they start at 0).
t = State()
t.update(1.0, 2.0, 0.5, 3.0)
assert (t.r_min, t.v_min, t.v_max) == (0.0, 0.0, 3.0)

# Save and restore.
r = State()
r.load_state_dict(s.state_dict())
assert (r.r_max, r.v_min, r.v_max, r.total_steps) == (9.0, -50.0, 9.0, 3)

# c2 rule (earlier C2noclip): the first batch sets the bounds, V from values only, penalty
# min(R_MIN, V_MIN - V_MAX). Old C2noclip seed-42 step 0: r in [-6.906, 3.547], V in [-3.859, 2.719].
c = State('c2')
c.update(-6.906, 3.547, -3.859, 2.719)
assert (c.r_min, c.v_min, c.v_max) == (-6.906, -3.859, 2.719)
assert c.penalty == -6.906  # R_MIN, since V_MIN - V_MAX = -6.578
c.update(-1.0, 1.0, -50.0, 4.0)
assert (c.v_min, c.v_max) == (-50.0, 4.0) and c.penalty == -54.0
d = State('c2')
d.update(1.0, 2.0, 0.5, 3.0)
assert (d.r_min, d.v_min) == (1.0, 0.5)  # no 0 start
e = State()
e.load_state_dict(c.state_dict())
assert e.rule == 'c2' and e.penalty == c.penalty

# The trainer expands the bounds before it reads the penalty, and reads it before using it.
body = (ROOT / 'trainer.py').read_text(encoding='utf-8')
body = body[body.index('def rl_step'):]
assert body.count('self.minmax.update(') == 1
assert body.index('self.minmax.update(') < body.index('self.minmax.penalty') < body.index('gated_reward = torch.where')

print('MinMax tests OK')
