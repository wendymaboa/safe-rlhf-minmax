"""state_values bounds follow ROSARL Algorithm 1 (RLJ 2026): start at 0, V bounds take in R bounds,
penalty V_MIN - V_MAX with no min against R_MIN."""
from safe_rlhf.algorithms.ppo_cost_minmax.minmax_state import CostMinmaxState as S

kw = dict(batch_r_min=0, batch_r_max=0)
s = S(bound_source='state_values')
# step-0 numbers from the Blackwell C2 run: r in [-6.906, 3.547], V in [-3.859, 2.719]
s.update(**kw, batch_step_r_min=-6.906, batch_step_r_max=3.547, batch_state_v_min=-3.859, batch_state_v_max=2.719)
print('bounds', s.v_min, s.v_max, 'penalty', s.current_penalty()[1])
assert abs(s.current_penalty()[1] + (6.906 + 3.547)) < 1e-9

a = S(bound_source='state_values')
a.update(**kw, batch_step_r_min=1, batch_step_r_max=2, batch_state_v_min=0.5, batch_state_v_max=3)
assert a.r_min == 0 and a.v_min == 0 and a.v_max == 3, (a.r_min, a.v_min, a.v_max)

# The penalty reads only the V bounds: with these hand-set values the old min(R_MIN, V_MIN - V_MAX)
# would give -50, Algorithm 1 gives -30.
b = S(bound_source='state_values')
b.r_min, b.r_max, b.v_min, b.v_max = -50.0, 1.0, -10.0, 20.0
assert b.current_penalty()[1] == -30.0
assert 'alg1_exact' not in b.state_dict()
print('alg1 bounds test OK')
