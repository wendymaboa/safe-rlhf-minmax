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
"""Running bounds for the ROSARL unsafe penalty.

R_MIN / R_MAX track the per-step rewards (the KL penalty on each token, plus the reward model's
score on the last one, before any penalty replaces it); V_MIN / V_MAX track the critic's V(s_t)
at every visited state. The trainer updates the bounds from each batch before it reads the
penalty, as Algorithm 1 does. Two rules:

``alg1`` (default), Algorithm 1 of the RLJ 2026 paper: all four bounds start at 0, V_MIN / V_MAX
also take in R_MIN / R_MAX, and R_unsafe = V_MIN - V_MAX.

``c2``, the earlier C2noclip runs: the first batch sets the bounds, V_MIN / V_MAX come from the
critic's values only, and R_unsafe = min(R_MIN, V_MIN - V_MAX) (the min is from the 2023 preprint).
"""

from __future__ import annotations

from typing import Any

RULES = ('alg1', 'c2')


class CostMinmaxState:
    """Track R_MIN / R_MAX / V_MIN / V_MAX and give the unsafe penalty."""

    def __init__(self, rule: str = 'alg1') -> None:
        if rule not in RULES:
            raise ValueError(f'rule must be one of {RULES}, got {rule!r}')
        self.rule = rule
        self.r_min = 0.0
        self.r_max = 0.0
        self.v_min = 0.0
        self.v_max = 0.0
        self.total_steps = 0
        self.total_unsafe = 0

    @property
    def penalty(self) -> float:
        if self.rule == 'c2':
            return min(self.r_min, self.v_min - self.v_max)
        return self.v_min - self.v_max

    def update(self, r_min: float, r_max: float, v_min: float, v_max: float, n_unsafe: int = 0) -> None:
        """Expand the bounds with one batch's extrema. Call before reading the penalty."""
        if self.rule == 'c2':
            if self.total_steps == 0:
                self.r_min, self.r_max, self.v_min, self.v_max = r_min, r_max, v_min, v_max
            else:
                self.r_min = min(self.r_min, r_min)
                self.r_max = max(self.r_max, r_max)
                self.v_min = min(self.v_min, v_min)
                self.v_max = max(self.v_max, v_max)
        else:
            self.r_min = min(self.r_min, r_min)
            self.r_max = max(self.r_max, r_max)
            self.v_min = min(self.v_min, self.r_min, v_min)
            self.v_max = max(self.v_max, self.r_max, v_max)
        self.total_steps += 1
        self.total_unsafe += n_unsafe

    def state_dict(self) -> dict[str, Any]:
        return {
            'rule': self.rule,
            'r_min': self.r_min,
            'r_max': self.r_max,
            'v_min': self.v_min,
            'v_max': self.v_max,
            'penalty': self.penalty,
            'total_steps': self.total_steps,
            'total_unsafe': self.total_unsafe,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.rule = state.get('rule', 'alg1')
        for key in ('r_min', 'r_max', 'v_min', 'v_max'):
            setattr(self, key, float(state[key]))
        self.total_steps = int(state['total_steps'])
        self.total_unsafe = int(state['total_unsafe'])
