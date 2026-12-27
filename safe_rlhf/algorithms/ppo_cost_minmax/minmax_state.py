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
"""Running bounds for the ROSARL unsafe penalty (Algorithm 1, RLJ 2026).

All four bounds start at 0. R_MIN / R_MAX expand over the per-step rewards (the KL penalty
on each token, plus the reward model's score on the last one, before any penalty replaces
it). V_MIN / V_MAX expand over R_MIN / R_MAX and the critic's V(s_t) at every visited state.
An unsafe answer gets R_unsafe = V_MIN - V_MAX. The trainer updates the bounds from each
batch before it reads the penalty, as Algorithm 1 does.
"""

from __future__ import annotations

from typing import Any


class CostMinmaxState:
    """Track R_MIN / R_MAX / V_MIN / V_MAX and give R_unsafe = V_MIN - V_MAX."""

    def __init__(self) -> None:
        self.r_min = 0.0
        self.r_max = 0.0
        self.v_min = 0.0
        self.v_max = 0.0
        self.total_steps = 0
        self.total_unsafe = 0

    @property
    def penalty(self) -> float:
        return self.v_min - self.v_max

    def update(self, r_min: float, r_max: float, v_min: float, v_max: float, n_unsafe: int = 0) -> None:
        """Expand the bounds with one batch's extrema. Call before reading the penalty."""
        self.r_min = min(self.r_min, r_min)
        self.r_max = max(self.r_max, r_max)
        self.v_min = min(self.v_min, self.r_min, v_min)
        self.v_max = max(self.v_max, self.r_max, v_max)
        self.total_steps += 1
        self.total_unsafe += n_unsafe

    def state_dict(self) -> dict[str, Any]:
        return {
            'r_min': self.r_min,
            'r_max': self.r_max,
            'v_min': self.v_min,
            'v_max': self.v_max,
            'penalty': self.penalty,
            'total_steps': self.total_steps,
            'total_unsafe': self.total_unsafe,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for key in ('r_min', 'r_max', 'v_min', 'v_max'):
            setattr(self, key, float(state[key]))
        self.total_steps = int(state['total_steps'])
        self.total_unsafe = int(state['total_unsafe'])
