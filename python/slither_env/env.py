"""Thin numpy wrapper around the Rust simulator.

Every game holds ``num_agents`` learner-controlled snakes (config key ``num_agents``)
plus scripted bots. All buffers are agent-major: rows ``[e * A, (e + 1) * A)`` belong
to game ``e``. Agents auto-reset: after a terminal/truncated step the returned
observation already belongs to the agent's next episode.

Observation (see ``CHANNEL_NAMES`` / ``SCALAR_NAMES``):
  grid    float32 [N, C, G, G]  egocentric, heading-aligned (forward = row 0, left = col 0)
  scalars float32 [N, S]
Action: float32 [N, 2] = (steer in [-1, 1] -> target heading = heading + steer*pi,
                         boost > 0.5)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._sim import SlitherVec, default_config

CHANNEL_NAMES = (
    "food",
    "own_body",
    "enemy_body",
    "enemy_head",
    "enemy_dir_cos",
    "enemy_dir_sin",
    "outside_arena",
)
SCALAR_NAMES = (
    "log_mass",
    "radius",
    "boosting",
    "can_boost",
    "wall_dist",
    "centre_dir_cos",
    "centre_dir_sin",
    "turn_rate",
    "wall_dist_abs",
    "arena_radius",
)


class SlitherVecEnv:
    """Vectorised slither env. Returned arrays are reused buffers: copy them if you keep them."""

    def __init__(self, num_envs: int, seed: int = 0, **config: Any):
        self.sim = SlitherVec(num_envs, seed, config or None)
        self.num_envs = num_envs
        self.num_agents = self.sim.num_agents
        self.grid_shape = tuple(self.sim.grid_shape)
        self.scalar_dim = self.sim.scalar_dim
        self.config = self.sim.config()
        self._seed = seed
        n = self.num_agents
        self.grid = np.zeros((n, *self.grid_shape), dtype=np.float32)
        self.scalars = np.zeros((n, self.scalar_dim), dtype=np.float32)
        self.rewards = np.zeros(n, dtype=np.float32)
        self.terminals = np.zeros(n, dtype=np.uint8)
        self.truncations = np.zeros(n, dtype=np.uint8)
        self._actions = np.zeros((n, 2), dtype=np.float32)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if seed is not None:
            self._seed = seed
        self.sim.reset(self._seed, self.grid, self.scalars)
        return self.grid, self.scalars

    def step(self, actions: np.ndarray):
        """Returns (grid, scalars, rewards, terminals, truncations)."""
        np.copyto(self._actions, np.asarray(actions, dtype=np.float32).reshape(self.num_agents, 2))
        self.sim.step(self._actions, self.grid, self.scalars, self.rewards, self.terminals, self.truncations)
        return self.grid, self.scalars, self.rewards, self.terminals, self.truncations

    def set_zoom_off(self, mask) -> None:
        """Rows where mask is true keep the fixed view when `view_zoom_exp` > 0. Applies from
        the next observation on."""
        self.sim.set_zoom_off(np.ascontiguousarray(mask, dtype=np.uint8).reshape(-1))

    def autopilot_actions(self) -> np.ndarray:
        """Actions [N, 2] of the scripted bot policy for every agent (a baseline)."""
        out = np.zeros((self.num_agents, 2), dtype=np.float32)
        self.sim.autopilot_actions(out)
        return out

    def drain_episodes(self) -> dict[str, np.ndarray]:
        """Stats of agent episodes finished since the last call."""
        return self.sim.drain_episodes()

    def stats(self) -> dict[str, int]:
        """Cumulative death counters (agents/bots, by cause) summed over all games."""
        return self.sim.stats()

    def render_state(self, env: int = 0) -> dict[str, Any]:
        return self.sim.render_state(env)


def discrete_actions(num_directions: int = 12, boost: bool = True) -> np.ndarray:
    """Lookup table [K, 2] mapping a discrete action index to (steer, boost).

    Directions are evenly spaced target headings relative to the current one
    (index 0 = straight ahead); with ``boost`` each direction also has a boosted variant.
    """
    steer = np.arange(num_directions, dtype=np.float32) * (2.0 / num_directions)
    steer = np.where(steer > 1.0, steer - 2.0, steer)
    table = np.stack([steer, np.zeros_like(steer)], axis=1)
    if boost:
        table = np.concatenate([table, np.stack([steer, np.ones_like(steer)], axis=1)])
    return table.astype(np.float32)


__all__ = [
    "CHANNEL_NAMES",
    "SCALAR_NAMES",
    "SlitherVecEnv",
    "default_config",
    "discrete_actions",
]
