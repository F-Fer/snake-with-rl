"""Policy action spaces and their mapping to the env's (steer, boost) actions.

The env sets target heading = heading + steer * pi, and a snake turns at most
`turn_rate(radius)` per tick toward it (0.28 rad per env step at start size with
frame_skip 2). So in `heading` mode any |steer| above ~0.09 is a full-rate turn, and the
12 discrete directions collapse to {straight, hard left, hard right}; gentle curves are
then only possible by zig-zagging.

`turn` mode instead outputs u in [-1, 1] = fraction of this step's maximum turn, using the
turn-rate scalar (obs scalar 7) to convert back to a steer value. Every action value then
has a distinct effect.

Kinds:
  discrete   index into a table of (u or steer, boost) rows
  continuous u from a Beta distribution on [-1, 1], boost from a Bernoulli
"""

from __future__ import annotations

import math

import numpy as np

TURN_LEVELS = (0.0, 0.15, -0.15, 0.35, -0.35, 0.65, -0.65, 1.0, -1.0)


class ActionSpace:
    def __init__(
        self,
        kind: str = "discrete",
        mode: str = "heading",
        n_dirs: int = 12,
        boost: bool = True,
        frame_skip: int = 2,
        base_turn_rate: float = 0.14,
    ):
        from slither_env import discrete_actions

        self.kind, self.mode, self.boost = kind, mode, boost
        self.step_turn = frame_skip * base_turn_rate  # max heading change per step at start size
        if kind == "discrete":
            if mode == "heading":
                self.table = discrete_actions(n_dirs, boost=boost)
            else:
                u = np.array(TURN_LEVELS, np.float32)
                rows = [np.stack([u, np.zeros_like(u)], 1)]
                if boost:
                    rows.append(np.stack([u, np.ones_like(u)], 1))
                self.table = np.concatenate(rows).astype(np.float32)
            self.n = len(self.table)
        else:
            self.table = None
            self.n = 2

    @classmethod
    def from_args(cls, a: dict, env_config: dict | None = None) -> "ActionSpace":
        cfg = env_config or {}
        return cls(
            kind=a.get("action_kind", "discrete"),
            mode=a.get("action_mode", "heading"),
            n_dirs=a.get("n_dirs", 12),
            boost=not a.get("no_boost", False),
            frame_skip=int(cfg.get("frame_skip", 2)),
            base_turn_rate=float(cfg.get("base_turn_rate", 0.14)),
        )

    def to_env(self, a: np.ndarray, scal: np.ndarray) -> np.ndarray:
        """Policy output (indices [N] or continuous [N, 2]) -> env actions [N, 2]."""
        out = self.table[a] if self.kind == "discrete" else np.asarray(a, np.float32).copy()
        if self.kind == "continuous" and not self.boost:
            out[:, 1] = 0.0
        if self.mode == "turn":
            # scalar 7 = turn_rate(radius) / base_turn_rate
            out = out.copy() if self.kind == "discrete" else out
            out[:, 0] = out[:, 0] * self.step_turn * scal[:, 7] / math.pi
        return out
