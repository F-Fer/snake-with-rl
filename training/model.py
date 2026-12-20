"""Actor-critic network: small CNN over the egocentric grid + MLP over the scalars."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def layer_init(layer: nn.Module, std: float = float(np.sqrt(2)), bias: float = 0.0) -> nn.Module:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class Agent(nn.Module):
    def __init__(
        self, grid_shape: tuple[int, int, int], scalar_dim: int, n_actions: int, hidden: int = 256, amp: bool = True
    ):
        super().__init__()
        self.amp = amp
        c, g, _ = grid_shape
        self.cnn = nn.Sequential(
            layer_init(nn.Conv2d(c, 32, 5, stride=2, padding=2)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 3, stride=2, padding=1)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=2, padding=1)),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, c, g, g)).shape[1]
        self.grid_fc = nn.Sequential(layer_init(nn.Linear(n_flat, hidden)), nn.ReLU())
        self.scalar_fc = nn.Sequential(layer_init(nn.Linear(scalar_dim, 64)), nn.ReLU())
        self.trunk = nn.Sequential(layer_init(nn.Linear(hidden + 64, hidden)), nn.ReLU())
        self.pi = layer_init(nn.Linear(hidden, n_actions), std=0.01)
        self.v = layer_init(nn.Linear(hidden, 1), std=1.0)

    def features(self, grid: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        # The conv trunk runs in bf16 (if enabled); the heads stay fp32 so PPO's
        # probability ratios are computed accurately.
        with torch.autocast(device_type=grid.device.type, dtype=torch.bfloat16, enabled=self.amp and grid.is_cuda):
            g = self.grid_fc(self.cnn(grid))
        h = torch.cat([g.float(), self.scalar_fc(scalars)], dim=1)
        return self.trunk(h)

    def value(self, grid: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        return self.v(self.features(grid, scalars)).squeeze(-1)

    def act(self, grid: torch.Tensor, scalars: torch.Tensor, action: torch.Tensor | None = None, greedy: bool = False):
        """Returns (action, log_prob, entropy, value)."""
        h = self.features(grid, scalars)
        logits = self.pi(h)
        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = logits.argmax(-1) if greedy else dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.v(h).squeeze(-1)


def scalar_dim_of(state_dict: dict) -> int:
    """Number of scalar inputs a saved Agent expects (8 for checkpoints made before 2026-12-20)."""
    return int(state_dict["scalar_fc.0.weight"].shape[1])


def load_weights(agent: Agent, state_dict: dict) -> None:
    """Load weights, zero-padding the scalar input layer if the checkpoint has fewer scalars.

    New scalars are appended at the end of the observation, so an old checkpoint loaded
    this way behaves exactly as before until training moves the new weights off zero.
    """
    sd = dict(state_dict)
    w = sd["scalar_fc.0.weight"]
    want = agent.scalar_fc[0].weight.shape[1]
    if w.shape[1] < want:
        pad = torch.zeros(w.shape[0], want - w.shape[1], dtype=w.dtype, device=w.device)
        sd["scalar_fc.0.weight"] = torch.cat([w, pad], dim=1)
    agent.load_state_dict(sd)
