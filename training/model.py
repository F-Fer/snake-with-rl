"""Actor-critic network: small CNN over the egocentric grid + MLP over the scalars.

Variants (both recorded in checkpoint args):
  continuous  Beta head for u in [-1, 1] plus a Bernoulli boost head instead of a
              categorical over a table (see actions.py)
  shared      False = separate encoders for actor and critic (no shared trunk)
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def layer_init(layer: nn.Module, std: float = float(np.sqrt(2)), bias: float = 0.0) -> nn.Module:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class Encoder(nn.Module):
    def __init__(self, grid_shape: tuple[int, int, int], scalar_dim: int, hidden: int):
        super().__init__()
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

    def forward(self, grid: torch.Tensor, scalars: torch.Tensor, amp: bool) -> torch.Tensor:
        # The conv trunk runs in bf16 (if enabled); the heads stay fp32 so PPO's
        # probability ratios are computed accurately.
        with torch.autocast(device_type=grid.device.type, dtype=torch.bfloat16, enabled=amp and grid.is_cuda):
            g = self.grid_fc(self.cnn(grid))
        return self.trunk(torch.cat([g.float(), self.scalar_fc(scalars)], dim=1))


class Agent(nn.Module):
    def __init__(
        self,
        grid_shape: tuple[int, int, int],
        scalar_dim: int,
        n_actions: int,
        hidden: int = 256,
        amp: bool = True,
        continuous: bool = False,
        shared: bool = True,
    ):
        super().__init__()
        self.amp, self.continuous, self.shared = amp, continuous, shared
        self.enc = Encoder(grid_shape, scalar_dim, hidden)
        self.v_enc = None if shared else Encoder(grid_shape, scalar_dim, hidden)
        # continuous: 2 Beta parameters for u + 1 boost logit
        self.pi = layer_init(nn.Linear(hidden, 3 if continuous else n_actions), std=0.01)
        self.v = layer_init(nn.Linear(hidden, 1), std=1.0)

    @property
    def scalar_fc(self) -> nn.Module:  # input layer for the scalars (its width = scalar count)
        return self.enc.scalar_fc

    def value(self, grid: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        enc = self.enc if self.shared else self.v_enc
        return self.v(enc(grid, scalars, self.amp)).squeeze(-1)

    def dist(self, h: torch.Tensor):
        out = self.pi(h)
        if not self.continuous:
            return torch.distributions.Categorical(logits=out)
        # alpha, beta >= 1 keeps the Beta unimodal; boost is an independent Bernoulli.
        ab = nn.functional.softplus(out[:, :2]) + 1.0
        return (torch.distributions.Beta(ab[:, 0], ab[:, 1]), torch.distributions.Bernoulli(logits=out[:, 2]))

    def pi_out(self, grid: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        """Raw policy-head output (logits, or Beta/Bernoulli parameters)."""
        return self.pi(self.enc(grid, scalars, self.amp))

    forward = pi_out  # for torch.func.functional_call (batched opponent pool)

    def sample(self, out: torch.Tensor, greedy: bool = False) -> torch.Tensor:
        """Actions from raw `pi_out` output (no gradients needed)."""
        if not self.continuous:
            return out.argmax(-1) if greedy else torch.distributions.Categorical(logits=out).sample()
        ab = nn.functional.softplus(out[:, :2]) + 1.0
        if greedy:
            x, b = ab[:, 0] / ab.sum(1), (out[:, 2] > 0).float()
        else:
            x = torch.distributions.Beta(ab[:, 0], ab[:, 1]).sample()
            b = torch.distributions.Bernoulli(logits=out[:, 2]).sample()
        return torch.stack([2.0 * x - 1.0, b], dim=1)

    def act(self, grid: torch.Tensor, scalars: torch.Tensor, action: torch.Tensor | None = None, greedy: bool = False):
        """Returns (action, log_prob, entropy, value). Discrete actions are indices [N];
        continuous actions are [N, 2] = (u in [-1, 1], boost in {0, 1})."""
        h = self.enc(grid, scalars, self.amp)
        v = self.v(h if self.shared else self.v_enc(grid, scalars, self.amp)).squeeze(-1)
        d = self.dist(h)
        if not self.continuous:
            if action is None:
                action = d.logits.argmax(-1) if greedy else d.sample()
            return action, d.log_prob(action), d.entropy(), v
        beta, bern = d
        if action is None:
            if greedy:
                x = beta.mean
                b = (bern.probs > 0.5).float()
            else:
                x, b = beta.sample(), bern.sample()
            action = torch.stack([2.0 * x - 1.0, b], dim=1)
        x = ((action[:, 0] + 1.0) / 2.0).clamp(1e-5, 1 - 1e-5)
        logp = beta.log_prob(x) + bern.log_prob(action[:, 1])
        ent = beta.entropy() + bern.entropy()
        return action, logp, ent, v


# Parameter names before the Encoder refactor (2026-12-20) -> current names.
_LEGACY = ("cnn.", "grid_fc.", "scalar_fc.", "trunk.")


def _upgrade(state_dict: dict) -> dict:
    return {("enc." + k if k.startswith(_LEGACY) else k): v for k, v in state_dict.items()}


def scalar_dim_of(state_dict: dict) -> int:
    """Number of scalar inputs a saved Agent expects (8 for checkpoints made before 2026-12-20)."""
    sd = _upgrade(state_dict)
    return int(sd["enc.scalar_fc.0.weight"].shape[1])


def load_weights(agent: Agent, state_dict: dict, strict: bool = True) -> None:
    """Load weights, zero-padding the scalar input layer if the checkpoint has fewer scalars.

    New scalars are appended at the end of the observation, so an old checkpoint loaded
    this way behaves exactly as before until training moves the new weights off zero.
    With strict=False, tensors whose shapes differ (e.g. a different action head) and
    missing ones are left at their fresh initialisation.
    """
    sd = _upgrade(state_dict)
    for key in [k for k in sd if k.endswith("scalar_fc.0.weight")]:
        w = sd[key]
        want = agent.scalar_fc[0].weight.shape[1]
        if w.shape[1] < want:
            pad = torch.zeros(w.shape[0], want - w.shape[1], dtype=w.dtype, device=w.device)
            sd[key] = torch.cat([w, pad], dim=1)
    if not agent.shared and not any(k.startswith("v_enc.") for k in sd):
        sd.update({"v_" + k: v for k, v in sd.items() if k.startswith("enc.")})  # critic starts as a copy
    if strict:
        agent.load_state_dict(sd)
        return
    own = agent.state_dict()
    keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    skipped = sorted(set(own) - set(keep))
    agent.load_state_dict(keep, strict=False)
    if skipped:
        print(f"load_weights: kept fresh init for {skipped}")


def build_policy(ckpt: dict, device, scalar_dim: int | None = None):
    """(agent, ActionSpace, scalar_dim) for a checkpoint dict, any version."""
    from actions import ActionSpace

    a, cfg = ckpt["args"], ckpt["env_config"]
    space = ActionSpace.from_args(a, cfg)
    sdim = scalar_dim or scalar_dim_of(ckpt["model"])
    agent = Agent(
        (7, int(cfg["grid_size"]), int(cfg["grid_size"])),
        sdim,
        space.n,
        continuous=space.kind == "continuous",
        shared=a.get("arch", "shared") == "shared",
    ).to(device)
    load_weights(agent, ckpt["model"])
    agent.eval()
    return agent, space, sdim
