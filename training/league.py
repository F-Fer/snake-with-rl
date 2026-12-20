"""Opponent pool for league-style training.

Every opponent row (a snake slot driven by a frozen policy) is assigned a pool member,
and is re-assigned when that snake's episode ends. Members are checkpoints, the scripted
`autopilot`, and snapshots of the learner added during training.

Sampling: with probability `self_frac` the newest learner snapshot; otherwise a mix of
uniform and PFSP over the remaining members. PFSP weight = share**pfsp_power, where share
is an EMA of member max mass / (member max mass + learner max mass in the same world group),
so members that currently out-grow the learner are picked more often.
"""

from __future__ import annotations

import copy
import glob
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Member:
    name: str
    kind: str  # "autopilot" | "net"
    agent: torch.nn.Module | None = None
    table: np.ndarray | None = None
    sdim: int = 0
    share: float = 0.5  # EMA mass share vs the learner (prior 0.5)
    episodes: int = 0
    is_snapshot: bool = False


def expand_specs(specs: list[str]) -> list[str]:
    out = []
    for s in specs:
        for part in s.split(","):
            part = part.strip()
            if not part:
                continue
            hits = sorted(glob.glob(part)) if any(c in part for c in "*?[") else [part]
            out.extend(hits)
    return out


def load_member(spec: str, device) -> Member:
    if spec == "autopilot":
        return Member("autopilot", "autopilot")
    from model import Agent, scalar_dim_of
    from slither_env import discrete_actions

    ckpt = torch.load(spec, map_location=device, weights_only=False)
    a, cfg = ckpt["args"], ckpt["env_config"]
    table = discrete_actions(a["n_dirs"], boost=not a["no_boost"])
    sdim = scalar_dim_of(ckpt["model"])
    agent = Agent((7, int(cfg["grid_size"]), int(cfg["grid_size"])), sdim, len(table)).to(device)
    agent.load_state_dict(ckpt["model"])
    agent.eval()
    name = spec.removeprefix("models/").removesuffix(".pt")
    return Member(name, "net", agent, table, sdim)


class OpponentPool:
    def __init__(
        self,
        specs: list[str],
        n_rows: int,
        row_group: np.ndarray,
        num_groups: int,
        device,
        self_frac: float = 0.2,
        pfsp_frac: float = 0.5,
        pfsp_power: float = 2.0,
        ema: float = 0.02,
        seed: int = 0,
    ):
        self.device = device
        self.members = [load_member(s, device) for s in expand_specs(specs)]
        self.n_rows, self.row_group = n_rows, row_group
        self.self_frac, self.pfsp_frac, self.pfsp_power, self.ema = self_frac, pfsp_frac, pfsp_power, ema
        self.rng = np.random.default_rng(seed)
        self.learner_mass = np.full(num_groups, np.nan)  # EMA learner max mass per group
        self.assign = np.zeros(n_rows, dtype=int)
        if n_rows and not self.members:
            raise SystemExit("opponent rows exist but the pool is empty: pass --pool")
        if n_rows:
            self.assign[:] = self.sample(n_rows)

    # ---- membership
    def add_snapshot(self, agent: torch.nn.Module, table: np.ndarray, name: str) -> None:
        snap = copy.deepcopy(agent).eval()
        for p in snap.parameters():
            p.requires_grad_(False)
        sdim = snap.scalar_fc[0].weight.shape[1]
        # Start at the newest snapshot's share, else 0.5: it plays about as well as the learner.
        self.members.append(Member(name, "net", snap, table, sdim, share=0.5, is_snapshot=True))

    def latest_snapshot(self) -> int | None:
        for i in range(len(self.members) - 1, -1, -1):
            if self.members[i].is_snapshot:
                return i
        return None

    def probs(self) -> np.ndarray:
        m = len(self.members)
        latest = self.latest_snapshot()
        others = [i for i in range(m) if i != latest]
        p = np.zeros(m)
        rest = 1.0
        if latest is not None:
            p[latest] = self.self_frac if others else 1.0
            rest = 1.0 - p[latest]
        if others:
            share = np.array([self.members[i].share for i in others])
            w = np.maximum(share, 1e-3) ** self.pfsp_power
            mix = (1 - self.pfsp_frac) / len(others) + self.pfsp_frac * w / w.sum()
            p[others] = rest * mix
        return p / p.sum()

    def sample(self, k: int) -> np.ndarray:
        return self.rng.choice(len(self.members), size=k, p=self.probs())

    # ---- acting
    @torch.no_grad()
    def act(self, world, grid: np.ndarray, scal: np.ndarray) -> np.ndarray:
        out = np.zeros((self.n_rows, 2), np.float32)
        if self.n_rows == 0:
            return out
        used = np.unique(self.assign)
        if any(self.members[i].kind == "autopilot" for i in used):
            auto = world.autopilot_opponents()
        gt = st = None
        for i in used:
            mem = self.members[i]
            rows = np.where(self.assign == i)[0]
            if mem.kind == "autopilot":
                out[rows] = auto[rows]
                continue
            if gt is None:
                gt = torch.from_numpy(grid).to(self.device, non_blocking=True)
                st = torch.from_numpy(scal).to(self.device, non_blocking=True)
            r = torch.from_numpy(rows).to(self.device)
            a, *_ = mem.agent.act(gt[r], st[r, : mem.sdim])
            out[rows] = mem.table[a.cpu().numpy()]
        return out

    # ---- bookkeeping
    def record_learner(self, episodes: list[dict]) -> None:
        for e in episodes:
            g = e["group"]
            old = self.learner_mass[g]
            self.learner_mass[g] = e["max_mass"] if np.isnan(old) else (1 - self.ema) * old + self.ema * e["max_mass"]

    def record_opponents(self, episodes: list[dict]) -> None:
        """Update member stats from finished opponent episodes and re-assign those rows."""
        if not episodes:
            return
        rows = []
        for e in episodes:
            row = e["row"]
            mem = self.members[self.assign[row]]
            lm = self.learner_mass[e["group"]]
            if not np.isnan(lm):
                share = e["max_mass"] / (e["max_mass"] + lm)
                rate = max(self.ema, 1.0 / (mem.episodes + 1))  # fast start, then EMA
                mem.share = (1 - rate) * mem.share + rate * share
            mem.episodes += 1
            rows.append(row)
        rows = np.array(rows)
        self.assign[rows] = self.sample(len(rows))

    def summary(self) -> list[tuple[str, float, float, int]]:
        p = self.probs()
        return [(m.name, m.share, float(p[i]), m.episodes) for i, m in enumerate(self.members)]
