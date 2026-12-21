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
    space: object | None = None  # actions.ActionSpace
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


def load_member(spec: str, device, scalar_dim: int) -> Member:
    """Nets are built with the current scalar count; older checkpoints get zero weights for
    the scalars they never saw, which keeps their behaviour and lets all members batch."""
    if spec == "autopilot":
        return Member("autopilot", "autopilot")
    from model import build_policy

    ckpt = torch.load(spec, map_location=device, weights_only=False)
    agent, space, sdim = build_policy(ckpt, device, scalar_dim=scalar_dim)
    for p in agent.parameters():  # frozen like snapshots, so stack_module_state can mix them
        p.requires_grad_(False)
    name = spec.removeprefix("models/").removesuffix(".pt")
    return Member(name, "net", agent, space, sdim)


def signature(agent) -> tuple:
    return (agent.continuous, agent.shared, tuple(p.shape for p in agent.parameters()))


class OpponentPool:
    def __init__(
        self,
        specs: list[str],
        n_rows: int,
        row_group: np.ndarray,
        num_groups: int,
        device,
        scalar_dim: int,
        self_frac: float = 0.2,
        pfsp_frac: float = 0.5,
        pfsp_power: float = 2.0,
        ema: float = 0.02,
        seed: int = 0,
    ):
        self.device = device
        self.members = [load_member(s, device, scalar_dim) for s in expand_specs(specs)]
        self._stacks = None  # batched params per architecture, rebuilt when members change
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
    def add_snapshot(self, agent: torch.nn.Module, space, name: str) -> None:
        snap = copy.deepcopy(agent).eval()
        for p in snap.parameters():
            p.requires_grad_(False)
        sdim = snap.scalar_fc[0].weight.shape[1]
        # Start at the newest snapshot's share, else 0.5: it plays about as well as the learner.
        self.members.append(Member(name, "net", snap, space, sdim, share=0.5, is_snapshot=True))
        self._stacks = None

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
    def _build_stacks(self) -> None:
        from torch.func import stack_module_state

        groups: dict[tuple, list[int]] = {}
        for i, m in enumerate(self.members):
            if m.kind == "net":
                groups.setdefault(signature(m.agent), []).append(i)
        self._stacks = []
        for idx in groups.values():
            params, buffers = stack_module_state([self.members[i].agent for i in idx])
            base = copy.deepcopy(self.members[idx[0]].agent).to("meta")
            self._stacks.append((np.array(idx), params, buffers, base))

    @torch.no_grad()
    def act(self, world, grid: np.ndarray, scal: np.ndarray, batched: bool = True) -> np.ndarray:
        """Actions for all opponent rows. Members with the same architecture run as one
        vmapped forward pass (rows padded to the busiest member)."""
        from torch.func import functional_call, vmap

        out = np.zeros((self.n_rows, 2), np.float32)
        if self.n_rows == 0:
            return out
        used = np.unique(self.assign)
        if any(self.members[i].kind == "autopilot" for i in used):
            auto = world.autopilot_opponents()
            rows = np.where(np.isin(self.assign, [i for i in used if self.members[i].kind == "autopilot"]))[0]
            out[rows] = auto[rows]
        if all(self.members[i].kind == "autopilot" for i in used):
            return out
        gt = torch.from_numpy(grid).to(self.device, non_blocking=True)
        st = torch.from_numpy(scal).to(self.device, non_blocking=True)
        if not batched:
            for i in used:
                mem = self.members[i]
                if mem.kind == "net":
                    rows = np.where(self.assign == i)[0]
                    r = torch.from_numpy(rows).to(self.device)
                    a, *_ = mem.agent.act(gt[r], st[r, : mem.sdim])
                    out[rows] = mem.space.to_env(a.cpu().numpy(), scal[rows])
            return out
        if self._stacks is None:
            self._build_stacks()
        for idx, params, buffers, base in self._stacks:
            active = [k for k, i in enumerate(idx) if i in used]
            if not active:
                continue
            rows_per = [np.where(self.assign == idx[k])[0] for k in active]
            bmax = max(len(r) for r in rows_per)
            pad = np.zeros((len(active), bmax), dtype=np.int64)
            for j, r in enumerate(rows_per):
                pad[j, : len(r)] = r
            pt = torch.from_numpy(pad).to(self.device)
            sel = torch.tensor(active, device=self.device)
            p = {k: v[sel] for k, v in params.items()}
            b = {k: v[sel] for k, v in buffers.items()}

            def f(pp, bb, g, s):
                return functional_call(base, (pp, bb), (g, s))

            raw = vmap(f)(p, b, gt[pt], st[pt])  # [M, bmax, n_out]
            acts = base.sample(raw.reshape(-1, raw.shape[-1]).float()).cpu().numpy()
            acts = acts.reshape(len(active), bmax, *acts.shape[1:])
            for j, r in enumerate(rows_per):
                mem = self.members[idx[active[j]]]
                out[r] = mem.space.to_env(acts[j, : len(r)], scal[r])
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
