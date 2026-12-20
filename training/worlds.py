"""Mixed worlds: several groups of games with different configs, stepped as one batch.

A group is one `SlitherVecEnv` whose `num_agents` snakes per game are split into
`learners` (trained policy) and `opponents` (driven by the opponent pool); bots come on
top. Groups run concurrently (the simulator releases the GIL), and the learner and
opponent rows of all groups are concatenated in group order.

    --worlds mix                       a preset from PRESETS
    --world quad:64:2:2:arena_radius=2000,num_bots=6   name:num_envs:learners:opponents[:k=v,...]

If a group sets `arena_radius` but not `food_target`, food is scaled with the area so the
food density matches the default world (1500 pellets at radius 3000).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

import numpy as np

DEFAULT_RADIUS, DEFAULT_FOOD = 3000.0, 1500.0


@dataclass
class WorldSpec:
    name: str
    num_envs: int
    learners: int
    opponents: int = 0
    env: dict = field(default_factory=dict)

    def config(self, common: dict | None = None) -> dict:
        cfg = {**self.env, **(common or {})}
        cfg["num_agents"] = self.learners + self.opponents
        if "arena_radius" in cfg and "food_target" not in cfg:
            cfg["food_target"] = round(DEFAULT_FOOD * (float(cfg["arena_radius"]) / DEFAULT_RADIUS) ** 2)
        return cfg


# Snake densities (snakes per 10^6 square units): bots 0.32, quad 0.80, crowd 0.92.
# Each group contributes 128 learner rows at the default sizes.
PRESETS: dict[str, list[WorldSpec]] = {
    "bots": [WorldSpec("bots", 256, 1, 0, {})],
    "mix": [
        WorldSpec("bots", 128, 1, 0, {}),
        WorldSpec("quad", 64, 2, 2, {"arena_radius": 2000, "num_bots": 6}),
        WorldSpec("crowd", 32, 4, 8, {"arena_radius": 2500, "num_bots": 6}),
    ],
    # Mixed world sizes only, no learned opponents (ablation: is the pool or the mixing doing the work?).
    "mix_noopp": [
        WorldSpec("bots", 128, 1, 0, {}),
        WorldSpec("quad", 64, 2, 0, {"arena_radius": 2000, "num_bots": 8}),
        WorldSpec("crowd", 32, 4, 0, {"arena_radius": 2500, "num_bots": 14}),
    ],
}

# Fixed evaluation worlds (no learners/opponents split; the evaluator fills the slots).
EVAL_WORLDS: dict[str, dict] = {
    "bots": {},
    "quad": {"num_agents": 4, "num_bots": 6, "arena_radius": 2000, "food_target": 700},
    "crowd": {"num_agents": 12, "num_bots": 6, "arena_radius": 2500, "food_target": 1042},
}


def parse_world(text: str) -> WorldSpec:
    parts = text.split(":")
    if len(parts) not in (4, 5):
        raise ValueError(f"bad --world '{text}': want name:num_envs:learners:opponents[:k=v,...]")
    env = {}
    if len(parts) == 5 and parts[4]:
        for kv in parts[4].split(","):
            k, v = kv.split("=", 1)
            env[k.strip()] = float(v)
    return WorldSpec(parts[0], int(parts[1]), int(parts[2]), int(parts[3]), env)


def resolve_worlds(preset: str | None, worlds: list[str], scale: float = 1.0) -> list[WorldSpec]:
    specs = [parse_world(w) for w in worlds]
    if preset:
        specs = [WorldSpec(**asdict(s)) for s in PRESETS[preset]] + specs
    for s in specs:
        s.num_envs = max(1, round(s.num_envs * scale))
    return specs


class Group:
    def __init__(self, spec: WorldSpec, env, learn_off: int, opp_off: int):
        self.spec, self.env = spec, env
        per = spec.learners + spec.opponents
        slot = np.arange(env.num_agents) % per
        self.learn_idx = np.where(slot < spec.learners)[0]
        self.opp_idx = np.where(slot >= spec.learners)[0]
        self.learn = slice(learn_off, learn_off + len(self.learn_idx))
        self.opp = slice(opp_off, opp_off + len(self.opp_idx))
        # env row -> global learner row / opponent row (-1 if the other kind)
        self.row_learner = np.full(env.num_agents, -1)
        self.row_learner[self.learn_idx] = np.arange(self.learn.start, self.learn.stop)
        self.row_opp = np.full(env.num_agents, -1)
        self.row_opp[self.opp_idx] = np.arange(self.opp.start, self.opp.stop)


class MultiWorld:
    """All groups as one env: learner rows first-class, opponent rows exposed for the pool."""

    def __init__(self, specs: list[WorldSpec], common: dict | None, seed: int):
        from slither_env import SlitherVecEnv

        self.specs = specs
        self.groups: list[Group] = []
        lo = oo = 0
        for i, sp in enumerate(specs):
            env = SlitherVecEnv(sp.num_envs, seed=seed * 1009 + i, **sp.config(common))
            g = Group(sp, env, lo, oo)
            lo, oo = g.learn.stop, g.opp.stop
            self.groups.append(g)
        self.n_learn, self.n_opp = lo, oo
        e0 = self.groups[0].env
        self.grid_shape, self.scalar_dim = e0.grid_shape, e0.scalar_dim
        self.config = e0.config  # first group's config: what evaluate.py uses by default
        self.group_names = [g.spec.name for g in self.groups]
        self.learner_group = np.concatenate([np.full(len(g.learn_idx), i) for i, g in enumerate(self.groups)])
        self.opp_group = (
            np.concatenate([np.full(len(g.opp_idx), i) for i, g in enumerate(self.groups)]).astype(int)
            if self.n_opp
            else np.zeros(0, int)
        )

        def bufs(n):
            return (
                np.zeros((n, *self.grid_shape), np.float32),
                np.zeros((n, self.scalar_dim), np.float32),
                np.zeros(n, np.float32),
                np.zeros(n, bool),
                np.zeros(n, bool),
            )

        self.l_grid, self.l_scal, self.l_rew, self.l_term, self.l_trunc = bufs(self.n_learn)
        self.o_grid, self.o_scal, self.o_rew, self.o_term, self.o_trunc = bufs(self.n_opp)
        self._actions = [np.zeros((g.env.num_agents, 2), np.float32) for g in self.groups]
        self._exec = ThreadPoolExecutor(len(self.groups)) if len(self.groups) > 1 else None

    def _gather(self, g: Group, out: tuple) -> None:
        grid, scal, rew, term, trunc = out
        e = g.env
        for idx, sl, (dg, ds, dr, dt, dtr) in (
            (g.learn_idx, g.learn, (self.l_grid, self.l_scal, self.l_rew, self.l_term, self.l_trunc)),
            (g.opp_idx, g.opp, (self.o_grid, self.o_scal, self.o_rew, self.o_term, self.o_trunc)),
        ):
            if len(idx) == 0:
                continue
            np.take(grid, idx, axis=0, out=dg[sl])
            np.take(scal, idx, axis=0, out=ds[sl])
            if rew is not None:
                dr[sl] = rew[idx]
                dt[sl] = term[idx]
                dtr[sl] = trunc[idx]

    def _map(self, fn, items):
        if self._exec is None:
            return [fn(x) for x in items]
        return list(self._exec.map(fn, items))

    def reset(self):
        def one(g: Group):
            grid, scal = g.env.reset()
            self._gather(g, (grid, scal, None, None, None))

        self._map(one, self.groups)
        return self.l_grid, self.l_scal

    def autopilot_opponents(self) -> np.ndarray:
        out = np.zeros((self.n_opp, 2), np.float32)
        for g in self.groups:
            if len(g.opp_idx):
                out[g.opp] = g.env.autopilot_actions()[g.opp_idx]
        return out

    def step(self, learn_actions: np.ndarray, opp_actions: np.ndarray | None = None):
        """Returns (learner_episodes, opponent_episodes): lists of finished-episode dicts with
        `row` (global learner/opponent row) and `group` added. Observations, rewards and done
        flags are in the l_* / o_* buffers."""

        def one(i):
            g, act = self.groups[i], self._actions[i]
            act[g.learn_idx] = learn_actions[g.learn]
            if len(g.opp_idx):
                act[g.opp_idx] = opp_actions[g.opp]
            out = g.env.step(act)
            self._gather(g, out)
            return g.env.drain_episodes()

        drained = self._map(one, range(len(self.groups)))
        l_eps, o_eps = [], []
        for gi, (g, eps) in enumerate(zip(self.groups, drained)):
            for k in range(len(eps["agent"])):
                ag = int(eps["agent"][k])
                row = {key: float(eps[key][k]) for key in eps if key != "agent"}
                row["group"] = gi
                if g.row_learner[ag] >= 0:
                    row["row"] = int(g.row_learner[ag])
                    l_eps.append(row)
                else:
                    row["row"] = int(g.row_opp[ag])
                    o_eps.append(row)
        return l_eps, o_eps

    def close(self):
        if self._exec is not None:
            self._exec.shutdown()
