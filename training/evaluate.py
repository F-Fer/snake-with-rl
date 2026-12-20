"""Evaluate a policy: a checkpoint, or one of the baselines random / straight / autopilot.

    python training/evaluate.py --policy autopilot
    python training/evaluate.py --policy models/base/final.pt --greedy

Protocol: run `--num-envs` games with fresh seeds (each reset includes the env's world
warm-up) and record the *first* episode of every agent (unbiased w.r.t. episode length). Episodes are truncated at the env's
`max_episode_steps`. The env config comes from the checkpoint (if any) plus --env overrides.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


def load_policy(spec: str, device, greedy: bool):
    """Returns (act_fn(env, grid, scalars) -> actions [N,2], env_config or None)."""
    from slither_env import discrete_actions

    if spec == "random":
        table = discrete_actions(12, boost=True)
        rng = np.random.default_rng(0)
        return (lambda env, g, s: table[rng.integers(len(table), size=env.num_agents)]), None
    if spec == "straight":
        return (lambda env, g, s: np.zeros((env.num_agents, 2), np.float32)), None
    if spec == "autopilot":
        return (lambda env, g, s: env.autopilot_actions()), None

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from model import Agent, scalar_dim_of

    ckpt = torch.load(spec, map_location=device, weights_only=False)
    a = ckpt["args"]
    table = discrete_actions(a["n_dirs"], boost=not a["no_boost"])
    cfg = ckpt["env_config"]
    grid_shape = (7, int(cfg["grid_size"]), int(cfg["grid_size"]))
    sdim = scalar_dim_of(ckpt["model"])  # older checkpoints read only the first 8 scalars
    agent = Agent(grid_shape, sdim, len(table)).to(device)
    agent.load_state_dict(ckpt["model"])
    agent.eval()

    @torch.no_grad()
    def act(env, g, s):
        gt = torch.from_numpy(g).to(device)
        st = torch.from_numpy(np.ascontiguousarray(s[:, :sdim])).to(device)
        idx, *_ = agent.act(gt, st, greedy=greedy)
        return table[idx.cpu().numpy()]

    return act, cfg


def evaluate(act, env_cfg: dict, num_envs: int, seed: int) -> dict[str, float]:
    from slither_env import SlitherVecEnv

    env = SlitherVecEnv(num_envs, seed=seed, **env_cfg)
    g, s = env.reset()
    n = env.num_agents
    first: dict[int, dict] = {}
    max_steps = int(env.config["max_episode_steps"]) + 2
    edge_steps = total_steps = 0
    for _ in range(max_steps):
        # scalar 4 = distance to the wall / arena radius; < 0.1 = outer 10% of the radius
        edge_steps += int((s[:, 4] < 0.1).sum())
        total_steps += s.shape[0]
        g, s, *_ = env.step(act(env, g, s))
        eps = env.drain_episodes()
        for k in range(len(eps["agent"])):
            ag = int(eps["agent"][k])
            if ag not in first:
                first[ag] = {key: float(eps[key][k]) for key in eps if key != "agent"}
        if len(first) == n:
            break
    rows = list(first.values())

    def stat(key):
        x = np.array([r[key] for r in rows])
        return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0

    out = {"episodes": len(rows)}
    for key in ("return", "length", "max_mass", "died", "kills"):
        out[key], out[key + "_sem"] = stat(key)
    trunc = [r["final_mass"] for r in rows if not r["died"]]
    out["final_mass_if_survived"] = float(np.mean(trunc)) if trunc else float("nan")
    out["death_wall"] = float(np.mean([r["cause"] == 1 for r in rows]))
    out["edge_time"] = edge_steps / max(total_steps, 1)
    out["death_snake"] = float(np.mean([r["cause"] == 2 for r in rows]))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", required=True, help="random | straight | autopilot | path/to/checkpoint.pt")
    p.add_argument("--greedy", action="store_true", help="argmax actions for checkpoints")
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--json", default=None, help="append the result as a JSON line to this file")
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    os.environ.setdefault("RAYON_NUM_THREADS", str(args.threads))

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    act, ckpt_cfg = load_policy(args.policy, device, args.greedy)
    from slither_env import default_config

    defaults = default_config()
    env_cfg = {k: v for k, v in (ckpt_cfg or {}).items() if k in defaults}
    for it in args.env:
        k, v = it.split("=", 1)
        env_cfg[k] = float(v)
    res = evaluate(act, env_cfg, args.num_envs, args.seed)
    res = {"policy": args.policy, "greedy": args.greedy, "env": {k: env_cfg[k] for k in args.env and [i.split("=")[0] for i in args.env]}, **res}
    print(
        f"{args.policy}{' (greedy)' if args.greedy else ''}: n={res['episodes']}  "
        f"return {res['return']:.1f}±{res['return_sem']:.1f}  length {res['length']:.0f}±{res['length_sem']:.0f}  "
        f"max_mass {res['max_mass']:.1f}±{res['max_mass_sem']:.1f}  died {res['died']:.2f} "
        f"(wall {res['death_wall']:.2f}, snake {res['death_snake']:.2f})  kills {res['kills']:.2f}  "
        f"final_mass_if_survived {res['final_mass_if_survived']:.1f}  edge_time {res['edge_time']:.2f}"
    )
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
