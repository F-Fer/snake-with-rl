"""Head-to-head: K snakes per game for policy A and K for policy B, sharing worlds with bots.

    python training/versus.py --a models/selfplay/final.pt --b models/base2/final.pt
    python training/versus.py --a models/base2/final.pt --b autopilot

Reports, per policy, the mean return / max mass of each agent's first episode, deaths,
and kills, over `--num-envs` worlds. Positions alternate between games so neither policy
gets a systematic spawn advantage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


def run_versus(
    act_a, act_b, cfg: dict, per_side: int, num_envs: int, seed: int, zoom: tuple[bool, bool] = (True, True)
) -> dict:
    """Play `per_side` agents of each policy per world; stats of every agent's first episode.
    With `view_zoom_exp` > 0, a side with zoom False keeps the fixed view."""
    from slither_env import SlitherVecEnv

    k = per_side
    cfg = {**cfg, "num_agents": 2 * k}
    env = SlitherVecEnv(num_envs, seed=seed, **cfg)
    n = env.num_agents
    # side[i] = 0 for A, 1 for B; alternate the slot order per game.
    side = np.array([((i % (2 * k)) // k + (i // (2 * k))) % 2 for i in range(n)])

    class View:  # minimal env-like object so baseline policies can size their output
        def __init__(self, idx):
            self.idx, self.num_agents = idx, len(idx)

        def autopilot_actions(self):
            return env.autopilot_actions()[self.idx]

    va, vb = View(np.where(side == 0)[0]), View(np.where(side == 1)[0])
    if not all(zoom):
        env.set_zoom_off(~np.asarray(zoom)[side])
    g, s = env.reset()
    first: dict[int, dict] = {}
    for _ in range(int(env.config["max_episode_steps"]) + 2):
        actions = np.zeros((n, 2), np.float32)
        actions[va.idx] = act_a(va, g[va.idx], s[va.idx])
        actions[vb.idx] = act_b(vb, g[vb.idx], s[vb.idx])
        g, s, *_ = env.step(actions)
        eps = env.drain_episodes()
        for j in range(len(eps["agent"])):
            ag = int(eps["agent"][j])
            if ag not in first:
                first[ag] = {key: float(eps[key][j]) for key in eps if key != "agent"}
        if len(first) == n:
            break

    res = {"per_side": k, "num_envs": num_envs}
    for name, sd in (("a", 0), ("b", 1)):
        rows = [first[i] for i in range(n) if side[i] == sd and i in first]
        for key in ("return", "max_mass", "died", "kills"):
            x = np.array([r[key] for r in rows])
            res[f"{name}_{key}"] = float(x.mean())
            res[f"{name}_{key}_sem"] = float(x.std(ddof=1) / np.sqrt(len(x)))
    return res


DEFAULT_ENV = ["num_bots=6", "arena_radius=2000", "food_target=700"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--per-side", type=int, default=2, help="agents per policy per game")
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--env", action="append", default=None, help=f"default: {DEFAULT_ENV}")
    p.add_argument("--json", default=None)
    p.add_argument("--no-zoom-b", action="store_true", help="with view_zoom_exp > 0, B keeps the fixed view")
    args = p.parse_args()
    os.environ.setdefault("RAYON_NUM_THREADS", "6")

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evaluate import load_policy

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    act_a, _ = load_policy(args.a, device, greedy=False)
    act_b, _ = load_policy(args.b, device, greedy=False)
    cfg = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in (args.env or DEFAULT_ENV)}
    res = {"a": args.a, "b": args.b, **run_versus(act_a, act_b, cfg, args.per_side, args.num_envs, args.seed, (True, not args.no_zoom_b))}
    if args.no_zoom_b:
        res["zoom_b"] = False
    res["env"] = cfg
    for name in ("a", "b"):
        print(
            f"{name.upper()} {res[name]}: return {res[name + '_return']:.1f}±{res[name + '_return_sem']:.1f}  "
            f"max_mass {res[name + '_max_mass']:.1f}  died {res[name + '_died']:.2f}  kills {res[name + '_kills']:.2f}"
        )
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
