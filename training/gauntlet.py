"""Crowded-world gauntlet: a candidate plays in worlds shared with a fixed panel of policies.

    python training/gauntlet.py --policy models/league/final.pt
    python training/gauntlet.py --policy models/base3/final.pt --json results/gauntlet.jsonl

Each world (default: worlds.EVAL_WORLDS["crowd"], 12 agent slots + 6 bots, radius 2500)
holds `--cand-slots` candidate snakes and one snake per panel member; seats rotate from
game to game. The score is the candidate's mass share: its mean max mass divided by
(its own + the panel's mean max mass), over the first episode of every snake. 0.5 =
level with the average panel member.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

PANEL = [
    "models/vs3b/final.pt",  # held out of the league pool
    "models/gen2b/final.pt",  # held out of the league pool
    "models/base3/final.pt",
    "models/gen2/final.pt",
    "models/vs3/final.pt",
    "models/selfplay/final.pt",
    "models/vs_base/final.pt",
    "models/base2/final.pt",
]


def run_ffa(
    acts: list, seats: list[int], cfg: dict, num_envs: int, seed: int, zoom: list[bool] | None = None
) -> list[list[dict]]:
    """Policy p controls seats[p] snakes per world. Returns, per policy, the first-episode
    stats of each of its snakes. With `view_zoom_exp` > 0, policies with zoom[p] False keep the
    fixed view."""
    from slither_env import SlitherVecEnv

    per = sum(seats)
    env = SlitherVecEnv(num_envs, seed=seed, **{**cfg, "num_agents": per})
    n = env.num_agents
    base = np.concatenate([np.full(k, p) for p, k in enumerate(seats)])
    owner = np.concatenate([np.roll(base, e) for e in range(num_envs)])  # rotate seats per game

    class View:
        def __init__(self, idx):
            self.idx, self.num_agents = idx, len(idx)

        def autopilot_actions(self):
            return env.autopilot_actions()[self.idx]

    views = [View(np.where(owner == p)[0]) for p in range(len(acts))]
    if zoom is not None:
        env.set_zoom_off(~np.asarray(zoom)[owner])
    g, s = env.reset()
    first: dict[int, dict] = {}
    for _ in range(int(env.config["max_episode_steps"]) + 2):
        actions = np.zeros((n, 2), np.float32)
        for act, v in zip(acts, views):
            actions[v.idx] = act(v, g[v.idx], s[v.idx])
        g, s, *_ = env.step(actions)
        eps = env.drain_episodes()
        for j in range(len(eps["agent"])):
            ag = int(eps["agent"][j])
            if ag not in first:
                first[ag] = {key: float(eps[key][j]) for key in eps if key != "agent"}
        if len(first) == n:
            break
    return [[first[i] for i in v.idx if i in first] for v in views]


def summarize(rows: list[dict]) -> dict:
    out = {}
    for key in ("return", "max_mass", "died", "kills"):
        x = np.array([r[key] for r in rows])
        out[key] = float(x.mean())
        out[key + "_sem"] = float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0
    out["death_wall"] = float(np.mean([r["cause"] == 1 for r in rows]))
    return out


def gauntlet(
    cand_act, panel_acts: list, cfg: dict, cand_slots: int, num_envs: int, seed: int, panel_zoom: bool = True
) -> dict:
    zoom = None if panel_zoom else [True] + [False] * len(panel_acts)
    res = run_ffa([cand_act, *panel_acts], [cand_slots] + [1] * len(panel_acts), cfg, num_envs, seed, zoom)
    cand = summarize(res[0])
    panel = [summarize(r) for r in res[1:]]
    panel_mass = float(np.mean([p["max_mass"] for p in panel]))
    return {"cand": cand, "panel": panel, "share": cand["max_mass"] / (cand["max_mass"] + panel_mass)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", required=True)
    p.add_argument("--panel", nargs="*", default=PANEL)
    p.add_argument("--cand-slots", type=int, default=4)
    p.add_argument("--num-envs", type=int, default=48)
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--world", default="crowd", help="key of worlds.EVAL_WORLDS")
    p.add_argument("--json", default=None)
    p.add_argument("--threads", type=int, default=6)
    args = p.parse_args()
    os.environ.setdefault("RAYON_NUM_THREADS", str(args.threads))

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evaluate import load_policy
    from worlds import EVAL_WORLDS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = dict(EVAL_WORLDS[args.world])
    if cfg.get("num_agents", 0) != args.cand_slots + len(args.panel):
        cfg["num_agents"] = args.cand_slots + len(args.panel)
    cand, _ = load_policy(args.policy, device, greedy=False)
    panel = [load_policy(sp, device, greedy=False)[0] for sp in args.panel]
    res = gauntlet(cand, panel, cfg, args.cand_slots, args.num_envs, args.seed)
    c = res["cand"]
    print(
        f"{args.policy}: share {res['share']:.3f}  max_mass {c['max_mass']:.0f}±{c['max_mass_sem']:.0f}  "
        f"died {c['died']:.2f} (wall {c['death_wall']:.2f})  kills {c['kills']:.2f}  | panel mean mass "
        f"{np.mean([q['max_mass'] for q in res['panel']]):.0f}"
    )
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps({"policy": args.policy, "world": args.world, "panel": args.panel, **res}) + "\n")


if __name__ == "__main__":
    main()
