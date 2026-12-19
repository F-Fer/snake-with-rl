"""Record a video of a policy playing (headless).

    python training/record.py --policy models/base/final.pt --out videos/base.mp4 --steps 3000
    python training/record.py --policy autopilot --out videos/autopilot.mp4

The camera follows agent 0 of game 0 and zooms out as it grows; the right panel shows
its observation.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", required=True, help="random | straight | autopilot | checkpoint path")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    args = p.parse_args()
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("RAYON_NUM_THREADS", "2")

    import imageio
    import pygame
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evaluate import load_policy
    from slither_env import SlitherVecEnv, default_config
    from slither_env.viewer import H, PANEL_W, WORLD_W, draw

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    act, ckpt_cfg = load_policy(args.policy, device, args.greedy)
    defaults = default_config()
    env_cfg = {k: v for k, v in (ckpt_cfg or {}).items() if k in defaults}
    for it in args.env:
        k, v = it.split("=", 1)
        env_cfg[k] = float(v)
    env = SlitherVecEnv(1, seed=args.seed, **env_cfg)
    grid, scalars = env.reset()

    pygame.init()
    screen = pygame.Surface((WORLD_W + PANEL_W, H))
    font = pygame.font.SysFont("monospace", 15)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(args.out, fps=args.fps, quality=7, macro_block_size=8)
    ep_return, episodes, last = 0.0, 0, ""
    name = Path(args.policy).parent.name + "/" + Path(args.policy).stem if args.policy.endswith(".pt") else args.policy
    for t in range(args.steps):
        state = env.render_state(0)
        me = state["snakes"][0]
        zoom = float(np.clip(0.6 * 9.0 / max(me["radius"], 1.0), 0.18, 0.6))
        hud = [
            f"policy {name}",
            f"mass {me['mass']:.1f}  return {ep_return:.1f}  step {t}",
            last,
        ]
        draw(screen, font, state, grid[0], scalars[0], zoom, hud)
        writer.append_data(pygame.surfarray.array3d(screen).transpose(1, 0, 2))
        grid, scalars, rew, term, trunc = env.step(act(env, grid, scalars))
        ep_return += float(rew[0])
        if term[0] or trunc[0]:
            episodes += 1
            last = f"episode {episodes}: return {ep_return:.1f} ({'died' if term[0] else 'time limit'})"
            ep_return = 0.0
    writer.close()
    print(f"wrote {args.out} ({args.steps} frames)")


if __name__ == "__main__":
    main()
