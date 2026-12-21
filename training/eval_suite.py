"""One evaluation protocol for every candidate policy, across the three kinds of world.

    python training/eval_suite.py models/league/final.pt models/mix_single/final.pt
    python training/eval_suite.py --parts bots,quad models/base3/final.pt

Parts (each appended as one JSON line to --json, default results/suite.jsonl):
  bots   evaluate.py in the default bot world (1 agent, 8 bots, r=3000), first episodes
  quad   head-to-head 2v2 in the 4-agent world (r=2000) against each of --rivals;
         vs3b and gen2b are held out of every league pool
  crowd  gauntlet.py: 4 candidate snakes + an 8-policy panel, 12 agents + 6 bots, r=2500
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

RIVALS = ["models/vs3b/final.pt", "models/gen2b/final.pt", "models/base3/final.pt"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policies", nargs="+")
    p.add_argument("--parts", default="bots,quad,crowd")
    p.add_argument("--rivals", nargs="*", default=RIVALS)
    p.add_argument("--bots-envs", type=int, default=128)
    p.add_argument("--quad-envs", type=int, default=128)
    p.add_argument("--crowd-envs", type=int, default=64)
    p.add_argument("--json", default="results/suite.jsonl")
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE", help="override in every world (e.g. view_zoom_exp=0.6)")
    p.add_argument("--tag", default="", help="stored with each result, to tell env variants apart")
    p.add_argument("--zoom-only-candidate", action="store_true", help="rivals and the crowd panel keep the fixed view (for zoom-trained candidates)")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    os.environ.setdefault("RAYON_NUM_THREADS", str(args.threads))

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evaluate import evaluate, load_policy
    from gauntlet import PANEL, gauntlet
    from slither_env import default_config
    from versus import run_versus
    from worlds import EVAL_WORLDS

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parts = args.parts.split(",")
    defaults = default_config()

    extra = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in args.env}

    def emit(rec: dict) -> None:
        if args.tag:
            rec = {**rec, "tag": args.tag, "env_override": extra, "zoom_only_candidate": args.zoom_only_candidate}
        with open(args.json, "a") as f:
            f.write(json.dumps(rec) + "\n")

    for spec in args.policies:
        act, _ = load_policy(spec, device, greedy=False)
        t0 = time.time()
        if "bots" in parts:
            cfg = {**{k: v for k, v in EVAL_WORLDS["bots"].items() if k in defaults}, **extra}
            r = evaluate(act, cfg, args.bots_envs, 12345)
            emit({"policy": spec, "part": "bots", **r})
            print(
                f"[bots ] {spec}: return {r['return']:.0f}±{r['return_sem']:.0f}  max_mass {r['max_mass']:.0f}  "
                f"died {r['died']:.2f} (wall {r['death_wall']:.2f})  kills {r['kills']:.2f}  edge {r['edge_time']:.2f}",
                flush=True,
            )
        if "quad" in parts:
            cfg = {**{k: v for k, v in EVAL_WORLDS["quad"].items() if k != "num_agents"}, **extra}
            for rival in args.rivals:
                ract, _ = load_policy(rival, device, greedy=False)
                r = run_versus(act, ract, cfg, 2, args.quad_envs, 777, (True, not args.zoom_only_candidate))
                share = r["a_max_mass"] / (r["a_max_mass"] + r["b_max_mass"])
                emit({"policy": spec, "part": "quad", "rival": rival, "share": share, **r})
                print(
                    f"[quad ] {spec} vs {rival}: share {share:.3f}  mass {r['a_max_mass']:.0f} vs {r['b_max_mass']:.0f}  "
                    f"kills {r['a_kills']:.2f} vs {r['b_kills']:.2f}",
                    flush=True,
                )
        if "crowd" in parts:
            panel = [load_policy(sp, device, greedy=False)[0] for sp in PANEL]
            r = gauntlet(
                act, panel, {**EVAL_WORLDS["crowd"], **extra}, 4, args.crowd_envs, 4242,
                panel_zoom=not args.zoom_only_candidate,
            )
            emit({"policy": spec, "part": "crowd", "panel_specs": PANEL, **r})
            c = r["cand"]
            print(
                f"[crowd] {spec}: share {r['share']:.3f}  max_mass {c['max_mass']:.0f}±{c['max_mass_sem']:.0f}  "
                f"died {c['died']:.2f} (wall {c['death_wall']:.2f})  kills {c['kills']:.2f}",
                flush=True,
            )
        print(f"  ({spec} took {(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
