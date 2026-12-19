"""Round-robin head-to-head between policies (see versus.py for the protocol).

    python training/round_robin.py autopilot models/base3/final.pt models/vs3/final.pt --out results/round_robin

Writes <out>.jsonl (one line per pair) and <out>.md (matrix of mass share: A's mean
episode max mass / (A's + B's) when A (row) plays B (column) in the same worlds;
> 0.5 = row wins).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path


def short(p: str) -> str:
    return p if not p.endswith(".pt") else f"{Path(p).parent.name}/{Path(p).stem}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policies", nargs="+")
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out", default="results/round_robin")
    args = ap.parse_args()
    os.environ.setdefault("RAYON_NUM_THREADS", "6")

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evaluate import load_policy
    from versus import DEFAULT_ENV, run_versus

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    acts = {p: load_policy(p, device, greedy=False)[0] for p in args.policies}  # cheap: small nets
    cfg = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in DEFAULT_ENV}
    share: dict[tuple[str, str], float] = {}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    # Resume: reuse pairs already in <out>.jsonl.
    done: dict[tuple[str, str], dict] = {}
    if Path(f"{args.out}.jsonl").exists():
        for line in Path(f"{args.out}.jsonl").read_text().splitlines():
            r = json.loads(line)
            done[(r["a"], r["b"])] = r
    with open(f"{args.out}.jsonl", "a") as f:
        for a, b in itertools.combinations(args.policies, 2):
            if (a, b) in done:
                r = done[(a, b)]
            elif (b, a) in done:
                o = done[(b, a)]
                r = {"a": a, "b": b, **{("a" + k[1:] if k[0] == "b" else "b" + k[1:]) if k[:2] in ("a_", "b_") else k: v
                                        for k, v in o.items() if k not in ("a", "b")}}
            else:
                r = {"a": a, "b": b, **run_versus(acts[a], acts[b], cfg, 2, args.num_envs, args.seed)}
                f.write(json.dumps(r) + "\n")
                f.flush()
            s = r["a_max_mass"] / (r["a_max_mass"] + r["b_max_mass"])
            share[(a, b)], share[(b, a)] = s, 1 - s
            print(f"{short(a):>24} vs {short(b):<24} return {r['a_return']:7.1f} : {r['b_return']:7.1f}  "
                  f"kills {r['a_kills']:.2f} : {r['b_kills']:.2f}", flush=True)

    names = [short(p) for p in args.policies]
    lines = ["| row vs column | " + " | ".join(names) + " | mean |", "|---" * (len(names) + 2) + "|"]
    for a in args.policies:
        cells, vals = [], []
        for b in args.policies:
            if a == b:
                cells.append("–")
            else:
                cells.append(f"{share[(a, b)]:.2f}")
                vals.append(share[(a, b)])
        lines.append(f"| **{short(a)}** | " + " | ".join(cells) + f" | {sum(vals) / len(vals):.2f} |")
    Path(f"{args.out}.md").write_text(
        "Mass share of the row policy (mean episode max mass / sum of both) when it plays the column "
        "policy in the same worlds (2 snakes each + 6 bots, arena radius 2000); > 0.5 = row grows bigger.\n\n"
        + "\n".join(lines) + "\n"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
