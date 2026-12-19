"""Plot training curves from logs/<run>/progress.csv, optionally with baseline lines.

    python training/plot_curves.py base2 selfplay --baselines results/eval_default.jsonl --out results/curves.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PANELS = [
    ("ep_return", "episode return (training episodes)"),
    ("mass_now_mean", "mean agent mass (all agents, end of rollout)"),
    ("ep_kills", "kills per episode"),
    ("ep_died", "fraction of episodes ending in death"),
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--log-dir", default="logs")
    p.add_argument("--baselines", default=None, help="evaluate.py JSONL; draws return lines")
    p.add_argument("--smooth", type=int, default=20)
    p.add_argument("--out", default="results/curves.png")
    args = p.parse_args()

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for run in args.runs:
        df = pd.read_csv(Path(args.log_dir) / run / "progress.csv")
        x = df["global_step"] / 1e6
        for ax, (col, title) in zip(axes.flat, PANELS):
            (line,) = ax.plot(x, df[col].rolling(args.smooth, min_periods=1).mean(), label=run)
            ax.set_title(title)
            ax.set_xlabel("agent-steps (M)")
        if "opp_ep_return" in df and df["opp_ep_return"].notna().any():
            opp = df["opp_ep_return"].rolling(args.smooth, min_periods=1).mean()
            axes[0, 0].plot(x, opp, ls=":", color=line.get_color(), label=f"{run}: frozen opponents")
    if args.baselines:
        for line in Path(args.baselines).read_text().splitlines():
            r = json.loads(line)
            if r["policy"] in ("autopilot", "random"):
                axes[0, 0].axhline(r["return"], ls="--", lw=1, color="gray")
                axes[0, 0].text(0, r["return"], f" {r['policy']} (eval)", va="bottom", fontsize=8, color="gray")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    axes[0, 0].legend()
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
