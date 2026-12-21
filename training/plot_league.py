"""Per-world-group learning curves of mixed-world runs.

    python training/plot_league.py league mix_single --out results/curves_league.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--log-dir", default="logs")
    p.add_argument("--metric", default="ep_max_mass", help="per-group column suffix")
    p.add_argument("--smooth", type=int, default=25)
    p.add_argument("--out", default="results/curves_league.png")
    args = p.parse_args()

    data = {r: pd.read_csv(Path(args.log_dir) / r / "progress.csv") for r in args.runs}
    groups = []
    for d in data.values():
        for c in d.columns:
            if c.endswith("/" + args.metric) and c.split("/")[0] not in groups:
                groups.append(c.split("/")[0])
    panels = (groups or ["all"]) + ["turn_flips"]  # single-world runs log no per-group columns
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.4), squeeze=False)
    axes = axes[0]
    colors = {r: f"C{i}" for i, r in enumerate(data)}  # fixed per run: not every run logs every column
    for ax, g in zip(axes, panels):
        col = {"turn_flips": "ep_turn_flips", "all": args.metric}.get(g, f"{g}/{args.metric}")
        for run, d in data.items():
            if col in d:
                y = d[col].rolling(args.smooth, min_periods=1).mean()
                ax.plot(d["global_step"] / 1e6, y, label=run, color=colors[run])
        ax.set_title(g if g == "turn_flips" else f"{g}: {args.metric}")
        ax.set_xlabel("agent-steps (M)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
