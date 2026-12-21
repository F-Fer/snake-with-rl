"""Markdown table of eval_suite.py results (latest entry per policy and part).

    python training/suite_table.py [results/suite.jsonl] > results/suite.md
"""

from __future__ import annotations

import json
import sys


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "results/suite.jsonl"
    latest: dict[tuple, dict] = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("tag"):
            r["policy"] = f"{r['policy']} [{r['tag']}]"
        latest[(r["policy"], r["part"], r.get("rival"))] = r
    policies = list(dict.fromkeys(k[0] for k in latest))
    rivals = list(dict.fromkeys(k[2] for k in latest if k[1] == "quad"))

    def short(p: str) -> str:
        name, _, tag = p.partition(" [")
        name = name.removeprefix("models/").removesuffix(".pt").removesuffix("/final")
        return f"{name} [{tag}" if tag else name

    head = ["policy", "bots: max mass", "bots: wall deaths", "bots: turn flips"]
    head += [f"quad vs {short(r)}" for r in rivals] + ["crowd share", "crowd max mass"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for p in policies:
        b = latest.get((p, "bots", None))
        cells = [short(p)]
        if b:
            cells += [f"{b['max_mass']:.0f} ± {b['max_mass_sem']:.0f}", f"{b['death_wall']:.2f}",
                      f"{b['turn_flips']:.2f}" if "turn_flips" in b else "–"]
        else:
            cells += ["–"] * 3
        for rv in rivals:
            q = latest.get((p, "quad", rv))
            cells.append(f"{q['share']:.3f}" if q else "–")
        c = latest.get((p, "crowd", None))
        cells += [f"{c['share']:.3f}", f"{c['cand']['max_mass']:.0f}"] if c else ["–", "–"]
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
