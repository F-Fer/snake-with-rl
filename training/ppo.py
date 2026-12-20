"""PPO (CleanRL-style, single file) on the slither env's vector observations.

    python training/ppo.py --run-name base --total-steps 50_000_000
    python training/ppo.py --run-name dense --env arena_radius=1500 --env num_bots=10
    # league: mixed worlds (see worlds.py) + opponent pool (see league.py)
    python training/ppo.py --run-name league --worlds mix --init models/base3/final.pt \
        --pool "models/*/final.pt" --pool autopilot --snapshot-every 5_000_000

Logs: TensorBoard + progress.csv in logs/<run>/, checkpoints in models/<run>/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--total-steps", type=int, default=50_000_000, help="agent-steps")
    p.add_argument("--max-minutes", type=float, default=None, help="stop (and save) after this wall time")
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--num-steps", type=int, default=128, help="rollout length per update")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--no-anneal-lr", action="store_true")
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--n-dirs", type=int, default=12, help="discrete steering directions")
    p.add_argument("--no-boost", action="store_true", help="remove boost actions")
    p.add_argument("--action-kind", choices=["discrete", "continuous"], default="discrete")
    p.add_argument("--action-mode", choices=["heading", "turn"], default="heading", help="see actions.py")
    p.add_argument("--arch", choices=["shared", "separate"], default="shared", help="actor/critic encoders")
    p.add_argument("--init-partial", action="store_true", help="--init: keep fresh init where shapes differ")
    p.add_argument("--turn-penalty", type=float, default=0.0, help="reward -= c * |steer change| (u units)")
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE", help="env config override")
    p.add_argument("--init", default=None, help="checkpoint to start from (weights only)")
    p.add_argument(
        "--opponent", default=None, help="frozen policy (checkpoint or 'autopilot') for the last --opponents-per-env agents"
    )
    p.add_argument("--opponents-per-env", type=int, default=0, help="agents per world controlled by --opponent")
    p.add_argument("--worlds", default=None, help="world preset from worlds.PRESETS (overrides --num-envs)")
    p.add_argument("--world", action="append", default=[], help="extra world group name:envs:learners:opponents[:k=v,..]")
    p.add_argument("--world-scale", type=float, default=1.0, help="multiply every group's num_envs")
    p.add_argument("--pool", action="append", default=[], help="opponent pool members: checkpoints, globs, 'autopilot'")
    p.add_argument("--self-frac", type=float, default=0.2, help="probability of the newest learner snapshot")
    p.add_argument("--pfsp-frac", type=float, default=0.5, help="weight of PFSP vs uniform among other members")
    p.add_argument("--pfsp-power", type=float, default=2.0)
    p.add_argument("--snapshot-every", type=int, default=0, help="agent-steps between learner snapshots added to the pool")
    p.add_argument("--threads", type=int, default=12, help="rayon threads for the simulator")
    p.add_argument("--save-every", type=int, default=10_000_000, help="agent-steps between checkpoints")
    p.add_argument("--log-dir", default="logs")
    p.add_argument("--model-dir", default="models")
    return p.parse_args()


def parse_env_overrides(items: list[str]) -> dict[str, float]:
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        out[k.strip()] = float(v)
    return out


class RunningMeanStd:
    def __init__(self):
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def update(self, x):
        import numpy as np

        b_mean, b_var, b_count = float(np.mean(x)), float(np.var(x)), x.size
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean += delta * b_count / tot
        m2 = self.var * self.count + b_var * b_count + delta**2 * self.count * b_count / tot
        self.var, self.count = m2 / tot, tot


def main() -> None:
    args = parse_args()
    os.environ.setdefault("RAYON_NUM_THREADS", str(args.threads))

    import numpy as np
    import torch
    from torch import nn
    from torch.utils.tensorboard import SummaryWriter

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from actions import ActionSpace
    from model import Agent, load_weights

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from league import OpponentPool
    from worlds import MultiWorld, WorldSpec, resolve_worlds

    env_cfg = parse_env_overrides(args.env)
    if args.worlds or args.world:
        if args.opponent:
            raise SystemExit("use --pool instead of --opponent with --worlds/--world")
        specs = resolve_worlds(args.worlds, args.world, args.world_scale)
    else:  # single world from --env, as before
        from slither_env import default_config

        per_env = int(env_cfg.get("num_agents", default_config()["num_agents"]))
        k_opp = args.opponents_per_env
        if k_opp and (not args.opponent or k_opp >= per_env):
            raise SystemExit("--opponents-per-env needs --opponent and must be < num_agents")
        if args.opponent:
            args.pool = [args.opponent] + args.pool
        specs = [WorldSpec("main", args.num_envs, per_env - k_opp, k_opp, {})]
    world = MultiWorld(specs, env_cfg, args.seed)
    n = world.n_learn
    gnames = world.group_names
    pool = OpponentPool(
        args.pool if world.n_opp else [],
        world.n_opp,
        world.opp_group,
        len(gnames),
        device,
        world.scalar_dim,
        self_frac=args.self_frac,
        pfsp_frac=args.pfsp_frac,
        pfsp_power=args.pfsp_power,
        seed=args.seed,
    )

    space = ActionSpace.from_args(vars(args), world.config)
    n_actions = space.n
    continuous = space.kind == "continuous"
    agent = Agent(
        world.grid_shape, world.scalar_dim, n_actions, continuous=continuous, shared=args.arch == "shared"
    ).to(device)
    if args.init:
        ckpt = torch.load(args.init, map_location=device, weights_only=False)
        load_weights(agent, ckpt["model"], strict=not args.init_partial)
        print(f"initialised from {args.init}")
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    run_dir = Path(args.log_dir) / args.run_name
    model_dir = Path(args.model_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "args": vars(args),
        "env_config": world.config,
        "worlds": [{**vars(sp), "config": sp.config(env_cfg)} for sp in specs],
        "n_actions": n_actions,
    }
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2))
    writer = SummaryWriter(str(run_dir))
    csv_file = open(run_dir / "progress.csv", "w", newline="")
    csv_writer = None

    T = args.num_steps
    batch = T * n
    mb_size = batch // args.minibatches
    num_updates = max(1, args.total_steps // batch)
    C, G, _ = world.grid_shape
    S = world.scalar_dim

    grid_buf = torch.zeros((T, n, C, G, G), dtype=torch.float16, device=device)
    scal_buf = torch.zeros((T, n, S), device=device)
    act_buf = torch.zeros((T, n, 2), device=device) if continuous else torch.zeros((T, n), dtype=torch.long, device=device)
    logp_buf = torch.zeros((T, n), device=device)
    rew_buf = torch.zeros((T, n), device=device)
    done_buf = torch.zeros((T, n), device=device)
    val_buf = torch.zeros((T, n), device=device)

    world.reset()
    next_grid = torch.from_numpy(world.l_grid).to(device)
    next_scal = torch.from_numpy(world.l_scal).to(device)
    next_done = torch.zeros(n, device=device)
    ret_rms, running_ret = RunningMeanStd(), np.zeros(n, dtype=np.float64)
    prev_u, fresh = np.zeros(n, np.float32), np.ones(n, bool)  # for --turn-penalty

    def save(tag: str, step: int) -> Path:
        path = model_dir / f"{tag}.pt"
        torch.save({"model": agent.state_dict(), "global_step": step, **meta}, path)
        return path

    def snapshot(step: int) -> None:
        tag = f"snap_{step / 1e6:06.1f}M"
        save(tag, step)
        pool.add_snapshot(agent, space, f"{args.run_name}/{tag}")

    global_step, next_save = 0, args.save_every
    next_snap = args.snapshot_every if args.snapshot_every else None
    if world.n_opp and args.snapshot_every:
        snapshot(0)  # the starting policy is the first "self" opponent
    start = time.time()
    groups_desc = ", ".join(f"{sp.name}: {sp.num_envs}x({sp.learners}L+{sp.opponents}O)" for sp in specs)
    print(
        f"run {args.run_name}: {n} learning agents, {world.n_opp} opponent rows, pool {len(pool.members)} "
        f"[{groups_desc}], batch {batch}, {num_updates} updates, device {device}",
        flush=True,
    )
    try:
        for update in range(1, num_updates + 1):
            if not args.no_anneal_lr:
                optimizer.param_groups[0]["lr"] = args.lr * (1.0 - (update - 1.0) / num_updates)
            t_roll = time.time()
            raw_reward_sum = 0.0
            l_eps_all, o_eps_all = [], []
            for t in range(T):
                grid_buf[t] = next_grid
                scal_buf[t] = next_scal
                done_buf[t] = next_done
                with torch.no_grad():
                    a, logp, _, v = agent.act(next_grid, next_scal)
                act_buf[t], logp_buf[t], val_buf[t] = a, logp, v
                opp_actions = pool.act(world, world.o_grid, world.o_scal) if world.n_opp else None
                a_np = a.cpu().numpy()
                env_act = space.to_env(a_np, world.l_scal)
                if args.turn_penalty:
                    u = space.table[a_np, 0] if not continuous else a_np[:, 0]
                    if space.mode == "heading":  # express as a fraction of the max turn
                        u = np.clip(u * np.pi / (space.step_turn * world.l_scal[:, 7] + 1e-6), -1, 1)
                    turn_pen = np.where(fresh, 0.0, args.turn_penalty * np.abs(u - prev_u))
                    prev_u = u
                l_eps, o_eps = world.step(env_act, opp_actions)
                pool.record_learner(l_eps)
                pool.record_opponents(o_eps)
                l_eps_all += l_eps
                o_eps_all += o_eps
                done = np.logical_or(world.l_term, world.l_trunc)
                raw_reward_sum += float(world.l_rew.sum())
                rew = world.l_rew - turn_pen if args.turn_penalty else world.l_rew
                fresh = done
                running_ret = running_ret * args.gamma + rew
                ret_rms.update(running_ret)
                running_ret[done] = 0.0
                norm_rew = np.clip(rew / np.sqrt(ret_rms.var + 1e-8), -10, 10)
                rew_buf[t] = torch.from_numpy(norm_rew.astype(np.float32)).to(device)
                next_grid = torch.from_numpy(world.l_grid).to(device)
                next_scal = torch.from_numpy(world.l_scal).to(device)
                next_done = torch.from_numpy(done.astype(np.float32)).to(device)
            global_step += batch
            t_roll = time.time() - t_roll

            # GAE
            t_learn = time.time()
            with torch.no_grad():
                next_value = agent.value(next_grid, next_scal)
                adv = torch.zeros_like(rew_buf)
                last = torch.zeros(n, device=device)
                for t in reversed(range(T)):
                    if t == T - 1:
                        nonterm, next_v = 1.0 - next_done, next_value
                    else:
                        nonterm, next_v = 1.0 - done_buf[t + 1], val_buf[t + 1]
                    delta = rew_buf[t] + args.gamma * next_v * nonterm - val_buf[t]
                    last = delta + args.gamma * args.gae_lambda * nonterm * last
                    adv[t] = last
                returns = adv + val_buf

            b_grid = grid_buf.reshape(batch, C, G, G)
            b_scal = scal_buf.reshape(batch, S)
            b_act = act_buf.reshape(batch, 2) if continuous else act_buf.reshape(-1)
            b_logp = logp_buf.reshape(-1)
            b_adv, b_ret, b_val = adv.reshape(-1), returns.reshape(-1), val_buf.reshape(-1)

            clipfracs, approx_kl = [], torch.tensor(0.0)
            for _ in range(args.epochs):
                perm = torch.randperm(batch, device=device)
                for s in range(0, batch, mb_size):
                    idx = perm[s : s + mb_size]
                    _, new_logp, ent, new_v = agent.act(b_grid[idx].float(), b_scal[idx], b_act[idx])
                    logratio = new_logp - b_logp[idx]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1) - logratio).mean()
                        clipfracs.append(((ratio - 1.0).abs() > args.clip).float().mean().item())
                    mb_adv = b_adv[idx]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    pg_loss = torch.max(-mb_adv * ratio, -mb_adv * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
                    v_loss = 0.5 * ((new_v - b_ret[idx]) ** 2).mean()
                    ent_loss = ent.mean()
                    loss = pg_loss - args.ent_coef * ent_loss + args.vf_coef * v_loss
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                    optimizer.step()
            t_learn = time.time() - t_learn

            # ---- logging
            y_pred, y_true = b_val.cpu().numpy(), b_ret.cpu().numpy()
            var_y = np.var(y_true)
            explained_var = float("nan") if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
            keys = ("return", "length", "max_mass", "died", "kills", "cause", "group", "turn_flips", "turn_abs")
            eps = {k: np.array([e[k] for e in l_eps_all]) for k in keys}
            opp_returns = np.array([e["return"] for e in o_eps_all])
            mass_now = np.exp(5.0 * world.l_scal[:, 0])
            elapsed = time.time() - start
            row = {
                "global_step": global_step,
                "minutes": elapsed / 60,
                "sps": int(global_step / elapsed),
                "episodes": len(eps["return"]),
                "ep_return": float(np.mean(eps["return"])) if len(eps["return"]) else float("nan"),
                "ep_length": float(np.mean(eps["length"])) if len(eps["return"]) else float("nan"),
                "ep_max_mass": float(np.mean(eps["max_mass"])) if len(eps["return"]) else float("nan"),
                "ep_died": float(np.mean(eps["died"])) if len(eps["return"]) else float("nan"),
                "ep_kills": float(np.mean(eps["kills"])) if len(eps["return"]) else float("nan"),
                "ep_death_wall": float(np.mean(eps["cause"] == 1)) if len(eps["return"]) else float("nan"),
                "ep_death_snake": float(np.mean(eps["cause"] == 2)) if len(eps["return"]) else float("nan"),
                "ep_turn_flips": float(np.mean(eps["turn_flips"])) if len(eps["return"]) else float("nan"),
                "ep_turn_abs": float(np.mean(eps["turn_abs"])) if len(eps["return"]) else float("nan"),
                "mass_now_mean": float(mass_now.mean()),
                "opp_ep_return": float(np.mean(opp_returns)) if len(opp_returns) else float("nan"),
                "reward_per_step": raw_reward_sum / batch,
                "pg_loss": pg_loss.item(),
                "v_loss": v_loss.item(),
                "entropy": ent_loss.item(),
                "approx_kl": approx_kl.item(),
                "clipfrac": float(np.mean(clipfracs)),
                "explained_var": explained_var,
                "lr": optimizer.param_groups[0]["lr"],
                "t_rollout": t_roll,
                "t_learn": t_learn,
            }
            if len(gnames) > 1:
                for gi, gname in enumerate(gnames):
                    m = eps["group"] == gi if len(eps["return"]) else np.zeros(0, bool)
                    for key, col in (("return", "return"), ("max_mass", "max_mass"), ("died", "died")):
                        row[f"{gname}/ep_{key}"] = float(np.mean(eps[col][m])) if m.any() else float("nan")
                    row[f"{gname}/ep_death_wall"] = float(np.mean(eps["cause"][m] == 1)) if m.any() else float("nan")
            if world.n_opp:
                row["pool_size"] = len(pool.members)
                for name, share, prob, _ in pool.summary():
                    writer.add_scalar(f"pool_share/{name}", share, global_step)
                    writer.add_scalar(f"pool_prob/{name}", prob, global_step)
            for k, v in row.items():
                if k != "global_step":
                    writer.add_scalar(k, v, global_step)
            if csv_writer is None:
                csv_writer = csv.DictWriter(csv_file, fieldnames=list(row), extrasaction="ignore")
                csv_writer.writeheader()
            csv_writer.writerow(row)
            csv_file.flush()
            if update % 10 == 0 or update == 1:
                print(
                    f"[{args.run_name}] step {global_step / 1e6:7.2f}M  sps {row['sps']:6d}  "
                    f"ret {row['ep_return']:8.2f}  len {row['ep_length']:7.1f}  maxmass {row['ep_max_mass']:7.1f}  "
                    f"died {row['ep_died']:.2f} (wall {row['ep_death_wall']:.2f})  mass_now {row['mass_now_mean']:7.1f}  ent {row['entropy']:.2f}  "
                    f"kl {row['approx_kl']:.4f}  ev {explained_var:.2f}",
                    flush=True,
                )

            if update % 50 == 0 and world.n_opp:
                top = sorted(pool.summary(), key=lambda x: -x[2])[:8]
                print("  pool: " + "  ".join(f"{nm} s={sh:.2f} p={pr:.2f}" for nm, sh, pr, _ in top), flush=True)
            if len(gnames) > 1 and (update % 10 == 0 or update == 1):
                print(
                    "  " + "  ".join(
                        f"{g}: ret {row[g + '/ep_return']:.0f} mm {row[g + '/ep_max_mass']:.0f} wall {row[g + '/ep_death_wall']:.2f}"
                        for g in gnames
                    ),
                    flush=True,
                )
            if next_snap is not None and world.n_opp and global_step >= next_snap:
                snapshot(global_step)
                next_snap += args.snapshot_every
            if global_step >= next_save:
                save(f"step_{global_step // 1_000_000:04d}M", global_step)
                next_save += args.save_every
            if args.max_minutes is not None and elapsed / 60 >= args.max_minutes:
                print(f"time limit reached after {elapsed / 60:.1f} min", flush=True)
                break
    except KeyboardInterrupt:
        print("interrupted", flush=True)
    finally:
        path = save("final", global_step)
        print(f"saved {path}", flush=True)
        writer.close()
        csv_file.close()
        world.close()


if __name__ == "__main__":
    main()
