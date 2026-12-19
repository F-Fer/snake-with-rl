"""PPO (CleanRL-style, single file) on the slither env's vector observations.

    python training/ppo.py --run-name base --total-steps 50_000_000
    python training/ppo.py --run-name dense --env arena_radius=1500 --env num_bots=10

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
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE", help="env config override")
    p.add_argument("--init", default=None, help="checkpoint to start from (weights only)")
    p.add_argument(
        "--opponent", default=None, help="frozen policy (checkpoint or 'autopilot') for the last --opponents-per-env agents"
    )
    p.add_argument("--opponents-per-env", type=int, default=0, help="agents per world controlled by --opponent")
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
    from model import Agent
    from slither_env import SlitherVecEnv, discrete_actions

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env_cfg = parse_env_overrides(args.env)
    env = SlitherVecEnv(args.num_envs, seed=args.seed, **env_cfg)
    per_env = int(env.config["num_agents"])
    k_opp = args.opponents_per_env
    if k_opp and (not args.opponent or k_opp >= per_env):
        raise SystemExit("--opponents-per-env needs --opponent and must be < num_agents")
    slot = np.arange(env.num_agents) % per_env
    learn_idx, opp_idx = np.where(slot < per_env - k_opp)[0], np.where(slot >= per_env - k_opp)[0]
    n = len(learn_idx)
    opp_act = None
    if k_opp:
        from evaluate import load_policy

        opp_act, _ = load_policy(args.opponent, device, greedy=False)

        class OppView:  # env-like view of the opponent rows, for baseline policies
            num_agents = len(opp_idx)

            @staticmethod
            def autopilot_actions():
                return env.autopilot_actions()[opp_idx]

        opp_view = OppView()

    def learner(x):
        return x[learn_idx] if k_opp else x
    table = discrete_actions(args.n_dirs, boost=not args.no_boost)
    n_actions = len(table)
    agent = Agent(env.grid_shape, env.scalar_dim, n_actions).to(device)
    if args.init:
        ckpt = torch.load(args.init, map_location=device)
        agent.load_state_dict(ckpt["model"])
        print(f"initialised from {args.init}")
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    run_dir = Path(args.log_dir) / args.run_name
    model_dir = Path(args.model_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    meta = {"args": vars(args), "env_config": env.config, "n_actions": n_actions}
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2))
    writer = SummaryWriter(str(run_dir))
    csv_file = open(run_dir / "progress.csv", "w", newline="")
    csv_writer = None

    T = args.num_steps
    batch = T * n
    mb_size = batch // args.minibatches
    num_updates = max(1, args.total_steps // batch)
    C, G, _ = env.grid_shape
    S = env.scalar_dim

    grid_buf = torch.zeros((T, n, C, G, G), dtype=torch.float16, device=device)
    scal_buf = torch.zeros((T, n, S), device=device)
    act_buf = torch.zeros((T, n), dtype=torch.long, device=device)
    logp_buf = torch.zeros((T, n), device=device)
    rew_buf = torch.zeros((T, n), device=device)
    done_buf = torch.zeros((T, n), device=device)
    val_buf = torch.zeros((T, n), device=device)

    grid_all, scal_all = env.reset()
    next_grid = torch.from_numpy(learner(grid_all)).to(device)
    next_scal = torch.from_numpy(learner(scal_all)).to(device)
    next_done = torch.zeros(n, device=device)
    ret_rms, running_ret = RunningMeanStd(), np.zeros(n, dtype=np.float64)

    def save(tag: str, step: int) -> Path:
        path = model_dir / f"{tag}.pt"
        torch.save({"model": agent.state_dict(), "global_step": step, **meta}, path)
        return path

    global_step, next_save = 0, args.save_every
    start = time.time()
    print(
        f"run {args.run_name}: {n} learning agents ({len(opp_idx) if k_opp else 0} opponents), batch {batch}, "
        f"{num_updates} updates, device {device}",
        flush=True,
    )
    try:
        for update in range(1, num_updates + 1):
            if not args.no_anneal_lr:
                optimizer.param_groups[0]["lr"] = args.lr * (1.0 - (update - 1.0) / num_updates)
            t_roll = time.time()
            raw_reward_sum = 0.0
            for t in range(T):
                grid_buf[t] = next_grid
                scal_buf[t] = next_scal
                done_buf[t] = next_done
                with torch.no_grad():
                    a, logp, _, v = agent.act(next_grid, next_scal)
                act_buf[t], logp_buf[t], val_buf[t] = a, logp, v
                if k_opp:
                    actions = np.empty((env.num_agents, 2), np.float32)
                    actions[learn_idx] = table[a.cpu().numpy()]
                    actions[opp_idx] = opp_act(opp_view, grid_all[opp_idx], scal_all[opp_idx])
                else:
                    actions = table[a.cpu().numpy()]
                grid_all, scal_all, rew_all, term_all, trunc_all = env.step(actions)
                rew, term, trunc = learner(rew_all), learner(term_all), learner(trunc_all)
                done = np.logical_or(term, trunc)
                raw_reward_sum += float(rew.sum())
                running_ret = running_ret * args.gamma + rew
                ret_rms.update(running_ret)
                running_ret[done] = 0.0
                norm_rew = np.clip(rew / np.sqrt(ret_rms.var + 1e-8), -10, 10)
                rew_buf[t] = torch.from_numpy(norm_rew.astype(np.float32)).to(device)
                next_grid = torch.from_numpy(learner(grid_all)).to(device)
                next_scal = torch.from_numpy(learner(scal_all)).to(device)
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
            b_act, b_logp = act_buf.reshape(-1), logp_buf.reshape(-1)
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
            all_eps = env.drain_episodes()
            is_learner = (all_eps["agent"] % per_env) < per_env - k_opp
            eps = {key: val[is_learner] for key, val in all_eps.items()}
            opp_returns = all_eps["return"][~is_learner]
            mass_now = np.exp(5.0 * next_scal[:, 0].cpu().numpy())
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
            for k, v in row.items():
                if k != "global_step":
                    writer.add_scalar(k, v, global_step)
            if csv_writer is None:
                csv_writer = csv.DictWriter(csv_file, fieldnames=list(row))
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


if __name__ == "__main__":
    main()
