# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A slither.io-style simulator in Rust with PyO3 bindings, for training RL agents. Roadmap: environment (current) → PPO on vector observations → calibrating constants against the real game. The old Python/pygame env and training code live only at the git tag `legacy-python`.

## Commands

The Rust toolchain is in `~/.cargo/bin`, which may not be on `PATH` (`export PATH=$HOME/.cargo/bin:$PATH`).

```bash
cargo test                          # Rust rule tests (tests/rules.rs) + unit tests; debug build also checks grid invariants
cargo test --release <name>         # single test
cargo clippy --all-targets          # keep at zero warnings
cargo run --release --example bench -- <num_envs> <seconds>
cargo run --release --example profile_parts   # µs per Game::step vs write_obs

# Python extension: must be rebuilt after every Rust change.
# conda's CONDA_PREFIX makes maturin install into conda base, so pin the venv explicitly:
env -u CONDA_PREFIX VIRTUAL_ENV=$PWD/.venv .venv/bin/maturin develop --release --uv
.venv/bin/python -m pytest tests -q            # Python tests (tests/test_env.py)
SDL_VIDEODRIVER=dummy .venv/bin/python -m slither_env.viewer --save shot.png --frames 300   # headless screenshot
```

`.venv` uses Python 3.13 and already has torch (CUDA). Avoid `uv sync`: it would remove packages not in the lockfile.

## Architecture

- `src/config.rs`: every tunable constant, declared once through the `config!` macro. The macro generates `Default`, the by-name `set` used by Python kwargs, and `items`. Add new knobs there; Python picks them up automatically.
- `src/game.rs`: one `Game`. This holds the rules, the bot heuristic (`bot_target`) and observation encoding (`write_obs`).
  - Snakes `0..num_agents` are learner-controlled; the rest are bots.
  - `step` runs `frame_skip` calls of `tick_once`. Each tick: bots decide, everything moves, collisions are found and then applied together, snakes eat, food is topped up, rewards are added, bots respawn.
  - Agents reset inside `step`. Bots respawn after `bot_respawn_delay` ticks.
- `src/grid.rs`: `BucketGrid` is a spatial index that's updated in place, never rebuilt. This is the key performance decision: rebuilding per tick was about 18× slower. Food and body points never move once placed, so the grid has to stay in sync by hand:
  - `move_snake` inserts the new points behind the head and removes the dropped tail points.
  - `kill` and `remove_body` remove a whole body; `spawn_at` inserts one.
  - Heads are **not** in the grid. Code that needs heads (collisions, observations, bots) loops over `snakes` directly.
  - `Game::check_invariants` checks the grid is in sync; the determinism test calls it.
- `src/vec_env.rs`: `VecEnv` steps many games in parallel with rayon, writing into flat buffers the caller owns. Buffers are agent-major: game `e` owns rows `[e*A, (e+1)*A)`.
- `src/python.rs` (feature `python`, enabled only by maturin through `pyproject.toml`, so `cargo test` never links Python): the `slither_env._sim.SlitherVec` class. It writes into numpy arrays in place and releases the GIL with `py.detach`.
- `python/slither_env/`: `SlitherVecEnv` (numpy wrapper owning the buffers), `discrete_actions` (index → (steer, boost) table), and `viewer.py` (pygame debug viewer).

- `training/` contains plain scripts, not a package. They import each other via `sys.path`.
  - `ppo.py`: single-file PPO. It writes `logs/<run>/{progress.csv,config.json}` and TensorBoard events, and saves checkpoints to `models/<run>/`. Checkpoints embed the args, the world specs, and as `env_config` the first world group's config (what `evaluate.py` uses by default).
    - `--worlds <preset>` / `--world name:envs:learners:opponents[:k=v,..]` (`worlds.py`): several `SlitherVecEnv` groups with different configs, stepped concurrently as one batch. Learner rows of all groups are concatenated; opponent rows go to the pool.
    - `--pool` (`league.py`): opponent rows are each assigned a frozen member (checkpoint, glob, or `autopilot`), re-sampled when that snake's episode ends. `--snapshot-every` adds learner snapshots; sampling mixes the newest snapshot (`--self-frac`), uniform, and PFSP on each member's mass share vs the learner.
    - Legacy `--opponent X --opponents-per-env K` still works: a single world whose last K agents per game use X.
  - `eval_suite.py`: the standard check for a candidate: bot world, 2v2 head-to-heads in the 4-agent world (vs3b and gen2b are held out of all league pools), and the crowded `gauntlet.py` (4 candidate snakes + 8-policy panel). Appends to `results/suite.jsonl`.
    `--zoom-only-candidate` (and `versus.py --no-zoom-b`) give zoom only to the candidate via `SlitherVecEnv.set_zoom_off(mask)`, so fixed-view policies keep the view they were trained with.
  - `evaluate.py`: averages the first episode of each agent; `load_policy` loads both checkpoints and baselines.
  - `versus.py` (`run_versus`): head-to-head in shared worlds.
  - `round_robin.py`: all pairs. It's resumable from its JSONL and writes a mass-share matrix to `results/round_robin.md`.
  - `record.py`: mp4 export via the viewer's `draw`.
  - `plot_curves.py`: learning curves.

World stationarity matters for RL:
- Without bot lifespans (`bot_mean_lifetime`) and reset warm-up (`warmup_steps`), long-running worlds drift: bots grow without limit and crash into walls. A policy trained there then looks broken when evaluated in a fresh world.
- `cargo run --release --example world_stats` prints bot mass and death causes over time. Use it after changing bot behaviour or spawning.

Lessons from the first training runs (Dec 2026):
- **Pure self-play hurt.** Starting from a bot-trained policy and continuing with pure self-play made it worse head-to-head against that starting policy.
- **Frozen opponents helped.** Training against frozen copies of an earlier policy made the learner clearly better than it.
- **Watch for exploits of the scripted bots.** One example: edge farming happened when bots avoided the arena edge, leaving food there. Check `evaluate.py`'s `edge_time` and death causes after changing bot behaviour.

Lessons from the league runs (Dec 21; `results/REPORT_league.md`, `results/` is gitignored):
- **2v2 mass shares are noisy:** about ±0.035 (1σ) at 128–192 envs, because snakes in one world are correlated. Differences under ~0.07 are inconclusive.
- **Zig-zag is learned:** discrete policies flip turn direction on ~45% of steps even greedily. The continuous head acting greedily flips on 13%.
- **PFSP on mass share is nearly uniform:** member shares stay in 0.4–0.5, so share² weights barely differ.
- **The bot-world `ep_*` values in the training log are biased low:** only short episodes finish within one update. Use `eval_suite.py`.

Conventions:
- **Determinism:** each game has its own seeded `Rng` (SplitMix64). Never use thread-local or global randomness in the sim.
- **Observations:** observation grids are heading-aligned (forward = row 0, left = column 0).
- **Changing the observation layout:** if you change channels or scalars, update `OBS_CHANNELS`/`OBS_SCALARS` and the `CH_*` constants in `game.rs`, plus `CHANNEL_NAMES`/`SCALAR_NAMES` in `python/slither_env/env.py`.
- **Old checkpoints stay usable:** append new scalars at the end. `load_policy` and the pool feed a checkpoint only as many scalars as it was trained with (`model.scalar_dim_of`), and `model.load_weights` zero-pads the input layer for `--init`. Checkpoints from before 2026-12-20 use 8 scalars; current ones use 10.
- **GPU memory:** two concurrent training runs fill the 8 GB card; run evaluations with `CUDA_VISIBLE_DEVICES=` (CPU) meanwhile.
