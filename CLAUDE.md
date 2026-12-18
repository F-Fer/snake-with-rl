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

Conventions:
- **Determinism:** each game has its own seeded `Rng` (SplitMix64). Never use thread-local or global randomness in the sim.
- **Observations:** observation grids are heading-aligned (forward = row 0, left = column 0).
- **Changing the observation layout:** if you change channels or scalars, update `OBS_CHANNELS`/`OBS_SCALARS` and the `CH_*` constants in `game.rs`, plus `CHANNEL_NAMES`/`SCALAR_NAMES` in `python/slither_env/env.py`.
