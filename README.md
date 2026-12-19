# slither-rl

A fast slither.io-style simulator for reinforcement learning, written in Rust with Python bindings.

The goal is an agent that plays slither.io. The plan:

1. **Environment** (this stage): a fast multi-snake simulation with the game's core rules.
2. **Vector-observation RL**: PPO on an egocentric grid plus scalar features. No pixels: the real game's client keeps its state in JavaScript, so the same observation can be built there later.
3. **Calibration** of speeds, turn rates and mass costs against the real game.

The previous Python/pygame version is kept at the git tag `legacy-python`.

## Rules

- The arena is circular. Touching its edge kills you.
- Touching **any part of another snake** with your head kills you, whatever the sizes. Two heads touching kill both. Snakes never collide with themselves.
- Dead snakes turn into food along their body.
- **Boost** is faster, costs mass, and drops part of that mass as food behind you.
- Bigger snakes are longer and wider, and turn more slowly.
- Scripted bots seek food and avoid other snakes and the edge. They also die of old age after a random lifetime, which keeps the world's size distribution stable, and they respawn after dying.
- On reset, the world is first simulated for `warmup_steps` steps (agents on autopilot), and then the agents respawn fresh. Episodes therefore start in a settled world, not an empty one.

All constants are in `src/config.rs` and can be overridden from Python by name.

## Setup

Requires Rust (stable) and [uv](https://docs.astral.sh/uv/).

```bash
uv venv && source .venv/bin/activate
uv pip install maturin pytest pygame
maturin develop --release --uv    # build + install the extension into .venv; rerun after Rust changes
```

If a conda environment is active, maturin refuses to run ("Both VIRTUAL_ENV and CONDA_PREFIX are set"). Run `conda deactivate` first, or prefix the command with `env -u CONDA_PREFIX`.

## Usage

```python
import numpy as np
from slither_env import SlitherVecEnv, discrete_actions

env = SlitherVecEnv(num_envs=64, seed=0, num_bots=8)        # config overrides by name
grid, scalars = env.reset()            # [N, 7, 48, 48], [N, 8]
table = discrete_actions(12)           # index -> (steer, boost)
actions = table[np.random.randint(len(table), size=env.num_agents)]
grid, scalars, rewards, terminals, truncations = env.step(actions)
env.drain_episodes()                   # stats of finished episodes
```

- **Action** per agent: `(steer, boost)`. The target heading is `heading + steer * pi`, with steer in [-1, 1]. Boost is on when `boost > 0.5`.
- **Observation**: a grid around the agent's head, rotated so forward is up. Channels: food, own body, enemy bodies, enemy heads, enemy heading (cos, sin), outside the arena. There are also 8 scalar features (see `slither_env.SCALAR_NAMES`).
- **Reward**: `reward_mass * Δmass`, minus `death_penalty` on death, plus an optional `kill_reward`.
- **Multi-agent**: `num_agents` sets how many learner-controlled snakes share each game, for self-play.
- **Auto-reset**: agents reset automatically. After a done step, the returned observation already belongs to the next episode.
- **Buffers**: the returned arrays are reused on every step. Copy them if you keep them.

Debug viewer:

```bash
python -m slither_env.viewer           # agent 0 wanders, right panel shows its observation
python -m slither_env.viewer --human   # steer with the mouse, boost with click / space
```

## Training (PPO)

`training/` holds a CleanRL-style PPO. The network is a small CNN over the grid plus an MLP over the scalars, with discrete actions (12 directions × boost on/off). The CNN runs in bf16.

```bash
python training/ppo.py --run-name base --total-steps 100_000_000                 # 1 agent + 8 bots per world
python training/ppo.py --run-name selfplay --num-envs 64 --env num_agents=4 \
    --env num_bots=6 --env arena_radius=2000 --env food_target=700           # 4 shared-policy agents per world
python training/evaluate.py --policy models/base/final.pt     # or: random | straight | autopilot
python training/ppo.py --run-name vs --init models/base/final.pt --num-envs 128 --env num_agents=4 \
    --env num_bots=6 --env arena_radius=2000 --env food_target=700 \
    --opponent models/base/final.pt --opponents-per-env 2                    # learn against frozen copies
python training/versus.py --a models/selfplay/final.pt --b models/base/final.pt   # same worlds, head-to-head
python training/round_robin.py autopilot models/base/final.pt models/vs/final.pt  # all pairs -> results/round_robin.md
python training/record.py --policy models/base/final.pt --out videos/base.mp4
python training/plot_curves.py base selfplay --out results/curves.png
tensorboard --logdir logs
```

`autopilot` is the scripted bot policy driving the agent. It's the baseline to beat.

## Development

```bash
cargo test                                   # rule tests (tests/rules.rs) + unit tests
pytest tests                                 # Python binding tests
cargo run --release --example bench -- 64 5  # throughput: 64 envs for 5 s
```
