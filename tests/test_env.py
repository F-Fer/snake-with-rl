import numpy as np
import pytest

from slither_env import OBS_CHANNELS, OBS_SCALARS, SlitherVecEnv, default_config, discrete_actions


def rollout(env: SlitherVecEnv, steps: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    table = discrete_actions()
    out = []
    for _ in range(steps):
        a = table[rng.integers(len(table), size=env.num_agents)]
        g, s, r, te, tr = env.step(a)
        out.append((g.copy(), s.copy(), r.copy(), te.copy(), tr.copy()))
    return out


def test_shapes_and_dtypes():
    env = SlitherVecEnv(3, seed=1, num_agents=2, grid_size=32)
    g, s = env.reset()
    assert env.num_agents == 6
    assert g.shape == (6, OBS_CHANNELS, 32, 32) and g.dtype == np.float32
    assert s.shape == (6, OBS_SCALARS) and s.dtype == np.float32
    g, s, r, te, tr = env.step(np.zeros((6, 2), dtype=np.float32))
    assert r.shape == te.shape == tr.shape == (6,)


def test_observations_are_finite_and_informative():
    env = SlitherVecEnv(4, seed=0)
    env.reset()
    for g, s, *_ in rollout(env, 200):
        assert np.isfinite(g).all() and np.isfinite(s).all()
    assert (g[:, 0] > 0).any(), "no food visible"
    assert (g[:, 1] > 0).any(), "own body not visible"


def test_deterministic_given_seed():
    def run():
        env = SlitherVecEnv(2, seed=5)
        env.reset()
        return rollout(env, 300)

    a, b = run(), run()
    for x, y in zip(a, b):
        for u, v in zip(x, y):
            np.testing.assert_array_equal(u, v)


def test_reset_restores_initial_state():
    env = SlitherVecEnv(2, seed=3)
    g0 = env.reset()[0].copy()
    rollout(env, 50)
    np.testing.assert_array_equal(env.reset()[0], g0)


def test_episodes_finish_and_report():
    env = SlitherVecEnv(2, seed=0, max_episode_steps=50)
    env.reset()
    steps = rollout(env, 120)
    eps = env.drain_episodes()
    assert len(eps["return"]) >= 4
    assert set(eps) >= {"agent", "return", "length", "max_mass", "kills", "died"}
    assert (eps["length"] <= 50).all()
    n_done = sum(int(te.sum() + tr.sum()) for *_, te, tr in steps)
    assert n_done == len(eps["return"])


def test_config_validation():
    assert default_config()["num_bots"] >= 0
    with pytest.raises(ValueError):
        SlitherVecEnv(1, not_a_key=1.0)
    with pytest.raises(ValueError):
        SlitherVecEnv(1, num_agents=0)
    env = SlitherVecEnv(1)
    with pytest.raises(ValueError):
        env.step(np.zeros((2, 2), dtype=np.float32))


def test_discrete_actions_table():
    t = discrete_actions(8, boost=True)
    assert t.shape == (16, 2)
    assert t[0, 0] == 0.0 and t[0, 1] == 0.0
    assert np.all(np.abs(t[:, 0]) <= 1.0)
    assert t[8:, 1].min() == 1.0


def test_death_causes_and_stats():
    env = SlitherVecEnv(4, seed=0, warmup_steps=200)
    env.reset()
    rollout(env, 400)
    eps = env.drain_episodes()
    assert set(np.unique(eps["cause"])) <= {0, 1, 2}
    assert ((eps["cause"] > 0) == eps["died"]).all()
    st = env.stats()
    assert st["agent_deaths_wall"] + st["agent_deaths_snake"] == int(eps["died"].sum())


def test_autopilot_beats_random():
    def mean_reward(policy):
        env = SlitherVecEnv(8, seed=1, warmup_steps=500)
        g, s = env.reset()
        table = discrete_actions()
        rng = np.random.default_rng(0)
        total = 0.0
        for _ in range(500):
            a = env.autopilot_actions() if policy == "auto" else table[rng.integers(len(table), size=env.num_agents)]
            total += env.step(a)[2].sum()
        return total

    assert mean_reward("auto") > mean_reward("random") + 50
