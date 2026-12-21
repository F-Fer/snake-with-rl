//! Many independent games stepped in parallel (rayon), writing into flat,
//! caller-owned buffers laid out agent-major: game 0's agents first, then game 1's, ...

use rayon::prelude::*;

use crate::config::Config;
use crate::game::{EpisodeStats, Game, GameStats, OBS_CHANNELS, OBS_SCALARS};

pub struct VecEnv {
    pub games: Vec<Game>,
    pub cfg: Config,
}

impl VecEnv {
    pub fn new(num_envs: usize, cfg: Config, seed: u64) -> Result<Self, String> {
        cfg.validate()?;
        if num_envs == 0 {
            return Err("num_envs must be >= 1".into());
        }
        let games = (0..num_envs)
            .map(|e| Game::new(cfg.clone(), game_seed(seed, e)))
            .collect();
        Ok(VecEnv { games, cfg })
    }

    pub fn num_envs(&self) -> usize {
        self.games.len()
    }

    /// Total agents across all games = rows of every buffer.
    pub fn num_agents(&self) -> usize {
        self.games.len() * self.cfg.num_agents
    }

    pub fn grid_len(&self) -> usize {
        OBS_CHANNELS * self.cfg.grid_size * self.cfg.grid_size
    }

    pub fn reset(&mut self, seed: u64, grid: &mut [f32], scalars: &mut [f32]) {
        let na = self.cfg.num_agents;
        let gl = self.grid_len();
        self.games
            .par_iter_mut()
            .zip(grid.par_chunks_mut(na * gl))
            .zip(scalars.par_chunks_mut(na * OBS_SCALARS))
            .enumerate()
            .for_each(|(e, ((game, grid), scalars))| {
                game.reset(game_seed(seed, e));
                write_all_obs(game, grid, scalars, gl);
            });
    }

    /// `actions` is `[num_agents * 2]` (steer, boost) pairs.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        actions: &[f32],
        grid: &mut [f32],
        scalars: &mut [f32],
        rewards: &mut [f32],
        terminals: &mut [u8],
        truncations: &mut [u8],
    ) {
        let na = self.cfg.num_agents;
        let gl = self.grid_len();
        self.games
            .par_iter_mut()
            .zip(actions.par_chunks(na * 2))
            .zip(grid.par_chunks_mut(na * gl))
            .zip(scalars.par_chunks_mut(na * OBS_SCALARS))
            .zip(rewards.par_chunks_mut(na))
            .zip(terminals.par_chunks_mut(na))
            .zip(truncations.par_chunks_mut(na))
            .for_each(|((((((game, act), grid), scalars), rew), term), trunc)| {
                game.step(act, rew, term, trunc);
                write_all_obs(game, grid, scalars, gl);
            });
    }

    /// Scripted-bot actions for every agent, written as `(steer, boost)` pairs.
    pub fn autopilot_actions(&self, out: &mut [f32]) {
        let na = self.cfg.num_agents;
        self.games.par_iter().zip(out.par_chunks_mut(na * 2)).for_each(|(g, o)| {
            for (a, pair) in o.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                pair.copy_from_slice(&g.autopilot_action(a));
            }
        });
    }

    /// `off[row]` = true: that agent row keeps the fixed view (see `Game::zoom_off`).
    pub fn set_zoom_off(&mut self, off: &[bool]) {
        let na = self.cfg.num_agents;
        for (g, o) in self.games.iter_mut().zip(off.chunks(na)) {
            g.zoom_off = o.iter().take(64).enumerate().fold(0, |m, (a, &b)| m | (u64::from(b) << a));
        }
    }

    /// Death counters summed over all games.
    pub fn stats(&self) -> GameStats {
        let mut t = GameStats::default();
        for g in &self.games {
            let s = &g.stats;
            t.agent_deaths_wall += s.agent_deaths_wall;
            t.agent_deaths_snake += s.agent_deaths_snake;
            t.bot_deaths_wall += s.bot_deaths_wall;
            t.bot_deaths_snake += s.bot_deaths_snake;
            t.bot_deaths_age += s.bot_deaths_age;
            t.agent_kills += s.agent_kills;
        }
        t
    }

    /// Drain finished agent episodes from all games. `agent` is the global agent index.
    pub fn drain_episodes(&mut self) -> Vec<EpisodeStats> {
        let na = self.cfg.num_agents as u32;
        let mut out = Vec::new();
        for (e, g) in self.games.iter_mut().enumerate() {
            for mut st in g.finished.drain(..) {
                st.agent += e as u32 * na;
                out.push(st);
            }
        }
        out
    }
}

fn write_all_obs(game: &Game, grid: &mut [f32], scalars: &mut [f32], gl: usize) {
    for (a, (g, s)) in grid.chunks_mut(gl).zip(scalars.chunks_mut(OBS_SCALARS)).enumerate() {
        game.write_obs(a, g, s);
    }
}

fn game_seed(seed: u64, env: usize) -> u64 {
    seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(env as u64 * 0xD1B5_4A32_D192_ED03 + 1)
}
