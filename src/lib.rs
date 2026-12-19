//! slither.io-style multi-snake simulation for RL.
//!
//! - `game`: one game (rules, bots, observation encoding)
//! - `vec_env`: many games stepped in parallel into flat buffers
//! - `python` (feature "python"): PyO3 bindings, built by maturin as `slither_env._sim`

pub mod config;
pub mod game;
pub mod grid;
pub mod math;
pub mod vec_env;

pub use config::Config;
pub use game::{EpisodeStats, Game, GameStats, OBS_CHANNELS, OBS_SCALARS};
pub use vec_env::VecEnv;

#[cfg(feature = "python")]
mod python;
