//! How the world evolves over a long run with autopilot-driven agents:
//! `cargo run --release --example world_stats [steps] [key=value ...]`.
//! Prints bot mass distribution, food and death counters, to check stationarity.

use slither_sim::{Config, VecEnv, OBS_SCALARS};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let steps: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(20000);
    let mut cfg = Config::default();
    for kv in args.iter().skip(2) {
        let (k, v) = kv.split_once('=').expect("key=value");
        cfg.set(k, v.parse().unwrap()).unwrap();
    }
    let mut env = VecEnv::new(32, cfg, 1).unwrap();
    let n = env.num_agents();
    let mut grid = vec![0.0f32; n * env.grid_len()];
    let mut sc = vec![0.0f32; n * OBS_SCALARS];
    let (mut r, mut te, mut tr) = (vec![0.0f32; n], vec![0u8; n], vec![0u8; n]);
    let mut act = vec![0.0f32; n * 2];
    env.reset(1, &mut grid, &mut sc);
    println!("{:>7} {:>8} {:>8} {:>8} {:>7} {:>6} | {:>9} {:>9} {:>9} | {:>9} {:>9}", "step", "bot_mean", "bot_med", "bot_max", "food", "edge", "bot_wall", "bot_snake", "bot_age", "ag_wall", "ag_snake");
    for t in 1..=steps {
        env.autopilot_actions(&mut act);
        env.step(&act, &mut grid, &mut sc, &mut r, &mut te, &mut tr);
        if t % (steps / 10).max(1) == 0 {
            let mut masses: Vec<f32> = env.games.iter().flat_map(|g| g.snakes[g.num_agents()..].iter().filter(|s| s.alive).map(|s| s.mass)).collect();
            masses.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mean = masses.iter().sum::<f32>() / masses.len().max(1) as f32;
            let food: usize = env.games.iter().map(|g| g.food_count()).sum::<usize>() / env.games.len();
            // Food mass in the outer ring (last 10% of the radius) relative to a uniform spread.
            let rr = env.cfg.arena_radius;
            let (mut outer, mut total) = (0.0f32, 0.0f32);
            for g in &env.games {
                for f in g.food_iter() {
                    total += f.value;
                    if f.pos.len() > 0.9 * rr {
                        outer += f.value;
                    }
                }
            }
            let edge_ratio = (outer / total) / (1.0 - 0.81);
            let s = env.stats();
            println!("{t:>7} {mean:>8.1} {:>8.1} {:>8.1} {food:>7} {edge_ratio:>6.2} | {:>9} {:>9} {:>9} | {:>9} {:>9}", masses[masses.len() / 2], masses[masses.len() - 1], s.bot_deaths_wall, s.bot_deaths_snake, s.bot_deaths_age, s.agent_deaths_wall, s.agent_deaths_snake);
        }
    }
}
