//! Throughput benchmark: `cargo run --release --example bench [num_envs] [seconds]`.
//! Agents take random-ish actions; observations are written every step.

use std::time::Instant;

use slither_sim::{Config, OBS_SCALARS, VecEnv};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let num_envs: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(64);
    let secs: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5.0);

    let cfg = Config::default();
    let mut env = VecEnv::new(num_envs, cfg.clone(), 0).unwrap();
    let n = env.num_agents();
    let mut grid = vec![0.0f32; n * env.grid_len()];
    let mut scalars = vec![0.0f32; n * OBS_SCALARS];
    let mut rewards = vec![0.0f32; n];
    let mut term = vec![0u8; n];
    let mut trunc = vec![0u8; n];
    let mut actions = vec![0.0f32; n * 2];
    env.reset(0, &mut grid, &mut scalars);

    let mut steps = 0u64;
    let mut t = 0u32;
    let start = Instant::now();
    while start.elapsed().as_secs_f64() < secs {
        for (i, a) in actions.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            a[0] = ((t as f32) * 0.05 + i as f32).sin();
            a[1] = (t / 20 + i as u32).is_multiple_of(5) as u8 as f32;
        }
        env.step(&actions, &mut grid, &mut scalars, &mut rewards, &mut term, &mut trunc);
        steps += 1;
        t += 1;
    }
    let el = start.elapsed().as_secs_f64();
    let eps = env.drain_episodes();
    let agent_steps = steps as f64 * n as f64;
    println!(
        "{num_envs} envs x {} agent(s), {} bots, frame_skip {}: {:.0} agent-steps/s ({:.0} sim ticks/s per env-thread-equivalent), {} episodes finished",
        cfg.num_agents,
        cfg.num_bots,
        cfg.frame_skip,
        agent_steps / el,
        steps as f64 * num_envs as f64 * cfg.frame_skip as f64 / el,
        eps.len()
    );
}
