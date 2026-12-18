use std::time::Instant;
use slither_sim::{Config, Game, OBS_CHANNELS, OBS_SCALARS};
fn main() {
    let cfg = Config::default();
    let g_len = OBS_CHANNELS * cfg.grid_size * cfg.grid_size;
    let mut game = Game::new(cfg.clone(), 1);
    let (mut r, mut te, mut tr) = (vec![0.0], vec![0u8], vec![0u8]);
    let mut grid = vec![0.0; g_len];
    let mut sc = vec![0.0; OBS_SCALARS];
    let n = 20000;
    let mut t_step = 0.0; let mut t_obs = 0.0;
    for t in 0..n {
        let a = [((t as f32) * 0.05).sin(), 0.0];
        let s = Instant::now(); game.step(&a, &mut r, &mut te, &mut tr); t_step += s.elapsed().as_secs_f64();
        let s = Instant::now(); game.write_obs(0, &mut grid, &mut sc); t_obs += s.elapsed().as_secs_f64();
    }
    let body: usize = game.snakes.iter().map(|s| s.body.len()).sum();
    println!("step {:.1} us, obs {:.1} us  (food {}, body pts {})", t_step / n as f64 * 1e6, t_obs / n as f64 * 1e6, game.food_count(), body);
}
