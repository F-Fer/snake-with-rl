//! Game-rule tests on hand-built scenarios. Run with `cargo test`.

use std::f32::consts::PI;

use slither_sim::game::{CH_FOOD, CH_OWN_BODY, CH_OUTSIDE};
use slither_sim::math::Vec2;
use slither_sim::{Config, Game, OBS_CHANNELS, OBS_SCALARS};

fn quiet_cfg(num_agents: usize) -> Config {
    Config { num_agents, num_bots: 0, food_target: 0, ..Config::default() }
}

struct Out {
    rew: Vec<f32>,
    term: Vec<u8>,
    trunc: Vec<u8>,
}

fn step(g: &mut Game, actions: &[f32]) -> Out {
    let n = g.num_agents();
    let mut o = Out { rew: vec![0.0; n], term: vec![0; n], trunc: vec![0; n] };
    g.step(actions, &mut o.rew, &mut o.term, &mut o.trunc);
    o
}

fn total_food(g: &Game) -> f32 {
    g.food_iter().map(|f| f.value).sum()
}

#[test]
fn head_into_other_body_kills_regardless_of_size() {
    let mut g = Game::empty(quiet_cfg(2), 1);
    // Small snake 0 heads right, into the body of big snake 1 lying vertically at x = 20.
    g.place_snake(0, Vec2::new(0.0, 0.0), 0.0, 10.0);
    g.place_snake(1, Vec2::new(20.0, -30.0), -PI / 2.0, 10.0);
    let o = step(&mut g, &[0.0, 0.0, 0.0, 0.0]);
    assert_eq!(o.term, vec![1, 0]);
    assert!(o.rew[0] < 0.0, "death penalty expected, got {}", o.rew[0]);
    assert_eq!(g.snakes[1].ep_kills, 1);
    assert!(g.snakes[0].alive, "agent should be auto-respawned");

    // Now the *bigger* snake runs into the small one's body: it dies too.
    let mut g = Game::empty(quiet_cfg(2), 1);
    g.place_snake(0, Vec2::new(0.0, 0.0), 0.0, 500.0);
    g.place_snake(1, Vec2::new(30.0, -30.0), -PI / 2.0, 10.0);
    let o = step(&mut g, &[0.0, 0.0, 0.0, 0.0]);
    assert_eq!(o.term, vec![1, 0]);
}

#[test]
fn head_on_collision_kills_both() {
    let mut g = Game::empty(quiet_cfg(2), 1);
    g.place_snake(0, Vec2::new(-12.0, 0.0), 0.0, 10.0);
    g.place_snake(1, Vec2::new(12.0, 0.0), PI, 10.0);
    let o = step(&mut g, &[0.0, 0.0, 0.0, 0.0]);
    assert_eq!(o.term, vec![1, 1]);
}

#[test]
fn snakes_do_not_collide_with_themselves() {
    let mut g = Game::empty(quiet_cfg(1), 1);
    g.place_snake(0, Vec2::new(0.0, 0.0), 0.0, 400.0);
    for _ in 0..300 {
        let o = step(&mut g, &[1.0, 0.0]); // turn as hard as possible: tight circles
        assert_eq!(o.term[0], 0);
    }
}

#[test]
fn arena_edge_kills() {
    let cfg = quiet_cfg(1);
    let r = cfg.arena_radius;
    let mut g = Game::empty(cfg, 1);
    g.place_snake(0, Vec2::new(r - 30.0, 0.0), 0.0, 10.0);
    let mut died = false;
    for _ in 0..5 {
        died |= step(&mut g, &[0.0, 0.0]).term[0] == 1;
    }
    assert!(died);
}

#[test]
fn eating_food_grows_and_rewards() {
    let mut g = Game::empty(quiet_cfg(1), 1);
    g.place_snake(0, Vec2::new(0.0, 0.0), 0.0, 10.0);
    g.add_food(Vec2::new(15.0, 0.0), 3.0);
    let r0 = g.snakes[0].radius;
    let o = step(&mut g, &[0.0, 0.0]);
    assert!((g.snakes[0].mass - 13.0).abs() < 1e-4);
    assert!((o.rew[0] - 3.0).abs() < 1e-4);
    assert_eq!(g.food_count(), 0);
    assert!(g.snakes[0].radius > r0);
}

#[test]
fn boosting_is_faster_costs_mass_and_drops_food() {
    let cfg = quiet_cfg(1);
    let (ticks, loss, boost_speed, base_speed) =
        (10 * cfg.frame_skip, cfg.boost_mass_loss, cfg.boost_speed, cfg.base_speed);
    let mut g = Game::empty(cfg.clone(), 1);
    g.place_snake(0, Vec2::new(0.0, 0.0), 0.0, 50.0);
    let mut reward = 0.0;
    for _ in 0..10 {
        reward += step(&mut g, &[0.0, 1.0]).rew[0];
    }
    let s = &g.snakes[0];
    assert!((s.mass - (50.0 - loss * ticks as f32)).abs() < 1e-3);
    assert!((s.head.x - boost_speed * ticks as f32).abs() < 1e-2);
    assert!(reward < 0.0);
    assert!(g.food_count() > 0);

    // At the minimum mass boosting does nothing.
    let mut g = Game::empty(cfg.clone(), 1);
    g.place_snake(0, Vec2::new(0.0, 0.0), 0.0, cfg.min_boost_mass);
    for _ in 0..10 {
        step(&mut g, &[0.0, 1.0]);
    }
    assert_eq!(g.snakes[0].mass, cfg.min_boost_mass);
    assert!((g.snakes[0].head.x - base_speed * ticks as f32).abs() < 1e-2);
}

#[test]
fn dead_snakes_turn_into_food() {
    let cfg = quiet_cfg(2);
    let frac = cfg.death_food_fraction;
    let mut g = Game::empty(cfg, 1);
    g.place_snake(0, Vec2::new(0.0, 0.0), 0.0, 200.0);
    g.place_snake(1, Vec2::new(40.0, -60.0), -PI / 2.0, 200.0);
    step(&mut g, &[0.0, 0.0, 0.0, 0.0]);
    let dropped = total_food(&g);
    assert!((dropped - frac * 200.0).abs() < 1.0, "dropped {dropped}");
}

#[test]
fn truncation_after_max_steps() {
    let cfg = Config { max_episode_steps: 5, ..quiet_cfg(1) };
    let mut g = Game::empty(cfg, 1);
    g.place_snake(0, Vec2::new(0.0, 0.0), 0.0, 10.0);
    for i in 1..=5 {
        let o = step(&mut g, &[0.0, 0.0]);
        assert_eq!(o.term[0], 0);
        assert_eq!(o.trunc[0], (i == 5) as u8);
    }
    assert_eq!(g.finished.len(), 1);
    assert!(!g.finished[0].died);
}

#[test]
fn same_seed_same_trajectory() {
    let run = |seed: u64| {
        let mut g = Game::new(Config { num_agents: 2, ..Config::default() }, seed);
        for t in 0..400 {
            let a = [((t as f32) * 0.37).sin(), (t % 7 == 0) as u8 as f32, ((t as f32) * 0.11).cos(), 0.0];
            step(&mut g, &a);
            g.check_invariants().unwrap();
        }
        g.state_hash()
    };
    assert_eq!(run(7), run(7));
    assert_ne!(run(7), run(8));
}

#[test]
fn observation_is_egocentric() {
    let cfg = quiet_cfg(1);
    let gsz = cfg.grid_size;
    let mut g = Game::empty(cfg, 1);
    // Heading "north" (+y) to check rotation: own body must still appear below centre.
    g.place_snake(0, Vec2::new(0.0, 0.0), PI / 2.0, 50.0);
    g.add_food(Vec2::new(0.0, 200.0), 1.0); // ahead
    let mut grid = vec![0.0; OBS_CHANNELS * gsz * gsz];
    let mut sc = vec![0.0; OBS_SCALARS];
    g.write_obs(0, &mut grid, &mut sc);
    let plane = gsz * gsz;
    let rows_with = |ch: usize| -> Vec<usize> {
        (0..gsz).filter(|r| (0..gsz).any(|c| grid[ch * plane + r * gsz + c] > 0.0)).collect()
    };
    let body_rows = rows_with(CH_OWN_BODY);
    assert!(!body_rows.is_empty() && body_rows.iter().all(|&r| r >= gsz / 2), "{body_rows:?}");
    let food_rows = rows_with(CH_FOOD);
    assert!(food_rows.len() == 1 && food_rows[0] < gsz / 2, "{food_rows:?}");
    // Centre of the arena: nothing outside the wall is visible.
    assert!(rows_with(CH_OUTSIDE).is_empty());
    assert!(sc.iter().all(|v| v.is_finite()));
}

#[test]
fn bots_survive_a_while_and_eat() {
    let cfg = Config { num_agents: 1, num_bots: 10, ..Config::default() };
    let mut g = Game::new(cfg, 3);
    let start: f32 = g.snakes[1..].iter().map(|s| s.mass).sum();
    for _ in 0..500 {
        step(&mut g, &[0.0, 0.0]);
    }
    let alive = g.snakes[1..].iter().filter(|s| s.alive).count();
    let mass: f32 = g.snakes[1..].iter().filter(|s| s.alive).map(|s| s.mass).sum();
    assert!(alive >= 5, "only {alive} bots alive");
    assert!(mass > start, "bots did not grow: {mass} <= {start}");
}
