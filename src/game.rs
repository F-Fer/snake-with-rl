//! One slither.io-style game: a circular arena, food, and snakes. The first
//! `cfg.num_agents` snakes are controlled through `step`; the rest are scripted bots.
//!
//! Rules (modelled on slither.io):
//! - A snake dies when its head touches the arena edge or *any part* of another
//!   snake (body or head), regardless of size. Snakes never collide with themselves.
//! - Dead snakes turn into food along their body.
//! - Boosting is faster, costs mass, and drops part of that mass as food.
//! - Bigger snakes are wider and turn more slowly.

use std::collections::VecDeque;
use std::f32::consts::PI;

use crate::config::Config;
use crate::grid::{BucketGrid, Positioned};
use crate::math::{Rng, Vec2, wrap_angle};

/// Observation channels, in order.
pub const OBS_CHANNELS: usize = 7;
pub const CH_FOOD: usize = 0;
pub const CH_OWN_BODY: usize = 1;
pub const CH_ENEMY_BODY: usize = 2;
pub const CH_ENEMY_HEAD: usize = 3;
/// Enemy heading relative to the agent's heading, written at enemy head cells.
pub const CH_ENEMY_DIR_COS: usize = 4;
pub const CH_ENEMY_DIR_SIN: usize = 5;
pub const CH_OUTSIDE: usize = 6;
/// Scalar features: [ln(mass)/5, radius/30, boosting, can_boost, wall_dist/R,
///                   centre_dir_cos, centre_dir_sin, turn_rate/base_turn_rate,
///                   wall_dist/OBS_DIST_SCALE, R/OBS_DIST_SCALE]
/// The last two give absolute distances, so arenas of different sizes can be told apart.
/// They were appended after the first 8; older checkpoints read only the first 8.
pub const OBS_SCALARS: usize = 10;
/// World units per 1.0 in the absolute-distance scalars.
pub const OBS_DIST_SCALE: f32 = 3000.0;

const BODY_GRID_CELL: f32 = 128.0;
const FOOD_GRID_CELL: f32 = 128.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Food {
    pub pos: Vec2,
    pub value: f32,
}

impl Positioned for Food {
    #[inline]
    fn pos(&self) -> Vec2 {
        self.pos
    }
}

/// A body point (not the head) in the body grid.
#[derive(Clone, Copy, Debug)]
struct BodyPt {
    pos: Vec2,
    owner: u32,
}

impl Positioned for BodyPt {
    #[inline]
    fn pos(&self) -> Vec2 {
        self.pos
    }
}

#[derive(Clone, Debug)]
pub struct Snake {
    pub alive: bool,
    pub head: Vec2,
    /// Current heading (radians).
    pub angle: f32,
    /// Heading the snake is turning towards.
    pub target_angle: f32,
    /// Boost requested (only effective above `min_boost_mass`).
    pub boost: bool,
    pub mass: f32,
    pub radius: f32,
    /// Body points behind the head, nearest first, `segment_spacing` apart.
    pub body: VecDeque<Vec2>,
    boost_drop_acc: f32,
    respawn_timer: u32,
    /// Ticks alive, and the age at which a bot dies of old age (u32::MAX = never).
    age: u32,
    max_age: u32,
    // Episode bookkeeping (agents only).
    pub ep_return: f32,
    pub ep_len: u32,
    pub ep_kills: u32,
    pub ep_max_mass: f32,
    /// Sum of |heading change| per env step, and how often the turn direction flipped.
    pub ep_turn_abs: f32,
    pub ep_turn_flips: u32,
    last_turn_sign: i8,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EpisodeStats {
    pub agent: u32,
    pub ret: f32,
    pub length: u32,
    pub final_mass: f32,
    pub max_mass: f32,
    pub kills: u32,
    /// false = truncated by `max_episode_steps`.
    pub died: bool,
    /// 0 = truncated, 1 = hit the arena edge, 2 = hit another snake.
    pub cause: u8,
    /// Mean |heading change| per env step (radians).
    pub turn_abs: f32,
    /// Fraction of env steps where the turn direction flipped (left <-> right), counting only
    /// steps that turn by more than `TURN_EPS`. High values = zig-zag motion.
    pub turn_flips: f32,
}

/// Heading changes per env step smaller than this (radians) count as "straight".
pub const TURN_EPS: f32 = 0.02;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeathCause {
    Wall = 1,
    Snake = 2,
    Age = 3,
}

/// Cumulative death counters since the last reset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GameStats {
    pub agent_deaths_wall: u64,
    pub agent_deaths_snake: u64,
    pub bot_deaths_wall: u64,
    pub bot_deaths_snake: u64,
    pub bot_deaths_age: u64,
    /// Bots killed by running into an agent.
    pub agent_kills: u64,
}

pub fn radius_for(mass: f32, cfg: &Config) -> f32 {
    cfg.base_radius * (1.0 + cfg.radius_log_growth * (mass / cfg.start_mass).max(1.0).ln())
}

pub fn points_for(mass: f32, cfg: &Config) -> usize {
    (cfg.points_base + cfg.points_sqrt * mass.max(0.0).sqrt()).round().max(2.0) as usize
}

/// Half-width of the observation window for a snake of this radius (see `view_zoom_exp`).
pub fn view_radius_for(radius: f32, cfg: &Config) -> f32 {
    if cfg.view_zoom_exp == 0.0 {
        return cfg.view_radius;
    }
    let zoom = (radius / cfg.base_radius).max(1.0).powf(cfg.view_zoom_exp);
    cfg.view_radius * zoom.min(cfg.view_zoom_max.max(1.0))
}

pub fn turn_rate_for(radius: f32, cfg: &Config) -> f32 {
    cfg.base_turn_rate / (1.0 + cfg.turn_size_decay * (radius / cfg.base_radius - 1.0).max(0.0))
}

impl Snake {
    fn dead() -> Self {
        Snake {
            alive: false,
            head: Vec2::ZERO,
            angle: 0.0,
            target_angle: 0.0,
            boost: false,
            mass: 0.0,
            radius: 0.0,
            body: VecDeque::new(),
            boost_drop_acc: 0.0,
            respawn_timer: 0,
            age: 0,
            max_age: u32::MAX,
            ep_return: 0.0,
            ep_len: 0,
            ep_kills: 0,
            ep_max_mass: 0.0,
            ep_turn_abs: 0.0,
            ep_turn_flips: 0,
            last_turn_sign: 0,
        }
    }

    pub fn can_boost(&self, cfg: &Config) -> bool {
        self.mass > cfg.min_boost_mass
    }

    pub fn is_boosting(&self, cfg: &Config) -> bool {
        self.alive && self.boost && self.can_boost(cfg)
    }
}

#[derive(Clone, Debug)]
pub struct Game {
    pub cfg: Config,
    pub rng: Rng,
    pub snakes: Vec<Snake>,
    pub tick: u64,
    /// Finished agent episodes not yet collected by the caller.
    pub finished: Vec<EpisodeStats>,
    pub stats: GameStats,
    /// Bit `a` set: agent `a` keeps the fixed view even when `view_zoom_exp` > 0, so policies
    /// trained with and without zoom can share a world. Kept across resets.
    pub zoom_off: u64,
    food: BucketGrid<Food>,
    bodies: BucketGrid<BodyPt>,
    max_radius: f32,
    // Scratch buffers reused every tick.
    deaths: Vec<(usize, DeathCause, Option<usize>)>,
    mass_before: Vec<f32>,
    step_reward: Vec<f32>,
    step_died: Vec<Option<DeathCause>>,
    step_angle: Vec<f32>,
}

impl Game {
    /// A game with no snakes or food; use `new`/`reset` for a normal start.
    pub fn empty(cfg: Config, seed: u64) -> Self {
        cfg.validate().expect("invalid config");
        let half = cfg.arena_radius + 2.0 * BODY_GRID_CELL;
        let (n, na) = (cfg.num_snakes(), cfg.num_agents);
        Game {
            food: BucketGrid::new(half, FOOD_GRID_CELL),
            bodies: BucketGrid::new(half, BODY_GRID_CELL),
            snakes: (0..n).map(|_| Snake::dead()).collect(),
            rng: Rng::new(seed),
            tick: 0,
            finished: Vec::new(),
            stats: GameStats::default(),
            zoom_off: 0,
            max_radius: 0.0,
            deaths: Vec::new(),
            mass_before: vec![0.0; na],
            step_reward: vec![0.0; na],
            step_died: vec![None; na],
            step_angle: vec![0.0; na],
            cfg,
        }
    }

    pub fn new(cfg: Config, seed: u64) -> Self {
        let mut g = Game::empty(cfg, seed);
        g.reset(seed);
        g
    }

    pub fn num_agents(&self) -> usize {
        self.cfg.num_agents
    }

    pub fn is_agent(&self, i: usize) -> bool {
        i < self.cfg.num_agents
    }

    pub fn reset(&mut self, seed: u64) {
        self.rng = Rng::new(seed);
        self.tick = 0;
        self.finished.clear();
        self.stats = GameStats::default();
        self.food.clear();
        self.bodies.clear();
        for s in &mut self.snakes {
            *s = Snake::dead();
        }
        self.top_up_food();
        for i in 0..self.snakes.len() {
            self.respawn(i);
        }
        if self.cfg.warmup_steps > 0 {
            self.warm_up(self.cfg.warmup_steps);
        }
    }

    /// Let the world settle with agents on autopilot, then respawn the agents fresh and
    /// clear episode bookkeeping.
    fn warm_up(&mut self, steps: u32) {
        let na = self.cfg.num_agents;
        let mut acts = vec![0.0f32; 2 * na];
        let (mut r, mut te, mut tr) = (vec![0.0f32; na], vec![0u8; na], vec![0u8; na]);
        for _ in 0..steps {
            for a in 0..na {
                acts[2 * a..2 * a + 2].copy_from_slice(&self.autopilot_action(a));
            }
            self.step(&acts, &mut r, &mut te, &mut tr);
        }
        for a in 0..na {
            self.remove_body(a);
            self.snakes[a].alive = false;
            self.respawn(a);
        }
        self.finished.clear();
        self.stats = GameStats::default();
    }

    // ------------------------------------------------------------------ food access

    pub fn food_count(&self) -> usize {
        self.food.len()
    }

    pub fn food_iter(&self) -> impl Iterator<Item = &Food> {
        self.food.iter()
    }

    pub fn add_food(&mut self, pos: Vec2, value: f32) {
        self.food.insert(Food { pos, value });
    }

    pub fn clear_food(&mut self) {
        self.food.clear();
    }

    // ------------------------------------------------------------------ setup helpers

    /// Place snake `i` explicitly (tests / scripted scenarios), replacing it if alive.
    pub fn place_snake(&mut self, i: usize, head: Vec2, angle: f32, mass: f32) {
        self.remove_body(i);
        self.spawn_at(i, head, angle, mass);
    }

    /// Remove snake `i` without dropping food; bots stay removed (no respawn).
    pub fn kill_silently(&mut self, i: usize) {
        self.remove_body(i);
        self.snakes[i].alive = false;
        self.snakes[i].respawn_timer = u32::MAX;
    }

    // ------------------------------------------------------------------ main loop

    /// Advance one env step (`frame_skip` ticks). `actions` holds `[steer, boost]` pairs, one per agent:
    /// steer in [-1, 1] sets the target heading to `heading + steer * pi`; boost > 0.5 boosts.
    ///
    /// Agents that die or are truncated are respawned immediately (auto-reset), so the
    /// observation written afterwards belongs to the new episode.
    pub fn step(&mut self, actions: &[f32], rewards: &mut [f32], terminals: &mut [u8], truncations: &mut [u8]) {
        let na = self.cfg.num_agents;
        assert_eq!(actions.len(), 2 * na, "expected one (steer, boost) pair per agent");
        self.step_reward.iter_mut().for_each(|r| *r = 0.0);
        self.step_died.iter_mut().for_each(|d| *d = None);

        for (i, a) in actions.as_chunks::<2>().0.iter().enumerate() {
            let s = &mut self.snakes[i];
            let steer = if a[0].is_finite() { a[0].clamp(-1.0, 1.0) } else { 0.0 };
            s.target_angle = wrap_angle(s.angle + steer * PI);
            s.boost = a[1] > 0.5;
            self.step_angle[i] = s.angle;
        }

        for _ in 0..self.cfg.frame_skip {
            self.tick_once();
        }

        for i in 0..na {
            rewards[i] = self.step_reward[i];
            terminals[i] = 0;
            truncations[i] = 0;
            let s = &mut self.snakes[i];
            s.ep_len += 1;
            s.ep_return += self.step_reward[i];
            let cause = self.step_died[i];
            let died = cause.is_some();
            if !died {
                let turn = wrap_angle(s.angle - self.step_angle[i]);
                s.ep_turn_abs += turn.abs();
                let sign = if turn > TURN_EPS { 1 } else if turn < -TURN_EPS { -1 } else { 0 };
                if sign != 0 {
                    if s.last_turn_sign != 0 && sign != s.last_turn_sign {
                        s.ep_turn_flips += 1;
                    }
                    s.last_turn_sign = sign;
                }
            }
            let truncated = !died && s.ep_len >= self.cfg.max_episode_steps;
            if died || truncated {
                self.finished.push(EpisodeStats {
                    agent: i as u32,
                    ret: s.ep_return,
                    length: s.ep_len,
                    final_mass: if died { 0.0 } else { s.mass },
                    max_mass: s.ep_max_mass,
                    kills: s.ep_kills,
                    died,
                    cause: cause.map_or(0, |c| c as u8),
                    turn_abs: s.ep_turn_abs / s.ep_len as f32,
                    turn_flips: s.ep_turn_flips as f32 / s.ep_len as f32,
                });
                terminals[i] = died as u8;
                truncations[i] = truncated as u8;
                if truncated {
                    self.remove_body(i);
                    self.snakes[i].alive = false;
                }
                self.respawn(i);
            }
        }
    }

    fn tick_once(&mut self) {
        self.tick += 1;
        let cfg = self.cfg.clone();
        let n = self.snakes.len();
        self.update_max_radius();

        // 1. Bots decide.
        if self.tick.is_multiple_of(cfg.bot_think_interval.max(1) as u64) {
            for i in cfg.num_agents..n {
                if self.snakes[i].alive {
                    let target = self.bot_target(i);
                    let jitter = self.rng.range(-0.05, 0.05);
                    self.snakes[i].target_angle = wrap_angle(target + jitter);
                }
            }
        }

        // 2. Move.
        for i in 0..cfg.num_agents {
            self.mass_before[i] = self.snakes[i].mass;
        }
        for i in 0..n {
            if self.snakes[i].alive {
                self.move_snake(i, &cfg);
                self.snakes[i].age = self.snakes[i].age.saturating_add(1);
            }
        }
        self.update_max_radius();

        // 3. Collisions: decided on post-move positions, then applied simultaneously.
        let mut deaths = std::mem::take(&mut self.deaths);
        deaths.clear();
        for i in 0..n {
            let s = &self.snakes[i];
            if !s.alive {
                continue;
            }
            if s.head.len() + s.radius > cfg.arena_radius {
                deaths.push((i, DeathCause::Wall, None));
            } else if let Some(k) = self.collider(i) {
                deaths.push((i, DeathCause::Snake, Some(k)));
            } else if s.age >= s.max_age {
                deaths.push((i, DeathCause::Age, None));
            }
        }
        for &(victim, cause, killer) in &deaths {
            self.kill(victim, cause, killer, &cfg);
        }
        let any_deaths = !deaths.is_empty();
        self.deaths = deaths;

        // 4. Eat.
        for i in 0..n {
            let s = &self.snakes[i];
            if !s.alive {
                continue;
            }
            let reach = s.radius + cfg.eat_margin;
            let head = s.head;
            let mut gained = 0.0;
            self.food.retain_near(head, reach, |f| {
                if f.pos.dist_sq(head) < reach * reach {
                    gained += f.value;
                    false
                } else {
                    true
                }
            });
            if gained > 0.0 {
                let s = &mut self.snakes[i];
                s.mass += gained;
                s.radius = radius_for(s.mass, &cfg);
                s.ep_max_mass = s.ep_max_mass.max(s.mass);
            }
        }
        self.top_up_food();

        // 5. Agent rewards (post-death ticks of a dead agent earn nothing).
        for i in 0..cfg.num_agents {
            let s = &self.snakes[i];
            if self.step_died[i].is_none() && s.alive {
                self.step_reward[i] += cfg.reward_mass * (s.mass - self.mass_before[i]);
            }
        }

        // 6. Bot respawns.
        if any_deaths || self.snakes[cfg.num_agents..].iter().any(|s| !s.alive) {
            for i in cfg.num_agents..n {
                let s = &mut self.snakes[i];
                if s.alive || s.respawn_timer == u32::MAX {
                    continue;
                }
                if s.respawn_timer > 0 {
                    s.respawn_timer -= 1;
                } else {
                    self.respawn(i);
                }
            }
        }
    }

    /// Index of a snake whose body or head overlaps snake `i`'s head, if any.
    fn collider(&self, i: usize) -> Option<usize> {
        let s = &self.snakes[i];
        let (head, r) = (s.head, s.radius);
        for (k, o) in self.snakes.iter().enumerate() {
            if k != i && o.alive {
                let rr = r + o.radius;
                if o.head.dist_sq(head) < rr * rr {
                    return Some(k);
                }
            }
        }
        let mut hit = None;
        self.bodies.any(head, r + self.max_radius, |p| {
            let k = p.owner as usize;
            if k == i {
                return false;
            }
            let rr = r + self.snakes[k].radius;
            if p.pos.dist_sq(head) < rr * rr {
                hit = Some(k);
                true
            } else {
                false
            }
        });
        hit
    }

    fn update_max_radius(&mut self) {
        self.max_radius = self.snakes.iter().filter(|s| s.alive).map(|s| s.radius).fold(0.0, f32::max);
    }

    /// Turn, move and grow/shrink snake `i`, keeping the body grid in sync.
    fn move_snake(&mut self, i: usize, cfg: &Config) {
        let s = &mut self.snakes[i];
        let max_turn = turn_rate_for(s.radius, cfg);
        let diff = wrap_angle(s.target_angle - s.angle);
        s.angle = wrap_angle(s.angle + diff.clamp(-max_turn, max_turn));

        let boosting = s.boost && s.can_boost(cfg);
        let speed = if boosting { cfg.boost_speed } else { cfg.base_speed };
        if boosting {
            let loss = cfg.boost_mass_loss.min(s.mass - cfg.min_boost_mass).max(0.0);
            s.mass -= loss;
            s.boost_drop_acc += loss * cfg.boost_drop_fraction;
            if s.boost_drop_acc >= cfg.boost_drop_min {
                let at = *s.body.back().unwrap_or(&s.head);
                self.food.insert(Food { pos: at, value: s.boost_drop_acc });
                s.boost_drop_acc = 0.0;
            }
            s.radius = radius_for(s.mass, cfg);
        }

        s.head += Vec2::from_angle(s.angle) * speed;

        // Lay new body points along the path from the newest point to the head.
        let spacing = cfg.segment_spacing;
        let owner = i as u32;
        let mut last = *s.body.front().unwrap_or(&s.head);
        let delta = s.head - last;
        let mut d = delta.len();
        if d >= spacing {
            let dir = delta * (1.0 / d);
            while d >= spacing {
                last += dir * spacing;
                s.body.push_front(last);
                self.bodies.insert(BodyPt { pos: last, owner });
                d -= spacing;
            }
        }
        let target_len = points_for(s.mass, cfg);
        while s.body.len() > target_len {
            let p = s.body.pop_back().unwrap();
            let found = self.bodies.remove(p, |b| b.owner == owner && b.pos == p);
            debug_assert!(found, "body point missing from grid");
        }
    }

    fn kill(&mut self, victim: usize, cause: DeathCause, killer: Option<usize>, cfg: &Config) {
        if !self.snakes[victim].alive {
            return;
        }
        self.remove_body(victim);
        let s = &self.snakes[victim];
        let total = cfg.death_food_fraction * s.mass;
        let stride = 2;
        let count = (s.body.len() + 1).div_ceil(stride).max(1);
        let value = total / count as f32;
        let jitter = s.radius * 0.6;
        let points: Vec<Vec2> = std::iter::once(s.head).chain(s.body.iter().copied()).step_by(stride).collect();
        for p in points {
            let off = self.rng.in_disk(jitter);
            self.food.insert(Food { pos: p + off, value });
        }

        let s = &mut self.snakes[victim];
        s.alive = false;
        s.respawn_timer = cfg.bot_respawn_delay;
        let st = &mut self.stats;
        if victim < cfg.num_agents {
            self.step_died[victim] = Some(cause);
            self.step_reward[victim] -= cfg.death_penalty;
            match cause {
                DeathCause::Wall => st.agent_deaths_wall += 1,
                _ => st.agent_deaths_snake += 1,
            }
        } else {
            match cause {
                DeathCause::Wall => st.bot_deaths_wall += 1,
                DeathCause::Snake => st.bot_deaths_snake += 1,
                DeathCause::Age => st.bot_deaths_age += 1,
            }
        }
        if let Some(k) = killer
            && self.snakes[k].alive
        {
            self.snakes[k].ep_kills += 1;
            if k < cfg.num_agents {
                if victim >= cfg.num_agents {
                    self.stats.agent_kills += 1;
                }
                if self.step_died[k].is_none() {
                    self.step_reward[k] += cfg.kill_reward;
                }
            }
        }
    }

    /// Remove snake `i`'s body points from the grid (its `body` deque is kept).
    fn remove_body(&mut self, i: usize) {
        if !self.snakes[i].alive {
            return;
        }
        let owner = i as u32;
        for &p in &self.snakes[i].body {
            self.bodies.remove(p, |b| b.owner == owner && b.pos == p);
        }
    }

    /// (Re)initialise snake `i` lying straight behind `head`. Assumes it is not in the grid.
    fn spawn_at(&mut self, i: usize, head: Vec2, angle: f32, mass: f32) {
        let cfg = &self.cfg;
        let s = &mut self.snakes[i];
        s.alive = true;
        s.head = head;
        s.angle = angle;
        s.target_angle = angle;
        s.boost = false;
        s.mass = mass;
        s.radius = radius_for(mass, cfg);
        s.boost_drop_acc = 0.0;
        s.respawn_timer = 0;
        s.age = 0;
        s.max_age = if i >= cfg.num_agents && cfg.bot_mean_lifetime > 0.0 {
            let u = self.rng.f32();
            (-cfg.bot_mean_lifetime * (1.0 - u).ln()).min(u32::MAX as f32 / 2.0) as u32
        } else {
            u32::MAX
        };
        s.body.clear();
        let back = -Vec2::from_angle(angle);
        for k in 1..=points_for(mass, cfg) {
            let p = head + back * (cfg.segment_spacing * k as f32);
            s.body.push_back(p);
            self.bodies.insert(BodyPt { pos: p, owner: i as u32 });
        }
        s.ep_return = 0.0;
        s.ep_len = 0;
        s.ep_kills = 0;
        s.ep_max_mass = mass;
        s.ep_turn_abs = 0.0;
        s.ep_turn_flips = 0;
        s.last_turn_sign = 0;
        self.max_radius = self.max_radius.max(s.radius);
    }

    /// Respawn snake `i` (must be dead / out of the grid) at a random clear spot.
    fn respawn(&mut self, i: usize) {
        let spawn_r = self.cfg.arena_radius * self.cfg.spawn_radius_frac;
        let clearance = self.cfg.spawn_clearance;
        let mut best = (Vec2::ZERO, -1.0f32);
        for _ in 0..20 {
            let p = self.rng.in_disk(spawn_r);
            let mut nearest = f32::INFINITY;
            self.bodies.query(p, clearance, |b| nearest = nearest.min(b.pos.dist_sq(p)));
            for (k, o) in self.snakes.iter().enumerate() {
                if k != i && o.alive {
                    nearest = nearest.min(o.head.dist_sq(p));
                }
            }
            let nearest = nearest.sqrt();
            if nearest > best.1 {
                best = (p, nearest);
            }
            if nearest >= clearance {
                break;
            }
        }
        let angle = self.rng.range(-PI, PI);
        self.spawn_at(i, best.0, angle, self.cfg.start_mass);
    }

    fn top_up_food(&mut self) {
        let r = self.cfg.arena_radius * 0.98;
        while self.food.len() < self.cfg.food_target {
            let pos = self.rng.in_disk(r);
            let value = self.rng.range(self.cfg.food_value_min, self.cfg.food_value_max);
            self.food.insert(Food { pos, value });
        }
    }

    // ------------------------------------------------------------------ bots

    /// Heuristic: move towards the most attractive nearby food, pushed away from
    /// nearby snakes (weighted towards those ahead) and the arena edge.
    fn bot_target(&self, i: usize) -> f32 {
        let cfg = &self.cfg;
        let s = &self.snakes[i];
        let fwd = Vec2::from_angle(s.angle);
        let sense = cfg.bot_sense_radius;

        let mut repulse = Vec2::ZERO;
        let mut push = |p: Vec2, other_r: f32| {
            let d = s.head - p;
            let dist = d.len().max(1e-3);
            if dist > sense {
                return;
            }
            let gap = (dist - s.radius - other_r).max(1.0);
            let ahead = 1.0 + fwd.dot(-d * (1.0 / dist)).max(0.0) * 2.0;
            repulse += d * (ahead / (dist * gap));
        };
        self.bodies.query(s.head, sense, |b| {
            if b.owner as usize != i {
                push(b.pos, self.snakes[b.owner as usize].radius);
            }
        });
        for (k, o) in self.snakes.iter().enumerate() {
            if k != i && o.alive {
                push(o.head, o.radius);
            }
        }
        let turn_r = cfg.base_speed / turn_rate_for(s.radius, cfg) * 1.05;
        let hd = s.head.len().max(1e-3);
        let wall_gap = cfg.arena_radius - hd - s.radius;
        // Only a short-range push: a wide no-go zone would leave a ring of uneaten food
        // along the edge for agents to farm.
        let wall_sense = turn_r + 2.0 * s.radius;
        if wall_gap < wall_sense {
            repulse += -s.head * (1.0 / (hd * wall_gap.max(1.0)));
        }
        // Wall look-ahead: if the point a couple of turning radii ahead is (nearly)
        // outside the arena, turn towards the centre now; big snakes turn slowly.
        let probe = s.head + fwd * (2.5 * turn_r + 2.0 * s.radius);
        if probe.len() + s.radius > cfg.arena_radius - 20.0 {
            return (-s.head).angle();
        }

        // Food inside either turning circle can't be reached without a detour; chasing
        // it makes snakes orbit forever, so skip it and prefer food ahead.
        let side = Vec2::new(-fwd.y, fwd.x);
        let mut best: Option<(f32, Vec2)> = None;
        let fr = cfg.bot_food_radius;
        self.food.query(s.head, fr, |f| {
            let d = f.pos - s.head;
            let dist = d.len();
            if dist > fr {
                return;
            }
            let (ahead, lateral) = (d.dot(fwd), d.dot(side));
            let centre_dist_sq = ahead * ahead + (lateral.abs() - turn_r).powi(2);
            if centre_dist_sq < turn_r * turn_r && dist > s.radius + cfg.eat_margin {
                return;
            }
            let facing = 1.5 + ahead / dist.max(1e-3);
            let score = f.value * facing / (dist + 30.0);
            if best.is_none_or(|(b, _)| score > b) {
                best = Some((score, d * (1.0 / dist.max(1e-3))));
            }
        });

        let mut dir = best.map(|(_, d)| d).unwrap_or(fwd * 0.5);
        dir += repulse * 40.0;
        if dir.len_sq() < 1e-8 { s.angle } else { dir.angle() }
    }

    /// The scripted-bot policy applied to agent `a`, as an `(steer, boost)` action.
    /// Useful as a baseline (and for imitation). Never boosts.
    pub fn autopilot_action(&self, a: usize) -> [f32; 2] {
        let s = &self.snakes[a];
        if !s.alive {
            return [0.0, 0.0];
        }
        let target = self.bot_target(a);
        [(wrap_angle(target - s.angle) / PI).clamp(-1.0, 1.0), 0.0]
    }

    // ------------------------------------------------------------------ observation

    /// Write agent `a`'s observation: an egocentric, heading-aligned grid
    /// `[OBS_CHANNELS, G, G]` (forward = row 0, left = column 0) and `OBS_SCALARS` scalars.
    pub fn write_obs(&self, a: usize, grid: &mut [f32], scalars: &mut [f32]) {
        let cfg = &self.cfg;
        let g = cfg.grid_size;
        debug_assert_eq!(grid.len(), OBS_CHANNELS * g * g);
        debug_assert_eq!(scalars.len(), OBS_SCALARS);
        grid.iter_mut().for_each(|v| *v = 0.0);
        scalars.iter_mut().for_each(|v| *v = 0.0);
        let s = &self.snakes[a];
        if !s.alive {
            return;
        }

        let v = if a < 64 && self.zoom_off >> a & 1 == 1 {
            cfg.view_radius
        } else {
            view_radius_for(s.radius, cfg)
        };
        let inv_cell = g as f32 / (2.0 * v);
        let fwd = Vec2::from_angle(s.angle);
        let left = Vec2::new(-fwd.y, fwd.x);
        let plane = g * g;
        let gf = g as f32;
        // Continuous grid coordinates (col, row) of a world point.
        let to_grid = |p: Vec2| -> (f32, f32) {
            let d = p - s.head;
            ((v - d.dot(left)) * inv_cell, (v - d.dot(fwd)) * inv_cell)
        };
        let in_view = |c: f32, r: f32| c >= 0.0 && r >= 0.0 && c < gf && r < gf;
        let reach = v * std::f32::consts::SQRT_2;

        self.food.query(s.head, reach, |f| {
            let (c, r) = to_grid(f.pos);
            if in_view(c, r) {
                grid[CH_FOOD * plane + r as usize * g + c as usize] += f.value * cfg.food_obs_scale;
            }
        });

        // Mark all cells whose centre lies within `rad` (world units) of point `p`.
        let disc = |grid: &mut [f32], ch: usize, p: Vec2, rad: f32| {
            let (c, r) = to_grid(p);
            let rr = rad * inv_cell;
            if c + rr < 0.0 || r + rr < 0.0 || c - rr >= gf || r - rr >= gf {
                return;
            }
            let c0 = (c - rr).floor().max(0.0) as usize;
            let c1 = ((c + rr).floor() as usize).min(g - 1);
            let r0 = (r - rr).floor().max(0.0) as usize;
            let r1 = ((r + rr).floor() as usize).min(g - 1);
            let rr2 = rr * rr + 0.5;
            let base = ch * plane;
            for ri in r0..=r1 {
                let dy = ri as f32 + 0.5 - r;
                for ci in c0..=c1 {
                    let dx = ci as f32 + 0.5 - c;
                    if dx * dx + dy * dy <= rr2 {
                        grid[base + ri * g + ci] = 1.0;
                    }
                }
            }
        };

        self.bodies.query(s.head, reach + self.max_radius, |b| {
            let o = b.owner as usize;
            let ch = if o == a { CH_OWN_BODY } else { CH_ENEMY_BODY };
            disc(grid, ch, b.pos, self.snakes[o].radius);
        });
        for (k, o) in self.snakes.iter().enumerate() {
            if k == a || !o.alive {
                continue;
            }
            disc(grid, CH_ENEMY_BODY, o.head, o.radius);
            let (c, r) = to_grid(o.head);
            if in_view(c, r) {
                let idx = r as usize * g + c as usize;
                let rel = o.angle - s.angle;
                grid[CH_ENEMY_HEAD * plane + idx] = 1.0;
                grid[CH_ENEMY_DIR_COS * plane + idx] = rel.cos();
                grid[CH_ENEMY_DIR_SIN * plane + idx] = rel.sin();
            }
        }

        let hd = s.head.len();
        if hd + reach > cfg.arena_radius {
            let r2 = cfg.arena_radius * cfg.arena_radius;
            let cell = 2.0 * v / gf;
            for ri in 0..g {
                let along_fwd = v - (ri as f32 + 0.5) * cell;
                for ci in 0..g {
                    let along_left = v - (ci as f32 + 0.5) * cell;
                    let p = s.head + fwd * along_fwd + left * along_left;
                    if p.len_sq() > r2 {
                        grid[CH_OUTSIDE * plane + ri * g + ci] = 1.0;
                    }
                }
            }
        }

        let rel = if hd > 1e-3 { (-s.head).angle() - s.angle } else { 0.0 };
        scalars[0] = s.mass.max(1.0).ln() / 5.0;
        scalars[1] = s.radius / 30.0;
        scalars[2] = s.is_boosting(cfg) as u8 as f32;
        scalars[3] = s.can_boost(cfg) as u8 as f32;
        scalars[4] = (cfg.arena_radius - hd) / cfg.arena_radius;
        scalars[5] = rel.cos();
        scalars[6] = rel.sin();
        scalars[7] = turn_rate_for(s.radius, cfg) / cfg.base_turn_rate;
        scalars[8] = (cfg.arena_radius - hd) / OBS_DIST_SCALE;
        scalars[9] = cfg.arena_radius / OBS_DIST_SCALE;
    }

    /// Fingerprint of the full state, for determinism tests.
    pub fn state_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |x: u32| {
            h ^= x as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        };
        for s in &self.snakes {
            mix(s.alive as u32);
            mix(s.head.x.to_bits());
            mix(s.head.y.to_bits());
            mix(s.mass.to_bits());
            mix(s.body.len() as u32);
        }
        for f in self.food.iter() {
            mix(f.pos.x.to_bits());
            mix(f.pos.y.to_bits());
        }
        h
    }

    /// Debug check: the body grid holds exactly the alive snakes' body points.
    pub fn check_invariants(&self) -> Result<(), String> {
        let expected: usize = self.snakes.iter().filter(|s| s.alive).map(|s| s.body.len()).sum();
        if self.bodies.len() != expected || self.bodies.iter().count() != expected {
            return Err(format!("body grid has {} points, snakes have {expected}", self.bodies.len()));
        }
        if self.bodies.iter().any(|b| !self.snakes[b.owner as usize].alive) {
            return Err("dead snake's point in body grid".into());
        }
        if self.food.iter().count() != self.food.len() {
            return Err("food count out of sync".into());
        }
        Ok(())
    }
}
