//! All tunable constants. Units are arbitrary "world units" and "ticks"; values are
//! rough slither.io-like guesses meant to be calibrated against the real game later.

macro_rules! config {
    ($( $(#[$doc:meta])* $name:ident : $ty:ty = $default:expr ),* $(,)?) => {
        #[derive(Clone, Debug)]
        pub struct Config {
            $( $(#[$doc])* pub $name: $ty, )*
        }

        impl Default for Config {
            fn default() -> Self {
                Config { $( $name: $default, )* }
            }
        }

        impl Config {
            /// Set a field by name (used by the Python bindings).
            pub fn set(&mut self, key: &str, value: f64) -> Result<(), String> {
                match key {
                    $( stringify!($name) => { self.$name = value as $ty; Ok(()) } )*
                    _ => Err(format!("unknown config key '{key}'")),
                }
            }

            /// All fields as (name, value) pairs.
            pub fn items(&self) -> Vec<(&'static str, f64)> {
                vec![ $( (stringify!($name), self.$name as f64), )* ]
            }
        }
    };
}

config! {
    // --- world ---
    /// Radius of the circular arena. Touching the edge kills.
    arena_radius: f32 = 3000.0,
    /// Learner-controlled snakes per game (>1 enables self-play).
    num_agents: usize = 1,
    /// Scripted opponent snakes per game.
    num_bots: usize = 8,
    /// Ambient food is topped up to this many pellets every tick.
    food_target: usize = 1500,
    food_value_min: f32 = 0.5,
    food_value_max: f32 = 1.5,

    // --- snake body ---
    start_mass: f32 = 10.0,
    /// Body points = points_base + points_sqrt * sqrt(mass).
    points_base: f32 = 3.0,
    points_sqrt: f32 = 3.0,
    /// Distance between consecutive body points.
    segment_spacing: f32 = 6.0,
    /// Radius = base_radius * (1 + radius_log_growth * ln(mass / start_mass)).
    base_radius: f32 = 8.0,
    radius_log_growth: f32 = 0.3,

    // --- movement ---
    base_speed: f32 = 5.0,
    boost_speed: f32 = 11.0,
    /// Max turn per tick for a start-sized snake (radians).
    base_turn_rate: f32 = 0.14,
    /// Turn rate = base_turn_rate / (1 + turn_size_decay * (radius / base_radius - 1)).
    turn_size_decay: f32 = 0.6,

    // --- boost ---
    /// Boosting is only possible above this mass.
    min_boost_mass: f32 = 12.0,
    /// Mass lost per boosting tick.
    boost_mass_loss: f32 = 0.15,
    /// Fraction of boost-lost mass dropped as food behind the tail.
    boost_drop_fraction: f32 = 0.6,
    /// Accumulated drop value needed before a pellet is placed.
    boost_drop_min: f32 = 0.6,

    // --- eating / dying ---
    /// Extra reach beyond the head radius for picking up food.
    eat_margin: f32 = 6.0,
    /// Fraction of a dead snake's mass dropped as food along its body.
    death_food_fraction: f32 = 0.7,

    // --- episode / reward ---
    /// Simulation ticks per env step (action repeat).
    frame_skip: usize = 2,
    /// On reset, simulate this many env steps (agents on autopilot) and then respawn the
    /// agents fresh, so episodes start in a settled world rather than an empty one.
    warmup_steps: u32 = 6000,
    /// Agent episodes are truncated after this many env steps.
    max_episode_steps: u32 = 5000,
    reward_mass: f32 = 1.0,
    death_penalty: f32 = 5.0,
    kill_reward: f32 = 0.0,

    // --- observation ---
    /// Half-width of the square egocentric view (world units) for a start-sized snake.
    view_radius: f32 = 500.0,
    /// Zoom out with size, like slither.io: view = view_radius * min(view_zoom_max,
    /// (radius / base_radius)^view_zoom_exp). 0 = fixed view. The grid keeps its cell count,
    /// so cells get coarser as the view grows.
    view_zoom_exp: f32 = 0.0,
    view_zoom_max: f32 = 2.0,
    /// The view is rasterised into grid_size x grid_size cells.
    grid_size: usize = 48,
    /// Multiplier on food value written into the food channel.
    food_obs_scale: f32 = 0.5,

    // --- bots ---
    bot_respawn_delay: u32 = 50,
    /// Bots die of old age after an exponentially distributed lifetime with this mean
    /// (ticks); keeps the bot size distribution stationary. 0 disables.
    bot_mean_lifetime: f32 = 8000.0,
    /// Bots re-plan every this many ticks.
    bot_think_interval: u32 = 2,
    bot_sense_radius: f32 = 200.0,
    bot_food_radius: f32 = 300.0,

    // --- spawning ---
    /// Snakes spawn uniformly within this fraction of the arena radius...
    spawn_radius_frac: f32 = 0.95,
    /// ...at least this far from any other snake's body (best effort).
    spawn_clearance: f32 = 150.0,
}

impl Config {
    pub fn num_snakes(&self) -> usize {
        self.num_agents + self.num_bots
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.num_agents == 0 {
            return Err("num_agents must be >= 1".into());
        }
        if self.num_agents + self.num_bots > u16::MAX as usize {
            return Err("too many snakes".into());
        }
        if self.grid_size == 0 || self.frame_skip == 0 {
            return Err("grid_size and frame_skip must be >= 1".into());
        }
        if self.segment_spacing <= 0.0 || self.arena_radius <= 0.0 || self.view_radius <= 0.0 {
            return Err("segment_spacing, arena_radius and view_radius must be > 0".into());
        }
        if self.food_value_max < self.food_value_min {
            return Err("food_value_max < food_value_min".into());
        }
        Ok(())
    }
}
