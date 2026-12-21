use numpy::{PyArray1, PyArray2, PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::config::Config;
use crate::game::{OBS_CHANNELS, OBS_SCALARS};
use crate::vec_env::VecEnv;

fn config_from(dict: Option<&Bound<'_, PyDict>>) -> PyResult<Config> {
    let mut cfg = Config::default();
    if let Some(d) = dict {
        for (k, v) in d.iter() {
            let key: String = k.extract()?;
            let val: f64 = v.extract()?;
            cfg.set(&key, val).map_err(PyValueError::new_err)?;
        }
    }
    cfg.validate().map_err(PyValueError::new_err)?;
    Ok(cfg)
}

fn slice_mut<'a, T: numpy::Element>(a: &'a mut PyReadwriteArrayDyn<'_, T>, len: usize, name: &str) -> PyResult<&'a mut [T]> {
    let s = a
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err(format!("{name} must be C-contiguous")))?;
    if s.len() != len {
        return Err(PyValueError::new_err(format!("{name} has {} elements, expected {len}", s.len())));
    }
    Ok(s)
}

/// Low-level vectorised simulator. Use `slither_env.SlitherVecEnv` for the friendly wrapper.
#[pyclass(module = "slither_env._sim")]
struct SlitherVec {
    inner: VecEnv,
}

#[pymethods]
impl SlitherVec {
    #[new]
    #[pyo3(signature = (num_envs, seed = 0, config = None))]
    fn new(num_envs: usize, seed: u64, config: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let cfg = config_from(config)?;
        let inner = VecEnv::new(num_envs, cfg, seed).map_err(PyValueError::new_err)?;
        Ok(SlitherVec { inner })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.inner.num_envs()
    }

    #[getter]
    fn num_agents(&self) -> usize {
        self.inner.num_agents()
    }

    #[getter]
    fn grid_shape(&self) -> (usize, usize, usize) {
        let g = self.inner.cfg.grid_size;
        (OBS_CHANNELS, g, g)
    }

    #[getter]
    fn scalar_dim(&self) -> usize {
        OBS_SCALARS
    }

    fn config(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in self.inner.cfg.items() {
            d.set_item(k, v)?;
        }
        Ok(d.unbind())
    }

    fn reset(
        &mut self,
        py: Python<'_>,
        seed: u64,
        mut grid: PyReadwriteArrayDyn<'_, f32>,
        mut scalars: PyReadwriteArrayDyn<'_, f32>,
    ) -> PyResult<()> {
        let n = self.inner.num_agents();
        let grid = slice_mut(&mut grid, n * self.inner.grid_len(), "grid")?;
        let scalars = slice_mut(&mut scalars, n * OBS_SCALARS, "scalars")?;
        let inner = &mut self.inner;
        py.detach(|| inner.reset(seed, grid, scalars));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        py: Python<'_>,
        actions: PyReadonlyArrayDyn<'_, f32>,
        mut grid: PyReadwriteArrayDyn<'_, f32>,
        mut scalars: PyReadwriteArrayDyn<'_, f32>,
        mut rewards: PyReadwriteArrayDyn<'_, f32>,
        mut terminals: PyReadwriteArrayDyn<'_, u8>,
        mut truncations: PyReadwriteArrayDyn<'_, u8>,
    ) -> PyResult<()> {
        let n = self.inner.num_agents();
        let actions = actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("actions must be C-contiguous"))?;
        if actions.len() != n * 2 {
            return Err(PyValueError::new_err(format!(
                "actions has {} elements, expected {} (num_agents x 2)",
                actions.len(),
                n * 2
            )));
        }
        let grid = slice_mut(&mut grid, n * self.inner.grid_len(), "grid")?;
        let scalars = slice_mut(&mut scalars, n * OBS_SCALARS, "scalars")?;
        let rewards = slice_mut(&mut rewards, n, "rewards")?;
        let terminals = slice_mut(&mut terminals, n, "terminals")?;
        let truncations = slice_mut(&mut truncations, n, "truncations")?;
        let inner = &mut self.inner;
        py.detach(|| inner.step(actions, grid, scalars, rewards, terminals, truncations));
        Ok(())
    }

    /// Rows whose mask entry is nonzero keep the fixed view when zoom is on ([num_agents] u8).
    fn set_zoom_off(&mut self, mask: PyReadonlyArrayDyn<'_, u8>) -> PyResult<()> {
        let mask = mask
            .as_slice()
            .map_err(|_| PyValueError::new_err("mask must be C-contiguous"))?;
        if mask.len() != self.inner.num_agents() {
            return Err(PyValueError::new_err("mask must have num_agents entries"));
        }
        let off: Vec<bool> = mask.iter().map(|&m| m != 0).collect();
        self.inner.set_zoom_off(&off);
        Ok(())
    }

    /// Write the scripted-bot policy's actions for all agents into `out` ([num_agents, 2]).
    fn autopilot_actions(&self, py: Python<'_>, mut out: PyReadwriteArrayDyn<'_, f32>) -> PyResult<()> {
        let n = self.inner.num_agents();
        let out = slice_mut(&mut out, n * 2, "out")?;
        let inner = &self.inner;
        py.detach(|| inner.autopilot_actions(out));
        Ok(())
    }

    /// Finished agent episodes since the last call, as a dict of 1-D arrays.
    fn drain_episodes(&mut self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let eps = self.inner.drain_episodes();
        let d = PyDict::new(py);
        d.set_item("agent", PyArray1::from_iter(py, eps.iter().map(|e| e.agent)))?;
        d.set_item("return", PyArray1::from_iter(py, eps.iter().map(|e| e.ret)))?;
        d.set_item("length", PyArray1::from_iter(py, eps.iter().map(|e| e.length)))?;
        d.set_item("final_mass", PyArray1::from_iter(py, eps.iter().map(|e| e.final_mass)))?;
        d.set_item("max_mass", PyArray1::from_iter(py, eps.iter().map(|e| e.max_mass)))?;
        d.set_item("kills", PyArray1::from_iter(py, eps.iter().map(|e| e.kills)))?;
        d.set_item("died", PyArray1::from_iter(py, eps.iter().map(|e| e.died)))?;
        d.set_item("cause", PyArray1::from_iter(py, eps.iter().map(|e| e.cause)))?;
        d.set_item("turn_abs", PyArray1::from_iter(py, eps.iter().map(|e| e.turn_abs)))?;
        d.set_item("turn_flips", PyArray1::from_iter(py, eps.iter().map(|e| e.turn_flips)))?;
        Ok(d.unbind())
    }

    /// Cumulative death counters summed over all games (since reset).
    fn stats(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let s = self.inner.stats();
        let d = PyDict::new(py);
        d.set_item("agent_deaths_wall", s.agent_deaths_wall)?;
        d.set_item("agent_deaths_snake", s.agent_deaths_snake)?;
        d.set_item("bot_deaths_wall", s.bot_deaths_wall)?;
        d.set_item("bot_deaths_snake", s.bot_deaths_snake)?;
        d.set_item("bot_deaths_age", s.bot_deaths_age)?;
        d.set_item("agent_kills", s.agent_kills)?;
        Ok(d.unbind())
    }

    /// Full state of one game, for debug rendering.
    fn render_state(&self, py: Python<'_>, env: usize) -> PyResult<Py<PyDict>> {
        let game = self
            .inner
            .games
            .get(env)
            .ok_or_else(|| PyIndexError::new_err("env index out of range"))?;
        let d = PyDict::new(py);
        d.set_item("arena_radius", game.cfg.arena_radius)?;
        d.set_item("tick", game.tick)?;
        let food: Vec<Vec<f32>> = game.food_iter().map(|f| vec![f.pos.x, f.pos.y, f.value]).collect();
        let food = if food.is_empty() {
            PyArray2::zeros(py, [0, 3], false)
        } else {
            PyArray2::from_vec2(py, &food).map_err(|e| PyValueError::new_err(e.to_string()))?
        };
        d.set_item("food", food)?;
        let snakes = pyo3::types::PyList::empty(py);
        for (i, s) in game.snakes.iter().enumerate() {
            let sd = PyDict::new(py);
            let pts: Vec<Vec<f32>> = std::iter::once(s.head)
                .chain(s.body.iter().copied())
                .map(|p| vec![p.x, p.y])
                .collect();
            sd.set_item("points", PyArray2::from_vec2(py, &pts).map_err(|e| PyValueError::new_err(e.to_string()))?)?;
            sd.set_item("alive", s.alive)?;
            sd.set_item("is_agent", game.is_agent(i))?;
            sd.set_item("radius", s.radius)?;
            sd.set_item("mass", s.mass)?;
            sd.set_item("angle", s.angle)?;
            sd.set_item("boosting", s.is_boosting(&game.cfg))?;
            snakes.append(sd)?;
        }
        d.set_item("snakes", snakes)?;
        Ok(d.unbind())
    }
}

/// Default config as a dict.
#[pyfunction]
fn default_config(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    for (k, v) in Config::default().items() {
        d.set_item(k, v)?;
    }
    Ok(d.unbind())
}

#[pymodule]
fn _sim(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SlitherVec>()?;
    m.add_function(wrap_pyfunction!(default_config, m)?)?;
    m.add("OBS_CHANNELS", OBS_CHANNELS)?;
    m.add("OBS_SCALARS", OBS_SCALARS)?;
    Ok(())
}
