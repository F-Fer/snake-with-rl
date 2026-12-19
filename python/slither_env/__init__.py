from ._sim import OBS_CHANNELS, OBS_SCALARS, SlitherVec, default_config
from .env import CHANNEL_NAMES, SCALAR_NAMES, SlitherVecEnv, discrete_actions

__all__ = [
    "CHANNEL_NAMES",
    "OBS_CHANNELS",
    "OBS_SCALARS",
    "SCALAR_NAMES",
    "SlitherVec",
    "SlitherVecEnv",
    "default_config",
    "discrete_actions",
]
