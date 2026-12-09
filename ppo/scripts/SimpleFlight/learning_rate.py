"""Piecewise-constant learning rates indexed by environment timesteps."""

from bisect import bisect_right
from math import isfinite
from numbers import Real


class LearningRateSchedule:
    """Use ``ppo.lr`` until a configured timestep is reached."""

    def __init__(self, ppo_config):
        self.initial = self._rate(ppo_config["lr"])
        self.timesteps = []
        self.rates = []
        entries = ppo_config.get("lr_schedule", [])
        if not isinstance(entries, list):
            raise ValueError("ppo.lr_schedule must be a list of {timestep, lr} entries")
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) != {"timestep", "lr"}:
                raise ValueError("Each ppo.lr_schedule entry must contain timestep and lr")
            timestep = entry["timestep"]
            if type(timestep) is not int or timestep < 0:
                raise ValueError("Learning-rate timesteps must be nonnegative integers")
            if self.timesteps and timestep <= self.timesteps[-1]:
                raise ValueError("Learning-rate timesteps must be strictly increasing")
            self.timesteps.append(timestep)
            self.rates.append(self._rate(entry["lr"]))

    @staticmethod
    def _rate(value):
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
            raise ValueError("Learning rates must be finite nonnegative numbers")
        return float(value)

    def __call__(self, timestep):
        index = bisect_right(self.timesteps, timestep) - 1
        return self.initial if index < 0 else self.rates[index]
