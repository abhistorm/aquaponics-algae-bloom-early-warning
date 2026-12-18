"""Sensor observation model: noise, slow drift, dropouts and spikes.

The forecasting model only ever sees these observed channels, never the
true simulator state.  Drift is a per-pond, per-channel random walk;
dropouts produce NaNs that feature extraction must handle.
"""
from __future__ import annotations

import numpy as np

# channel -> (relative noise sd, absolute noise sd, drift sd per sqrt(hour),
#             dropout probability, spike probability)
SENSOR_SPECS = {
    "ammonia": (0.18, 0.03, 0.0015, 0.02, 0.002),
    "nitrite": (0.20, 0.02, 0.0010, 0.02, 0.002),
    "nitrate": (0.10, 0.35, 0.010, 0.015, 0.002),
    "dissolved_oxygen": (0.03, 0.12, 0.004, 0.01, 0.001),
    "ph": (0.008, 0.04, 0.0012, 0.01, 0.001),
    "temperature": (0.01, 0.15, 0.002, 0.005, 0.001),
    "light": (0.06, 8.0, 0.0, 0.01, 0.001),
    "algae": (0.14, 1.2, 0.03, 0.02, 0.003),  # chlorophyll fluorescence probe
}
OBSERVED_CHANNELS = tuple(SENSOR_SPECS)


class SensorModel:
    def __init__(self, rng: np.random.Generator, hours: int):
        self.hours = hours
        self._noise, self._drift, self._drop = {}, {}, {}
        for ch, (rel, absol, drift_sd, drop_p, spike_p) in SENSOR_SPECS.items():
            self._noise[ch] = rng.normal(0, 1, hours)
            steps = rng.normal(0, drift_sd, hours)
            self._drift[ch] = np.cumsum(steps)
            self._drop[ch] = rng.random(hours) < drop_p
            self._spike = getattr(self, "_spike", {})
            self._spike[ch] = (rng.random(hours) < spike_p) * rng.normal(0, 4, hours)
        self._rel_abs = {ch: (s[0], s[1]) for ch, s in SENSOR_SPECS.items()}

    def observe_channel(self, channel: str, true_values: np.ndarray) -> np.ndarray:
        rel, absol = self._rel_abs[channel]
        n = len(true_values)
        sd = rel * np.abs(true_values) + absol
        obs = true_values + self._noise[channel][:n] * sd \
            + self._drift[channel][:n] + self._spike[channel][:n] * absol * 5
        obs = obs.astype(float).copy()
        obs[self._drop[channel][:n]] = np.nan
        if channel not in ("ph", "temperature"):
            obs = np.where(np.isnan(obs), obs, np.maximum(obs, 0.0))
        return obs

    def observe(self, trajectory: dict) -> dict:
        """Full observed history for a finished trajectory."""
        return {ch: self.observe_channel(ch, np.asarray(trajectory[ch], float))
                for ch in OBSERVED_CHANNELS}

    def observe_partial(self, trajectory: dict, upto: int,
                        window: int | None = None) -> dict:
        """Observed history up to ``upto``; with ``window`` set only the
        trailing ``window`` samples are returned (policies only need a
        trailing window, and recomputing the full history every decision
        step would be quadratic)."""
        start = 0 if window is None else max(0, upto - window)
        out = {}
        for ch in OBSERVED_CHANNELS:
            rel, absol = self._rel_abs[ch]
            true_values = np.asarray(trajectory[ch][start:upto], float)
            sd = rel * np.abs(true_values) + absol
            obs = true_values + self._noise[ch][start:upto] * sd \
                + self._drift[ch][start:upto] \
                + self._spike[ch][start:upto] * absol * 5
            obs = obs.astype(float).copy()
            obs[self._drop[ch][start:upto]] = np.nan
            if ch not in ("ph", "temperature"):
                obs = np.where(np.isnan(obs), obs, np.maximum(obs, 0.0))
            out[ch] = obs
        return out
