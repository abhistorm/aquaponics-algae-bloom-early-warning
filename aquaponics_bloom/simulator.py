"""Coupled aquaponics pond simulator (synthetic, hourly time step).

State variables
---------------
ammonia, nitrite, nitrate : mg/L nitrogen species
dissolved_oxygen          : mg/L
ph                        : pH units
temperature               : deg C (exogenous weather + diurnal cycle)
light                     : photosynthetically active radiation, umol/m2/s
algae                     : chlorophyll-a proxy, ug/L
plant_biomass             : relative units (grows slowly, drives uptake)

Processes modelled: fish feeding waste, two-step nitrification, plant
nutrient uptake, algae logistic growth with light/nutrient/temperature
limitation, photosynthesis/respiration/reaeration for dissolved oxygen,
and a buffered pH balance.  All parameters are plausible-order synthetic
values chosen for a forecasting benchmark, NOT calibrated to a real farm.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

BLOOM_THRESHOLD = 80.0  # ug/L chlorophyll-a proxy defining a bloom


def do_saturation(temp_c: np.ndarray | float):
    """Oxygen saturation concentration (mg/L), standard polynomial approx."""
    t = np.asarray(temp_c, dtype=float)
    return 14.652 - 0.41022 * t + 0.007991 * t**2 - 0.000077774 * t**3


@dataclass
class PondConfig:
    """Per-pond randomised parameters (drawn once per pond-season)."""

    fish_biomass_kg: float = 40.0
    plant_biomass0: float = 1.0
    feed_rate: float = 0.02          # fraction of fish biomass per day
    overfeed_factor: float = 1.0     # >1 means chronic overfeeding
    volume_m3: float = 10.0
    shade_fraction: float = 0.0      # permanent shading 0..0.8
    mu_max: float = 0.055            # algae max growth rate, /h
    carrying_capacity: float = 190.0  # ug/L
    algae0: float = 8.0
    nitrate0: float = 12.0
    temp_offset: float = 0.0
    plant_uptake_rate: float = 0.16  # mg/L/h nitrate at biomass=1, saturating
    nitrification_rate: float = 0.45  # /h ammonia -> nitrite at reference
    exchange_rate: float = 0.0015    # /h background water exchange

    @classmethod
    def sample(cls, rng: np.random.Generator) -> "PondConfig":
        return cls(
            fish_biomass_kg=float(rng.uniform(25, 70)),
            plant_biomass0=float(rng.uniform(0.5, 1.8)),
            feed_rate=float(rng.uniform(0.012, 0.03)),
            overfeed_factor=float(rng.uniform(0.8, 1.9)),
            volume_m3=float(rng.uniform(6, 16)),
            shade_fraction=float(rng.uniform(0.0, 0.45)),
            mu_max=float(rng.uniform(0.045, 0.088)),
            carrying_capacity=float(rng.uniform(150, 240)),
            algae0=float(rng.uniform(3, 20)),
            nitrate0=float(rng.uniform(4, 26)),
            temp_offset=float(rng.uniform(-2.5, 3.5)),
            plant_uptake_rate=float(rng.uniform(0.08, 0.28)),
            nitrification_rate=float(rng.uniform(0.4, 1.0)),
            exchange_rate=float(rng.uniform(0.0005, 0.004)),
        )


@dataclass
class Exogenous:
    """Pre-generated weather / feeding drivers, shared across paired runs."""

    temperature: np.ndarray
    light_clear: np.ndarray   # clear-sky PAR before cloud/shade
    cloud_factor: np.ndarray  # 0..1 multiplier
    feed_pulse: np.ndarray    # kg feed delivered in that hour
    sensor_noise: dict = field(default_factory=dict)


def make_exogenous(cfg: PondConfig, hours: int, rng: np.random.Generator) -> Exogenous:
    t = np.arange(hours)
    hour_of_day = t % 24
    # Slow weather: AR(1) temperature anomaly + seasonal drift.
    anomaly = np.zeros(hours)
    eps = rng.normal(0, 0.55, hours)
    for i in range(1, hours):
        anomaly[i] = 0.985 * anomaly[i - 1] + eps[i] * np.sqrt(1 - 0.985**2) * 4.0
    seasonal = 2.0 * np.sin(2 * np.pi * t / (24 * 60) + rng.uniform(0, 6.28))
    diurnal = 1.6 * np.sin(2 * np.pi * (hour_of_day - 9) / 24)
    temperature = 24.0 + cfg.temp_offset + seasonal + anomaly + diurnal
    temperature = np.clip(temperature, 16.0, 34.0)

    # Daylight PAR: zero at night, peak early afternoon.
    daylight = np.clip(np.sin(np.pi * (hour_of_day - 6) / 13.0), 0, None)
    daylight = np.where((hour_of_day >= 6) & (hour_of_day <= 19), daylight, 0.0)
    light_clear = 1500.0 * daylight**1.3
    # Cloud cover: AR(1) in logit-ish space, clipped.
    cloud_raw = np.zeros(hours)
    ceps = rng.normal(0, 1, hours)
    for i in range(1, hours):
        cloud_raw[i] = 0.97 * cloud_raw[i - 1] + ceps[i] * np.sqrt(1 - 0.97**2)
    cloud_factor = np.clip(0.78 + 0.35 * cloud_raw, 0.15, 1.0)

    # Feeding twice daily (08:00, 16:00); occasional overfeed events and
    # occasional missed feeds.  Amount scales with biomass and pond config.
    feed = np.zeros(hours)
    daily_kg = cfg.fish_biomass_kg * cfg.feed_rate * cfg.overfeed_factor
    for h in range(hours):
        if hour_of_day[h] in (8, 16):
            amount = daily_kg / 2.0 * rng.uniform(0.85, 1.15)
            r = rng.random()
            if r < 0.04:
                amount *= rng.uniform(1.8, 2.6)   # overfeed event
            elif r < 0.07:
                amount = 0.0                       # missed feed
            feed[h] = amount
    return Exogenous(temperature, light_clear, cloud_factor, feed)


@dataclass
class Intervention:
    """Active intervention multipliers for one hour."""

    shade: float = 0.0            # extra shade fraction 0..1
    feed_multiplier: float = 1.0
    exchange_rate: float = 0.0    # extra /h exchange with clean water


NO_INTERVENTION = Intervention()


class PondSimulator:
    """Simulate one pond-season. ``policy`` (optional) is called every
    ``policy_interval`` hours with the observed history so far and returns
    an :class:`Intervention` that stays active until the next call."""

    CHANNELS = ("ammonia", "nitrite", "nitrate", "dissolved_oxygen", "ph",
                "temperature", "light", "algae", "plant_biomass", "feed")

    def __init__(self, cfg: PondConfig, hours: int = 24 * 60):
        self.cfg = cfg
        self.hours = hours

    def run(self, rng: np.random.Generator, policy=None, policy_interval: int = 6,
            exogenous: Exogenous | None = None, sensor_model=None) -> dict:
        cfg, H = self.cfg, self.hours
        exo = exogenous if exogenous is not None else make_exogenous(cfg, H, rng)
        out = {c: np.zeros(H) for c in self.CHANNELS}
        ammonia, nitrite, nitrate = 0.25, 0.05, cfg.nitrate0
        algae, plant = cfg.algae0, cfg.plant_biomass0
        do = float(do_saturation(exo.temperature[0])) * 0.92
        ph = 7.2
        # Nitrogen bookkeeping for mass-balance tests: cumulative inputs and
        # removals (mg/L equivalents).  Algae/plant nitrogen is tracked as a
        # sink pool so total N can be reconciled.
        n_in = 0.0        # feed nitrogen entering water
        n_out = 0.0       # exchange + plant harvest-equivalent removal
        algae_n = algae * 0.01   # ug/L chl -> mg/L N, synthetic conversion
        plant_n = 0.0
        active = NO_INTERVENTION
        intervention_hours = {"shade": 0, "feed_cut": 0, "exchange": 0}
        observed_history = []  # filled by sensor model, for policies

        for h in range(H):
            temp = float(exo.temperature[h])
            light = float(exo.light_clear[h] * exo.cloud_factor[h]
                          * (1 - cfg.shade_fraction) * (1 - active.shade))
            feed_kg = float(exo.feed_pulse[h] * active.feed_multiplier)
            if active.shade > 0:
                intervention_hours["shade"] += 1
            if active.feed_multiplier < 1:
                intervention_hours["feed_cut"] += 1
            if active.exchange_rate > 0:
                intervention_hours["exchange"] += 1

            # --- nitrogen inputs: uneaten feed + fish excretion -----------
            # ~35 g N per kg feed, 70% reaches water; spread over volume.
            feed_n = feed_kg * 35_000 * 0.45 / (cfg.volume_m3 * 1000)  # mg/L
            ammonia += feed_n
            n_in += feed_n

            # --- nitrification (oxygen + temperature dependent) -----------
            temp_f = 2.0 ** ((temp - 25.0) / 10.0)
            do_f = do / (do + 1.5)
            r1 = cfg.nitrification_rate * temp_f * do_f * ammonia
            r1 = min(r1, ammonia)
            ammonia -= r1
            nitrite += r1
            r2 = cfg.nitrification_rate * 1.4 * temp_f * do_f * nitrite
            r2 = min(r2, nitrite)
            nitrite -= r2
            nitrate += r2

            # --- plant uptake (light dependent, Michaelis-Menten) --------
            light_f_plant = light / (light + 250.0)
            uptake = cfg.plant_uptake_rate * plant * light_f_plant \
                * nitrate / (nitrate + 4.0)
            uptake = min(uptake, nitrate)
            nitrate -= uptake
            plant_n += uptake
            plant += 0.0012 * plant * light_f_plant * nitrate / (nitrate + 4.0)
            plant = min(plant, 3.0)

            # --- denitrification (anaerobic zones in media beds) ---------
            denit = 0.0022 * nitrate
            nitrate -= denit
            n_out += denit

            # --- algae growth: logistic x light x nutrient x temperature --
            nutrient = nitrate + 2.0 * ammonia
            nutrient_f = nutrient / (nutrient + 4.0)
            light_f = light / (light + 220.0)
            temp_f_algae = float(np.exp(-((temp - 28.0) / 7.0) ** 2))
            growth = cfg.mu_max * light_f * nutrient_f * temp_f_algae \
                * algae * (1.0 - algae / cfg.carrying_capacity)
            mortality = 0.004 * algae
            d_algae = growth - mortality
            # Algae nitrogen uptake proportional to net growth.
            n_need = max(d_algae, 0.0) * 0.01
            from_nitrate = min(n_need * 0.8, nitrate)
            from_ammonia = min(n_need - from_nitrate, ammonia)
            nitrate -= from_nitrate
            ammonia -= from_ammonia
            algae_n += from_nitrate + from_ammonia
            if d_algae < 0:  # remineralisation of dead algae
                released = min(-d_algae * 0.01, algae_n)
                algae_n -= released
                ammonia += released * 0.7
                n_out += released * 0.3  # settled / denitrified fraction
            algae = max(algae + d_algae, 0.05)

            # --- dissolved oxygen -----------------------------------------
            photosynthesis = (0.006 * algae + 0.35 * plant) * light_f
            respiration = 0.0016 * algae + 0.04 * plant \
                + 0.0016 * cfg.fish_biomass_kg / cfg.volume_m3 * 10
            nitrification_o2 = 3.4 * r1 + 1.1 * r2
            reaeration = 0.45 * (float(do_saturation(temp)) - do)  # aerated system
            do += photosynthesis - respiration - nitrification_o2 + reaeration
            do = float(np.clip(do, 0.5, 16.0))

            # --- pH: photosynthesis up, respiration/nitrification down ----
            ph += 0.055 * (photosynthesis - respiration) - 0.03 * r1 \
                + 0.02 * (7.2 - ph)
            ph = float(np.clip(ph, 5.8, 9.6))

            # --- water exchange (background + intervention) ---------------
            exch = cfg.exchange_rate + active.exchange_rate
            if exch > 0:
                removed = exch * (ammonia + nitrite + nitrate)
                ammonia *= (1 - exch)
                nitrite *= (1 - exch)
                nitrate *= (1 - exch)
                algae_out = algae * exch
                algae -= algae_out
                algae_n *= (1 - exch)
                n_out += removed + algae_out * 0.01
                do += exch * (float(do_saturation(temp)) - do)

            ammonia = max(ammonia, 0.0)
            nitrite = max(nitrite, 0.0)
            nitrate = max(nitrate, 0.0)

            out["ammonia"][h] = ammonia
            out["nitrite"][h] = nitrite
            out["nitrate"][h] = nitrate
            out["dissolved_oxygen"][h] = do
            out["ph"][h] = ph
            out["temperature"][h] = temp
            out["light"][h] = light
            out["algae"][h] = algae
            out["plant_biomass"][h] = plant
            out["feed"][h] = feed_kg

            # --- policy hook ----------------------------------------------
            if policy is not None and (h + 1) % policy_interval == 0 and h + 1 < H:
                if sensor_model is not None:
                    obs = sensor_model.observe_partial(out, h + 1, window=192)
                else:
                    obs = {c: out[c][:h + 1] for c in self.CHANNELS}
                active = policy.decide(obs, h + 1) or NO_INTERVENTION

        out["exogenous"] = exo
        out["config"] = cfg
        out["intervention_hours"] = intervention_hours
        out["nitrogen_bookkeeping"] = {
            "n_in": n_in, "n_out": n_out,
            "initial_dissolved": 0.25 + 0.05 + cfg.nitrate0,
            "final_dissolved": float(ammonia + nitrite + nitrate),
            "algae_n_final": float(algae_n),
            "algae_n_initial": cfg.algae0 * 0.01,
            "plant_n": float(plant_n),
        }
        return out


def bloom_onsets(algae: np.ndarray, threshold: float = BLOOM_THRESHOLD,
                 min_separation_h: int = 24 * 7) -> list[int]:
    """Hours where algae crosses ``threshold`` upward, separated in time."""
    onsets, last = [], -min_separation_h
    above = algae >= threshold
    for h in range(1, len(algae)):
        if above[h] and not above[h - 1] and h - last >= min_separation_h:
            onsets.append(h)
            last = h
    return onsets


def bloom_days(algae: np.ndarray, threshold: float = BLOOM_THRESHOLD) -> float:
    return float(np.sum(algae >= threshold) / 24.0)
