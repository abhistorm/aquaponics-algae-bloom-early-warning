import unittest

import numpy as np

from aquaponics_bloom.simulator import (PondConfig, PondSimulator, bloom_days,
                                        bloom_onsets, do_saturation,
                                        make_exogenous)


def run_pond(cfg=None, hours=24 * 30, seed=7):
    cfg = cfg or PondConfig()
    exo = make_exogenous(cfg, hours, np.random.default_rng(seed))
    return PondSimulator(cfg, hours).run(np.random.default_rng(0),
                                         exogenous=exo), exo


class TestSimulator(unittest.TestCase):
    def test_do_saturation_decreases_with_temperature(self):
        self.assertGreater(do_saturation(15.0), do_saturation(25.0))
        self.assertGreater(do_saturation(25.0), do_saturation(35.0))
        self.assertAlmostEqual(float(do_saturation(25.0)), 8.18, delta=0.25)

    def test_nitrogen_mass_balance(self):
        traj, _ = run_pond(hours=24 * 45)
        b = traj["nitrogen_bookkeeping"]
        total_in = b["initial_dissolved"] + b["algae_n_initial"] + b["n_in"]
        total_out = (b["final_dissolved"] + b["algae_n_final"]
                     + b["plant_n"] + b["n_out"])
        self.assertAlmostEqual(total_in, total_out,
                               delta=max(1.0, 0.03 * total_in))

    def test_deterministic_with_same_exogenous(self):
        a, _ = run_pond()
        b, _ = run_pond()
        for ch in ("algae", "dissolved_oxygen", "nitrate", "ph"):
            np.testing.assert_allclose(a[ch], b[ch])

    def test_light_is_zero_at_night_and_peaks_midday(self):
        traj, _ = run_pond()
        light = traj["light"].reshape(-1, 24)
        self.assertTrue(np.all(light[:, 0] == 0))
        self.assertGreater(light[:, 13].mean(), light[:, 8].mean())
        self.assertGreater(light[:, 13].mean(), 100)

    def test_diurnal_dissolved_oxygen_cycle(self):
        cfg = PondConfig(algae0=45.0, plant_biomass0=1.6, nitrate0=25.0)
        traj, _ = run_pond(cfg)
        do = traj["dissolved_oxygen"].reshape(-1, 24)
        # Photosynthesis: afternoon DO exceeds pre-dawn DO on average.
        self.assertGreater(do[:, 15].mean(), do[:, 5].mean() + 0.05)
        self.assertGreater(do.max() - do.min(), 0.3)

    def test_states_stay_in_physical_bounds(self):
        rng = np.random.default_rng(3)
        cfg = PondConfig.sample(rng)
        traj, _ = run_pond(cfg, hours=24 * 60)
        for ch in ("ammonia", "nitrite", "nitrate", "algae"):
            self.assertTrue(np.all(traj[ch] >= 0), ch)
        self.assertTrue(np.all((traj["ph"] >= 5.8) & (traj["ph"] <= 9.6)))
        self.assertTrue(np.all((traj["dissolved_oxygen"] >= 0.5)
                               & (traj["dissolved_oxygen"] <= 16.0)))

    def test_algae_respects_carrying_capacity(self):
        cfg = PondConfig(mu_max=0.09, nitrate0=40.0, algae0=30.0,
                         carrying_capacity=150.0, plant_biomass0=0.3)
        traj, _ = run_pond(cfg, hours=24 * 60)
        self.assertLess(traj["algae"].max(), 150.0 * 1.06)
        self.assertGreater(traj["algae"].max(), 80.0)  # it did bloom

    def test_nutrient_limitation_suppresses_algae(self):
        rich = PondConfig(nitrate0=35.0, feed_rate=0.03, overfeed_factor=1.8,
                          plant_biomass0=0.4)
        poor = PondConfig(nitrate0=0.5, feed_rate=0.008, overfeed_factor=0.7,
                          plant_biomass0=1.8, plant_uptake_rate=0.28)
        traj_rich, _ = run_pond(rich, hours=24 * 45)
        traj_poor, _ = run_pond(poor, hours=24 * 45)
        self.assertGreater(traj_rich["algae"].max(),
                           traj_poor["algae"].max() + 10)

    def test_shading_reduces_algae_paired(self):
        base = PondConfig(nitrate0=30.0, algae0=15.0)
        shaded = PondConfig(nitrate0=30.0, algae0=15.0, shade_fraction=0.7)
        # Same exogenous drivers for a paired comparison.
        exo = make_exogenous(base, 24 * 45, np.random.default_rng(11))
        a = PondSimulator(base, 24 * 45).run(np.random.default_rng(0),
                                             exogenous=exo)
        b = PondSimulator(shaded, 24 * 45).run(np.random.default_rng(0),
                                               exogenous=exo)
        self.assertLess(b["algae"].max(), a["algae"].max())

    def test_heavier_feeding_raises_nitrogen_load(self):
        light_feed = PondConfig(feed_rate=0.01, overfeed_factor=0.8)
        heavy_feed = PondConfig(feed_rate=0.03, overfeed_factor=1.9)
        a, _ = run_pond(light_feed, hours=24 * 45)
        b, _ = run_pond(heavy_feed, hours=24 * 45)
        self.assertGreater(b["nitrogen_bookkeeping"]["n_in"],
                           a["nitrogen_bookkeeping"]["n_in"] * 2)
        self.assertGreater(b["ammonia"].mean() + b["nitrate"].mean(),
                           a["ammonia"].mean() + a["nitrate"].mean())

    def test_bloom_onsets_and_days(self):
        algae = np.array([10, 50, 85, 90, 40, 30, 82, 95, 20], dtype=float)
        self.assertEqual(bloom_onsets(algae, min_separation_h=1), [2, 6])
        self.assertAlmostEqual(bloom_days(np.full(48, 90.0)), 2.0)
        self.assertEqual(bloom_days(np.full(48, 10.0)), 0.0)
        # Separation rule merges onsets that are too close.
        close = np.concatenate([np.full(10, 10.0), [90.0], np.full(10, 10.0),
                                [90.0], np.full(10, 10.0)])
        self.assertEqual(len(bloom_onsets(close)), 1)

    def test_temperature_has_diurnal_range(self):
        traj, _ = run_pond()
        temp = traj["temperature"].reshape(-1, 24)
        self.assertGreater((temp.max(axis=1) - temp.min(axis=1)).mean(), 1.5)

    def test_sampled_configs_are_valid(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            cfg = PondConfig.sample(rng)
            self.assertGreater(cfg.fish_biomass_kg, 0)
            self.assertGreater(cfg.mu_max, 0)
            self.assertTrue(0 <= cfg.shade_fraction < 1)


if __name__ == "__main__":
    unittest.main()
