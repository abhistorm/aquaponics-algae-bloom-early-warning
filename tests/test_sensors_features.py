import unittest

import numpy as np

from aquaponics_bloom.features import (build_dataset, extract_features,
                                       feature_names, label_at)
from aquaponics_bloom.sensors import OBSERVED_CHANNELS, SensorModel
from aquaponics_bloom.simulator import PondConfig, PondSimulator, make_exogenous


def make_observed(hours=24 * 30, seed=5):
    cfg = PondConfig()
    exo = make_exogenous(cfg, hours, np.random.default_rng(seed))
    traj = PondSimulator(cfg, hours).run(np.random.default_rng(0),
                                         exogenous=exo)
    obs = SensorModel(np.random.default_rng(seed + 100), hours).observe(traj)
    return traj, obs


class TestSensors(unittest.TestCase):
    def test_sensor_adds_noise_and_dropouts(self):
        traj, obs = make_observed()
        self.assertEqual(set(obs), set(OBSERVED_CHANNELS))
        self.assertTrue(np.isnan(obs["algae"]).any())  # dropouts present
        finite = np.isfinite(obs["dissolved_oxygen"])
        self.assertFalse(np.allclose(obs["dissolved_oxygen"][finite],
                                     traj["dissolved_oxygen"][finite]))

    def test_sensor_deterministic_per_seed(self):
        traj, obs_a = make_observed()
        obs_b = SensorModel(np.random.default_rng(105),
                            len(traj["algae"])).observe(traj)
        np.testing.assert_allclose(obs_a["nitrate"], obs_b["nitrate"],
                                   equal_nan=True)

    def test_observed_values_nonnegative(self):
        _, obs = make_observed()
        for ch in ("ammonia", "nitrate", "algae", "light"):
            vals = obs[ch][np.isfinite(obs[ch])]
            self.assertTrue(np.all(vals >= 0), ch)

    def test_sensor_tracks_true_signal(self):
        traj, obs = make_observed(hours=24 * 60)
        finite = np.isfinite(obs["temperature"])
        corr = np.corrcoef(obs["temperature"][finite],
                           traj["temperature"][finite])[0, 1]
        self.assertGreater(corr, 0.95)


class TestFeaturesAndLabels(unittest.TestCase):
    def test_label_positive_negative_and_excluded(self):
        algae = np.full(300, 20.0)
        algae[150] = 90.0
        self.assertEqual(label_at(algae, 120, horizon=48), 1)   # onset in 30h
        self.assertEqual(label_at(algae, 60, horizon=48), 0)
        blooming = np.full(300, 95.0)
        self.assertIsNone(label_at(blooming, 100, horizon=48))
        self.assertIsNone(label_at(algae, 280, horizon=48))     # past record

    def test_label_horizon_boundary(self):
        algae = np.full(300, 20.0)
        algae[168] = 90.0  # exactly t+48 for t=120: outside (t, t+48] slice
        self.assertEqual(label_at(algae, 120, horizon=48), 0)
        algae[167] = 90.0
        self.assertEqual(label_at(algae, 120, horizon=48), 1)

    def test_feature_vector_length_matches_names(self):
        _, obs = make_observed()
        feats = extract_features(obs, t=400)
        self.assertEqual(len(feats), len(feature_names()))
        self.assertEqual(len(set(feature_names())), len(feature_names()))

    def test_no_leakage_from_future(self):
        _, obs = make_observed()
        t = 400
        before = extract_features(obs, t)
        mutated = {ch: v.copy() for ch, v in obs.items()}
        for ch in mutated:
            mutated[ch][t:] = 9999.0  # future must not matter
        np.testing.assert_allclose(before, extract_features(mutated, t),
                                   equal_nan=True)
        mutated_past = {ch: v.copy() for ch, v in obs.items()}
        mutated_past["algae"][t - 10] = 500.0
        self.assertFalse(np.allclose(before,
                                     extract_features(mutated_past, t),
                                     equal_nan=True))

    def test_growth_slope_feature_sign(self):
        hours = 300
        obs = {ch: np.full(hours, 5.0) for ch in OBSERVED_CHANNELS}
        obs["algae"] = 5.0 * np.exp(0.01 * np.arange(hours))
        feats = extract_features(obs, t=250)
        idx = feature_names().index("log_algae_slope24")
        self.assertGreater(feats[idx], 0.005)
        obs["algae"] = 50.0 * np.exp(-0.01 * np.arange(hours))
        feats = extract_features(obs, t=250)
        self.assertLess(feats[idx], -0.005)

    def test_build_dataset_shapes_and_labels(self):
        ponds = []
        for seed in (1, 2):
            traj, obs = make_observed(seed=seed)
            ponds.append({"observed": obs, "algae": traj["algae"]})
        X, y, pond_idx, times = build_dataset(ponds)
        self.assertEqual(X.shape[0], len(y))
        self.assertEqual(X.shape[1], len(feature_names()))
        self.assertTrue(set(np.unique(y)) <= {0, 1})
        self.assertTrue(set(np.unique(pond_idx)) == {0, 1})
        self.assertTrue(np.all(np.diff(times[pond_idx == 0]) == 6))
        self.assertGreaterEqual(times.min(), 96)


if __name__ == "__main__":
    unittest.main()
