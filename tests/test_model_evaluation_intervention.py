import unittest

import numpy as np

from aquaponics_bloom.evaluation import (average_precision, best_f1_threshold,
                                         precision_recall, roc_auc,
                                         warning_lead_times)
from aquaponics_bloom.intervention import (ChlorophyllRulePolicy,
                                           RiskTriggeredPolicy,
                                           intervention_cost)
from aquaponics_bloom.model import GradientBoostedStumps, LogisticRegressionGD
from aquaponics_bloom.sensors import SensorModel
from aquaponics_bloom.simulator import (PondConfig, PondSimulator,
                                        make_exogenous)


def separable(n=800, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.25).astype(int)
    X = rng.normal(0, 1, (n, 6))
    X[y == 1, 0] += 2.2
    X[y == 1, 1] += 1.2
    return X, y


class TestModel(unittest.TestCase):
    def test_gradient_boosted_stumps_learns(self):
        X, y = separable()
        model = GradientBoostedStumps(n_estimators=150, seed=0).fit(X, y)
        proba = model.predict_proba(X)
        self.assertTrue(np.all((proba >= 0) & (proba <= 1)))
        self.assertGreater(roc_auc(y, proba), 0.9)
        self.assertGreater(len(model.stumps_), 20)

    def test_training_loss_decreases(self):
        X, y = separable()
        model = GradientBoostedStumps(n_estimators=120, seed=0).fit(X, y)
        self.assertLess(model.train_loss_[-1], model.train_loss_[0])

    def test_model_handles_nan_inputs(self):
        X, y = separable()
        X[::7, 0] = np.nan
        X[::11, 3] = np.nan
        model = GradientBoostedStumps(n_estimators=60, seed=0).fit(X, y)
        proba = model.predict_proba(X)
        self.assertTrue(np.all(np.isfinite(proba)))
        self.assertGreater(roc_auc(y, proba), 0.85)

    def test_logistic_baseline_learns(self):
        X, y = separable()
        model = LogisticRegressionGD(epochs=300).fit(X, y)
        self.assertGreater(roc_auc(y, model.predict_proba(X)), 0.88)

    def test_feature_importance_normalised(self):
        X, y = separable()
        model = GradientBoostedStumps(n_estimators=80, seed=0).fit(X, y)
        imp = model.feature_importance(X.shape[1])
        self.assertAlmostEqual(float(imp.sum()), 1.0, places=6)
        self.assertEqual(int(np.argmax(imp)), 0)  # strongest signal feature


class TestEvaluation(unittest.TestCase):
    def test_roc_auc_extremes_and_ties(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertEqual(roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])), 0.0)
        self.assertAlmostEqual(roc_auc(y, np.full(4, 0.5)), 0.5)

    def test_average_precision(self):
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(
            average_precision(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        rng = np.random.default_rng(0)
        y_big = (rng.random(4000) < 0.1).astype(int)
        ap_random = average_precision(y_big, rng.random(4000))
        self.assertAlmostEqual(ap_random, 0.1, delta=0.04)

    def test_precision_recall_known_values(self):
        y = np.array([1, 1, 0, 0, 1, 0])
        pred = np.array([1, 0, 1, 0, 1, 0])
        p, r = precision_recall(y, pred)
        self.assertAlmostEqual(p, 2 / 3)
        self.assertAlmostEqual(r, 2 / 3)

    def test_best_f1_threshold_separates(self):
        y = np.array([0] * 50 + [1] * 50)
        score = np.concatenate([np.linspace(0, 0.4, 50),
                                np.linspace(0.6, 1.0, 50)])
        thr, f1 = best_f1_threshold(y, score)
        self.assertGreater(f1, 0.95)
        self.assertTrue(0.4 < thr <= 1.0)

    def test_warning_lead_times(self):
        alerts = np.array([100, 130, 500])  # 500 is after second onset
        res = warning_lead_times([160, 400], alerts, max_lookback_h=120)
        self.assertEqual(res["n_onsets"], 2)
        self.assertEqual(res["n_detected"], 1)  # onset 400: no alert before
        self.assertEqual(res["median_lead_h"], 60.0)  # earliest alert used

    def test_lead_time_ignores_alerts_after_onset(self):
        res = warning_lead_times([200], np.array([210, 300]))
        self.assertEqual(res["n_detected"], 0)


class _StubModel:
    def __init__(self, prob):
        self.prob = prob

    def predict_proba(self, X):
        return np.full(len(X), self.prob)


def flat_observed(hours=300, algae_level=10.0):
    from aquaponics_bloom.sensors import OBSERVED_CHANNELS
    obs = {ch: np.full(hours, 5.0) for ch in OBSERVED_CHANNELS}
    obs["algae"] = np.full(hours, algae_level)
    return obs


class TestIntervention(unittest.TestCase):
    def test_risk_policy_triggers_and_cools_down(self):
        policy = RiskTriggeredPolicy(_StubModel(0.99), threshold=0.5,
                                     kind="shade", duration_h=96,
                                     cooldown_h=72)
        obs = flat_observed()
        first = policy.decide(obs, t=120)
        self.assertGreater(first.shade, 0)
        self.assertEqual(policy.n_triggers, 1)
        # Still active during duration, no new trigger counted.
        policy.decide(obs, t=150)
        self.assertEqual(policy.n_triggers, 1)
        # Cooldown: after duration ends but before cooldown expires.
        during_cooldown = policy.decide(obs, t=120 + 96 + 10)
        self.assertEqual(during_cooldown.shade, 0)
        self.assertEqual(policy.n_triggers, 1)

    def test_risk_policy_quiet_below_threshold(self):
        policy = RiskTriggeredPolicy(_StubModel(0.01), threshold=0.5)
        action = policy.decide(flat_observed(), t=200)
        self.assertEqual(action.shade, 0)
        self.assertEqual(policy.n_triggers, 0)

    def test_unknown_intervention_rejected(self):
        with self.assertRaises(ValueError):
            RiskTriggeredPolicy(_StubModel(0.5), 0.5, kind="magic")

    def test_chlorophyll_rule_triggers_on_rise_only(self):
        rising = flat_observed()
        rising["algae"] = np.concatenate([np.full(200, 15.0),
                                          np.linspace(15, 60, 100)])
        policy = ChlorophyllRulePolicy(level=38.0)
        action = policy.decide(rising, t=300)
        self.assertGreater(action.shade, 0)
        flat = ChlorophyllRulePolicy(level=38.0)
        action = flat.decide(flat_observed(algae_level=20.0), t=300)
        self.assertEqual(action.shade, 0)

    def test_intervention_cost_accounting(self):
        cost = intervention_cost({"shade": 24, "feed_cut": 48,
                                  "exchange": 0})
        self.assertAlmostEqual(cost, 4.0 + 12.0)

    def test_combined_intervention_reduces_peak_algae_paired(self):
        cfg = PondConfig(mu_max=0.085, nitrate0=32.0, algae0=18.0,
                         plant_biomass0=0.4, overfeed_factor=1.8,
                         feed_rate=0.028)
        hours = 24 * 45
        exo = make_exogenous(cfg, hours, np.random.default_rng(9))
        baseline = PondSimulator(cfg, hours).run(np.random.default_rng(0),
                                                 exogenous=exo)
        policy = RiskTriggeredPolicy(_StubModel(0.99), threshold=0.5,
                                     kind="combined", duration_h=96,
                                     cooldown_h=24)
        sensor = SensorModel(np.random.default_rng(9), hours)
        treated = PondSimulator(cfg, hours).run(
            np.random.default_rng(0), policy=policy, exogenous=exo,
            sensor_model=sensor)
        self.assertGreater(policy.n_triggers, 0)
        self.assertLess(treated["algae"].max(), baseline["algae"].max())


if __name__ == "__main__":
    unittest.main()
