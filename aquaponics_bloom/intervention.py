"""Intervention policies evaluated counterfactually inside the simulator.

A policy is consulted every 6 simulated hours with the *observed* sensor
history only.  When its trigger fires it applies a fixed intervention
(shading / feeding cut / water exchange / combined) for a fixed duration,
then cools down.  Costs are synthetic per-day figures in arbitrary
currency units, stated explicitly so the trade-off is auditable.
"""
from __future__ import annotations

import numpy as np

from .features import extract_features
from .simulator import Intervention, NO_INTERVENTION

# Synthetic daily costs (currency units / day while active).
COSTS_PER_DAY = {"shade": 4.0, "feed_cut": 6.0, "exchange": 9.0}

INTERVENTIONS = {
    "shade": Intervention(shade=0.65),
    "feed_cut": Intervention(feed_multiplier=0.45),
    "exchange": Intervention(exchange_rate=0.012),
    "combined": Intervention(shade=0.65, feed_multiplier=0.45,
                             exchange_rate=0.012),
}


def intervention_cost(hours: dict) -> float:
    return sum(hours[k] / 24.0 * COSTS_PER_DAY[k] for k in COSTS_PER_DAY)


class RiskTriggeredPolicy:
    """Trigger ``kind`` intervention when model risk >= threshold."""

    def __init__(self, model, threshold: float, kind: str = "combined",
                 duration_h: int = 96, cooldown_h: int = 72):
        if kind not in INTERVENTIONS:
            raise ValueError(f"unknown intervention {kind!r}")
        self.model, self.threshold, self.kind = model, threshold, kind
        self.duration_h, self.cooldown_h = duration_h, cooldown_h
        self.active_until = -1
        self.next_allowed = 0
        self.n_triggers = 0
        self.trigger_times: list[int] = []

    def decide(self, observed: dict, t: int) -> Intervention:
        if t < self.active_until:
            return INTERVENTIONS[self.kind]
        if t < self.next_allowed or t < 96:
            return NO_INTERVENTION
        t_eff = min(t, len(observed["algae"]))
        feats = extract_features(observed, t_eff).reshape(1, -1)
        risk = float(self.model.predict_proba(feats)[0])
        if risk >= self.threshold:
            self.n_triggers += 1
            self.trigger_times.append(t)
            self.active_until = t + self.duration_h
            self.next_allowed = self.active_until + self.cooldown_h
            return INTERVENTIONS[self.kind]
        return NO_INTERVENTION


class ChlorophyllRulePolicy:
    """Baseline trigger: observed chlorophyll above a level and rising."""

    def __init__(self, level: float = 38.0, kind: str = "combined",
                 duration_h: int = 96, cooldown_h: int = 72):
        self.level, self.kind = level, kind
        self.duration_h, self.cooldown_h = duration_h, cooldown_h
        self.active_until = -1
        self.next_allowed = 0
        self.n_triggers = 0
        self.trigger_times: list[int] = []

    def decide(self, observed: dict, t: int) -> Intervention:
        if t < self.active_until:
            return INTERVENTIONS[self.kind]
        if t < self.next_allowed or t < 96:
            return NO_INTERVENTION
        algae = np.asarray(observed["algae"], float)
        recent = algae[-24:]
        recent = recent[np.isfinite(recent)]
        earlier = algae[-72:-24]
        earlier = earlier[np.isfinite(earlier)]
        if len(recent) and len(earlier) and recent.mean() >= self.level \
                and recent.mean() > earlier.mean() * 1.15:
            self.n_triggers += 1
            self.trigger_times.append(t)
            self.active_until = t + self.duration_h
            self.next_allowed = self.active_until + self.cooldown_h
            return INTERVENTIONS[self.kind]
        return NO_INTERVENTION
