"""Aquaponics algae-bloom early warning from multivariate sensor series.

Synthetic pond simulator + from-scratch NumPy forecaster + intervention
policy evaluation.  See README.md; all data are simulated.
"""
from .simulator import (BLOOM_THRESHOLD, PondConfig, PondSimulator,
                        bloom_days, bloom_onsets)
from .model import GradientBoostedStumps, LogisticRegressionGD

__all__ = ["BLOOM_THRESHOLD", "PondConfig", "PondSimulator", "bloom_days",
           "bloom_onsets", "GradientBoostedStumps", "LogisticRegressionGD"]
__version__ = "1.0.0"
