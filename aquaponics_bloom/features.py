"""Trailing-window feature extraction and 48 h bloom-onset labelling.

Leakage discipline: features at decision time ``t`` use only observed
samples with index < t; the label looks at true algae in (t, t+horizon].
Windows where the pond is already blooming are excluded from the task.
"""
from __future__ import annotations

import numpy as np

from .simulator import BLOOM_THRESHOLD
from .sensors import OBSERVED_CHANNELS

HORIZON_H = 48
WINDOW_H = 96
STEP_H = 6


def _nan_stats(x: np.ndarray):
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    return (float(finite[-1]), float(finite.mean()), float(finite.min()),
            float(finite.max()), float(finite.std()))


def _slope(x: np.ndarray) -> float:
    """Least-squares slope per hour, ignoring NaNs."""
    idx = np.arange(len(x), dtype=float)
    ok = np.isfinite(x)
    if ok.sum() < 3:
        return np.nan
    idx, y = idx[ok], x[ok]
    idx = idx - idx.mean()
    denom = float(idx @ idx)
    return float(idx @ (y - y.mean()) / denom) if denom > 0 else np.nan



def _channel_features(x: np.ndarray):
    """(last, mean, min, max, std, mean24, min24, max24, slope, slope24,
    missing_frac) for one trailing window, NaN-aware."""
    ok = np.isfinite(x)
    n_ok = int(ok.sum())
    if n_ok == 0:
        return (np.nan,) * 10 + (1.0,)
    y = x[ok]
    idx = np.flatnonzero(ok).astype(float)
    mean = float(y.mean())
    slope = _slope_from(idx, y)
    recent = x[-24:] if len(x) >= 24 else x
    r_ok = np.isfinite(recent)
    if r_ok.any():
        ry = recent[r_ok]
        r_idx = np.flatnonzero(r_ok).astype(float)
        r_mean, r_lo, r_hi = float(ry.mean()), float(ry.min()), float(ry.max())
        r_slope = _slope_from(r_idx, ry)
    else:
        r_mean = r_lo = r_hi = r_slope = np.nan
    return (float(y[-1]), mean, float(y.min()), float(y.max()),
            float(y.std()), r_mean, r_lo, r_hi, slope, r_slope,
            1.0 - n_ok / len(x))


def _slope_from(idx: np.ndarray, y: np.ndarray) -> float:
    if len(y) < 3:
        return np.nan
    idx_c = idx - idx.mean()
    denom = float(idx_c @ idx_c)
    return float(idx_c @ (y - y.mean()) / denom) if denom > 0 else np.nan


def extract_features(observed: dict, t: int, window: int = WINDOW_H) -> np.ndarray:
    """Feature vector at decision time t from observed history [0, t)."""
    feats: list[float] = []
    start = max(0, t - window)
    stats = {}
    algae = None
    for ch in OBSERVED_CHANNELS:
        x = np.asarray(observed[ch], dtype=float)[start:t]
        if ch == "algae":
            algae = x
        cf = _channel_features(x)
        stats[ch] = cf
        feats += cf
    log_algae = np.log1p(np.maximum(algae, 0))
    feats += [
        _slope(log_algae),                       # exponential growth rate
        _slope(log_algae[-48:]) if len(algae) >= 48 else np.nan,
        _slope(log_algae[-24:]) if len(algae) >= 24 else np.nan,
    ]
    # Cross-channel physics-flavoured features.
    do, ph = stats["dissolved_oxygen"], stats["ph"]
    nitrate_mean = stats["nitrate"][1]
    ammonia_mean = stats["ammonia"][1]
    feats += [
        do[3] - do[2],                           # diurnal DO amplitude
        ph[3] - ph[2],                           # diurnal pH amplitude
        nitrate_mean / (0.1 + ammonia_mean),
        nitrate_mean + 2 * ammonia_mean,
        stats["light"][1] * stats["temperature"][1] / 100.0,
        stats["algae"][0] * feats[-3],
    ]
    return np.asarray(feats, dtype=float)


def feature_names() -> list[str]:
    names = []
    for ch in OBSERVED_CHANNELS:
        names += [f"{ch}_last", f"{ch}_mean96", f"{ch}_min96", f"{ch}_max96",
                  f"{ch}_std96", f"{ch}_mean24", f"{ch}_min24", f"{ch}_max24",
                  f"{ch}_slope96", f"{ch}_slope24", f"{ch}_missing_frac"]
    names += ["log_algae_slope96", "log_algae_slope48", "log_algae_slope24",
              "do_amplitude", "ph_amplitude", "nitrate_ammonia_ratio",
              "available_nitrogen", "light_temp_index", "algae_x_growth"]
    return names


def label_at(true_algae: np.ndarray, t: int, horizon: int = HORIZON_H,
             threshold: float = BLOOM_THRESHOLD) -> int | None:
    """1 if a bloom onset occurs in (t, t+horizon], 0 if not, None if the
    pond is already blooming at t or the horizon runs past the record."""
    if t + horizon > len(true_algae):
        return None
    if true_algae[t - 1] >= threshold:
        return None
    future = true_algae[t:t + horizon]
    return int(np.any(future >= threshold))


def build_dataset(ponds: list[dict], horizon: int = HORIZON_H,
                  window: int = WINDOW_H, step: int = STEP_H):
    """ponds: list of {'observed':..., 'algae': true algae}.  Returns
    X, y, pond_index, decision_times."""
    X, y, pond_idx, times = [], [], [], []
    for i, pond in enumerate(ponds):
        algae = np.asarray(pond["algae"], float)
        for t in range(window, len(algae) - horizon + 1, step):
            lab = label_at(algae, t, horizon)
            if lab is None:
                continue
            X.append(extract_features(pond["observed"], t, window))
            y.append(lab)
            pond_idx.append(i)
            times.append(t)
    return (np.asarray(X), np.asarray(y), np.asarray(pond_idx),
            np.asarray(times))
