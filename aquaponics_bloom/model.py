"""Forecasting models implemented from scratch in NumPy.

* ``GradientBoostedStumps``: gradient boosting of decision stumps under
  logistic loss, Newton leaf values, quantile threshold search.
* ``LogisticRegressionGD``: standardised logistic regression baseline.
Both impute NaNs with training medians stored at fit time.
"""
from __future__ import annotations

import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class _MedianImputer:
    def fit(self, X):
        self.medians_ = np.nanmedian(X, axis=0)
        self.medians_ = np.where(np.isfinite(self.medians_), self.medians_, 0.0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        bad = ~np.isfinite(X)
        if bad.any():
            rows, cols = np.where(bad)
            X[rows, cols] = self.medians_[cols]
        return X


class GradientBoostedStumps:
    def __init__(self, n_estimators: int = 350, learning_rate: float = 0.07,
                 l2: float = 1.0, min_leaf: int = 40, n_thresholds: int = 24,
                 subsample: float = 0.8, seed: int = 0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.l2 = l2
        self.min_leaf = min_leaf
        self.n_thresholds = n_thresholds
        self.subsample = subsample
        self.seed = seed

    def fit(self, X, y):
        X = self._imputer_fit(X)
        y = np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.seed)
        prior = np.clip(y.mean(), 1e-4, 1 - 1e-4)
        self.init_ = float(np.log(prior / (1 - prior)))
        score = np.full(len(y), self.init_)
        # Candidate thresholds per feature from training quantiles.
        qs = np.linspace(0.03, 0.97, self.n_thresholds)
        thresholds = [np.unique(np.quantile(X[:, j], qs))
                      for j in range(X.shape[1])]
        self.stumps_ = []  # (feature, threshold, left_value, right_value)
        self.train_loss_ = []
        for _ in range(self.n_estimators):
            p = _sigmoid(score)
            resid = y - p
            hess = np.maximum(p * (1 - p), 1e-6)
            if self.subsample < 1.0:
                idx = rng.choice(len(y), int(self.subsample * len(y)),
                                 replace=False)
            else:
                idx = np.arange(len(y))
            best = None  # (gain, feature, threshold)
            for j in range(X.shape[1]):
                col = X[idx, j]
                order = np.argsort(col)
                col_s, r_s, h_s = col[order], resid[idx][order], hess[idx][order]
                cum_r = np.cumsum(r_s)
                cum_h = np.cumsum(h_s)
                total_r, total_h = cum_r[-1], cum_h[-1]
                # split positions just after each candidate threshold value
                pos = np.searchsorted(col_s, thresholds[j], side="right") - 1
                pos = pos[(pos >= self.min_leaf - 1)
                          & (len(col_s) - pos - 1 >= self.min_leaf)]
                if len(pos) == 0:
                    continue
                rl, hl = cum_r[pos], cum_h[pos]
                rr, hr = total_r - rl, total_h - hl
                gains = rl**2 / (hl + self.l2) + rr**2 / (hr + self.l2) \
                    - total_r**2 / (total_h + self.l2)
                k = int(np.argmax(gains))
                if best is None or gains[k] > best[0]:
                    best = (float(gains[k]), j, float(col_s[pos[k]]))
            if best is None or best[0] <= 0:
                break
            _, j, thr = best
            left = X[:, j] <= thr
            rl, hl = resid[left].sum(), hess[left].sum()
            rr, hr = resid[~left].sum(), hess[~left].sum()
            lv = float(rl / (hl + self.l2))
            rv = float(rr / (hr + self.l2))
            self.stumps_.append((j, thr, lv, rv))
            score += self.learning_rate * np.where(left, lv, rv)
            p = _sigmoid(score)
            self.train_loss_.append(float(-np.mean(
                y * np.log(np.clip(p, 1e-9, 1)) +
                (1 - y) * np.log(np.clip(1 - p, 1e-9, 1)))))
        return self

    def _imputer_fit(self, X):
        self.imputer_ = _MedianImputer().fit(np.asarray(X, float))
        return self.imputer_.transform(X)

    def decision_function(self, X):
        X = self.imputer_.transform(X)
        if len(X) == 1:  # pure-Python path: policies predict one row at a time
            row = X[0]
            score = self.init_
            for j, thr, lv, rv in self.stumps_:
                score += self.learning_rate * (lv if row[j] <= thr else rv)
            return np.array([score])
        score = np.full(len(X), self.init_)
        for j, thr, lv, rv in self.stumps_:
            score += self.learning_rate * np.where(X[:, j] <= thr, lv, rv)
        return score

    def predict_proba(self, X):
        return _sigmoid(self.decision_function(X))

    def feature_importance(self, n_features: int) -> np.ndarray:
        imp = np.zeros(n_features)
        for j, _thr, lv, rv in self.stumps_:
            imp[j] += abs(lv - rv)
        total = imp.sum()
        return imp / total if total > 0 else imp


class LogisticRegressionGD:
    def __init__(self, epochs: int = 600, lr: float = 0.15, l2: float = 1e-3):
        self.epochs, self.lr, self.l2 = epochs, lr, l2

    def fit(self, X, y):
        self.imputer_ = _MedianImputer().fit(np.asarray(X, float))
        X = self.imputer_.transform(X)
        self.mean_, self.std_ = X.mean(0), X.std(0) + 1e-9
        Xs = (X - self.mean_) / self.std_
        y = np.asarray(y, dtype=float)
        w = np.zeros(X.shape[1])
        b = float(np.log(np.clip(y.mean(), 1e-4, 1 - 1e-4) /
                          (1 - np.clip(y.mean(), 1e-4, 1 - 1e-4))))
        # class weighting so the minority (bloom) class is not ignored
        pos_w = (len(y) - y.sum()) / max(y.sum(), 1)
        weights = np.where(y > 0, pos_w, 1.0)
        weights /= weights.mean()
        for _ in range(self.epochs):
            p = _sigmoid(Xs @ w + b)
            err = (p - y) * weights
            w -= self.lr * (Xs.T @ err / len(y) + self.l2 * w)
            b -= self.lr * err.mean()
        self.w_, self.b_ = w, b
        return self

    def predict_proba(self, X):
        X = self.imputer_.transform(X)
        return _sigmoid((X - self.mean_) / self.std_ @ self.w_ + self.b_)
