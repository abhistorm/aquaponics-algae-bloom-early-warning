"""End-to-end experiment: simulate ponds, train forecaster, evaluate
warning lead time, and counterfactually evaluate intervention policies.

Everything is synthetic and seeded; rerunning with the same arguments
reproduces the same numbers.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .evaluation import (average_precision, best_f1_threshold,
                         precision_recall, pr_curve, roc_auc, roc_curve,
                         warning_lead_times)
from .features import build_dataset, extract_features, feature_names
from .intervention import (ChlorophyllRulePolicy, RiskTriggeredPolicy,
                           intervention_cost)
from .model import GradientBoostedStumps, LogisticRegressionGD
from .sensors import SensorModel
from .simulator import (BLOOM_THRESHOLD, PondConfig, PondSimulator,
                        bloom_days, bloom_onsets, make_exogenous)

HOURS = 24 * 60


def simulate_ponds(n_ponds: int, seed: int = 42) -> list[dict]:
    ponds = []
    for i in range(n_ponds):
        cfg = PondConfig.sample(np.random.default_rng(seed * 10000 + i))
        exo = make_exogenous(cfg, HOURS, np.random.default_rng(seed * 20000 + i))
        traj = PondSimulator(cfg, HOURS).run(
            np.random.default_rng(0), exogenous=exo)
        sensor = SensorModel(np.random.default_rng(seed * 30000 + i), HOURS)
        ponds.append({
            "index": i, "config": cfg, "exogenous": exo,
            "trajectory": traj, "observed": sensor.observe(traj),
            "algae": traj["algae"], "sensor_seed": seed * 30000 + i,
        })
    return ponds


def _metrics(y, score, threshold=None):
    out = {"roc_auc": roc_auc(y, score), "pr_auc": average_precision(y, score)}
    if threshold is not None:
        p, r = precision_recall(y, (score >= threshold).astype(int))
        out.update({"precision": p, "recall": r,
                    "f1": 2 * p * r / (p + r) if p + r else 0.0})
    return out


def evaluate_interventions(ponds, model, threshold):
    """Paired counterfactuals: identical config, weather, feeding and
    sensor-noise sequences; only the policy changes."""
    policies = ["none", "shade", "feed_cut", "exchange",
                "combined_model", "combined_rule"]
    rows = {name: [] for name in policies}
    for pond in ponds:
        for name in policies:
            if name == "none":
                traj = pond["trajectory"]
                rows[name].append({
                    "bloom_days": bloom_days(traj["algae"]),
                    "peak_algae": float(traj["algae"].max()),
                    "min_do": float(traj["dissolved_oxygen"].min()),
                    "cost": 0.0, "triggers": 0})
                continue
            if name == "combined_rule":
                policy = ChlorophyllRulePolicy(kind="combined")
            else:
                kind = "combined" if name == "combined_model" else name
                policy = RiskTriggeredPolicy(model, threshold, kind=kind)
            sensor = SensorModel(np.random.default_rng(pond["sensor_seed"]),
                                 HOURS)
            traj = PondSimulator(pond["config"], HOURS).run(
                np.random.default_rng(0), policy=policy,
                exogenous=pond["exogenous"], sensor_model=sensor)
            rows[name].append({
                "bloom_days": bloom_days(traj["algae"]),
                "peak_algae": float(traj["algae"].max()),
                "min_do": float(traj["dissolved_oxygen"].min()),
                "cost": intervention_cost(traj["intervention_hours"]),
                "triggers": policy.n_triggers})
    summary = {}
    base = np.array([r["bloom_days"] for r in rows["none"]])
    for name in policies:
        bd = np.array([r["bloom_days"] for r in rows[name]])
        cost = np.array([r["cost"] for r in rows[name]])
        avoided = base - bd
        summary[name] = {
            "mean_bloom_days": float(bd.mean()),
            "median_bloom_days": float(np.median(bd)),
            "mean_peak_algae_ug_l": float(np.mean([r["peak_algae"] for r in rows[name]])),
            "mean_min_do_mg_l": float(np.mean([r["min_do"] for r in rows[name]])),
            "mean_cost_per_season": float(cost.mean()),
            "mean_triggers_per_season": float(np.mean([r["triggers"] for r in rows[name]])),
            "mean_bloom_days_avoided_vs_none": float(avoided.mean()),
            "ponds_with_fewer_bloom_days": int(np.sum(avoided > 0.01)),
            "cost_per_bloom_day_avoided": (
                float(cost.sum() / avoided.sum()) if avoided.sum() > 0.01 else None),
        }
    return summary


def make_plots(out_dir: Path, ponds, test_idx, model, threshold,
               y_test, scores, lead, interventions):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.grid": True,
                         "grid.alpha": 0.3, "font.size": 9})

    # 1) Example pond: pick a test pond with a detected onset, median lead.
    example = None
    for i in test_idx:
        onsets = bloom_onsets(ponds[i]["algae"])
        if onsets:
            example = (i, onsets[0])
            break
    if example is not None:
        i, onset = example
        pond = ponds[i]
        days = np.arange(HOURS) / 24
        times = np.arange(96, HOURS - 47, 6)
        probs = model.predict_proba(np.array(
            [extract_features(pond["observed"], int(t)) for t in times]))
        # The task is undefined once already blooming (such windows are
        # excluded from training/evaluation), so mask those points.
        probs = np.where(pond["algae"][times] >= BLOOM_THRESHOLD,
                         np.nan, probs)
        fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
        axes[0].plot(days, pond["algae"], color="#1a7f37", lw=1.6,
                     label="true chlorophyll-a proxy")
        axes[0].plot(days, pond["observed"]["algae"], color="#8bc34a",
                     lw=0.7, alpha=0.7, label="observed (sensor)")
        axes[0].axhline(BLOOM_THRESHOLD, color="crimson", ls="--",
                        label=f"bloom threshold {BLOOM_THRESHOLD:.0f} ug/L")
        axes[0].axvline(onset / 24, color="crimson", lw=1)
        axes[0].set_ylabel("algae (ug/L)")
        axes[0].legend(loc="upper left", fontsize=8)
        axes[0].set_title(f"Example test pond #{i}: bloom onset day "
                          f"{onset/24:.1f} (synthetic)")
        axes[1].plot(days, pond["observed"]["dissolved_oxygen"],
                     color="#1565c0", lw=0.8, label="dissolved oxygen (mg/L)")
        axes[1].plot(days, pond["observed"]["nitrate"], color="#6a1b9a",
                     lw=0.8, label="nitrate (mg/L)")
        axes[1].plot(days, pond["observed"]["ammonia"] * 10, color="#ef6c00",
                     lw=0.8, label="ammonia x10 (mg/L)")
        axes[1].axvline(onset / 24, color="crimson", lw=1)
        axes[1].set_ylabel("mg/L")
        axes[1].legend(loc="upper left", fontsize=8)
        axes[2].plot(times / 24, probs, color="#b71c1c", lw=1.4,
                     label="P(bloom onset in next 48 h)")
        axes[2].axhline(threshold, color="grey", ls="--",
                        label=f"alert threshold {threshold:.2f}")
        axes[2].fill_between(times / 24, probs, threshold,
                             where=probs >= threshold, color="#b71c1c",
                             alpha=0.25)
        axes[2].axvline(onset / 24, color="crimson", lw=1)
        axes[2].set_ylabel("probability")
        axes[2].set_xlabel("day of pond-season")
        axes[2].set_ylim(0, 1.02)
        axes[2].legend(loc="upper left", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "example_pond_warning.png")
        plt.close(fig)

    # 2) ROC + PR curves.
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for name, score in scores.items():
        fpr, tpr = roc_curve(y_test, score)
        axes[0].plot(fpr, tpr, lw=1.6,
                     label=f"{name} (AUC {roc_auc(y_test, score):.3f})")
        rec, prec = pr_curve(y_test, score)
        axes[1].plot(rec, prec, lw=1.6,
                     label=f"{name} (AP {average_precision(y_test, score):.3f})")
    axes[0].plot([0, 1], [0, 1], "grey", ls="--", lw=1)
    axes[0].set_xlabel("false positive rate")
    axes[0].set_ylabel("true positive rate")
    axes[0].set_title("ROC, held-out ponds")
    axes[1].axhline(float(np.mean(y_test)), color="grey", ls="--", lw=1,
                    label=f"prevalence {np.mean(y_test):.3f}")
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    axes[1].set_title("Precision-recall, held-out ponds")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "roc_pr_curves.png")
    plt.close(fig)

    # 3) Intervention comparison + lead-time histogram.
    names = list(interventions)
    labels = [n.replace("_", "\n") for n in names]
    bd = [interventions[n]["mean_bloom_days"] for n in names]
    cost = [interventions[n]["mean_cost_per_season"] for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].bar(labels, bd, color="#2e7d32", alpha=0.85)
    axes[0].tick_params(axis="x", labelrotation=25, labelsize=8)
    axes[0].set_ylabel("mean bloom-days per 60-day season")
    axes[0].set_title("Interventions (paired counterfactual, test ponds)")
    ax2 = axes[0].twinx()
    ax2.plot(labels, cost, color="#b71c1c", marker="o", lw=1.6)
    ax2.set_ylabel("mean cost per season (synthetic units)", color="#b71c1c")
    ax2.grid(False)
    if lead["leads_h"]:
        axes[1].hist(np.array(lead["leads_h"]) / 24, bins=10,
                     color="#1565c0", alpha=0.85)
        axes[1].axvline(lead["median_lead_h"] / 24, color="crimson", ls="--",
                        label=f"median {lead['median_lead_h']:.0f} h")
        axes[1].legend(fontsize=8)
    axes[1].set_xlabel("warning lead time before onset (days)")
    axes[1].set_ylabel("bloom onsets")
    axes[1].set_title(f"Lead times ({lead['n_detected']}/{lead['n_onsets']} "
                      "onsets detected)")
    fig.tight_layout()
    fig.savefig(out_dir / "interventions_and_lead_time.png")
    plt.close(fig)


def run_experiment(n_ponds: int = 180, seed: int = 42,
                   results_path: str | Path = "results/results.json",
                   images_dir: str | Path = "docs/images") -> dict:
    t0 = time.time()
    ponds = simulate_ponds(n_ponds, seed)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_ponds)
    n_train, n_val = int(0.6 * n_ponds), int(0.2 * n_ponds)
    train_idx = sorted(order[:n_train].tolist())
    val_idx = sorted(order[n_train:n_train + n_val].tolist())
    test_idx = sorted(order[n_train + n_val:].tolist())

    X, y, pond_idx, times = build_dataset(ponds)
    names = feature_names()
    masks = {name: np.isin(pond_idx, idx) for name, idx in
             [("train", train_idx), ("val", val_idx), ("test", test_idx)]}

    model = GradientBoostedStumps(n_estimators=320, learning_rate=0.07,
                                  seed=seed)
    model.fit(X[masks["train"]], y[masks["train"]])
    logistic = LogisticRegressionGD()
    logistic.fit(X[masks["train"]], y[masks["train"]])

    val_score = model.predict_proba(X[masks["val"]])
    threshold, val_f1 = best_f1_threshold(y[masks["val"]], val_score)

    chl_idx = names.index("algae_last")
    slope_idx = names.index("log_algae_slope24")
    scores = {
        "gradient-boosted stumps": model.predict_proba(X[masks["test"]]),
        "logistic regression": logistic.predict_proba(X[masks["test"]]),
        "chlorophyll level rule": X[masks["test"]][:, chl_idx],
        "chlorophyll growth rule": X[masks["test"]][:, slope_idx],
    }
    y_test = y[masks["test"]]
    test_scores = scores["gradient-boosted stumps"]

    # Lead time + false alerts on test ponds.
    all_leads = {"n_onsets": 0, "n_detected": 0, "leads_h": []}
    false_alert_points = alert_points = 0
    test_pond_of_row = pond_idx[masks["test"]]
    test_times = times[masks["test"]]
    for i in test_idx:
        rows = test_pond_of_row == i
        alerts = test_times[rows][test_scores[rows] >= threshold]
        onsets = bloom_onsets(ponds[i]["algae"])
        res = warning_lead_times(onsets, alerts)
        all_leads["n_onsets"] += res["n_onsets"]
        all_leads["n_detected"] += res["n_detected"]
        all_leads["leads_h"] += res["leads_h"]
        alert_points += int(rows.sum() and np.sum(test_scores[rows] >= threshold))
        false_alert_points += int(np.sum(
            (test_scores[rows] >= threshold) & (y_test[rows] == 0)))
    leads = all_leads["leads_h"]
    lead = {
        "n_onsets": all_leads["n_onsets"],
        "n_detected": all_leads["n_detected"],
        "detection_rate": (all_leads["n_detected"] / all_leads["n_onsets"]
                           if all_leads["n_onsets"] else None),
        "median_lead_h": float(np.median(leads)) if leads else None,
        "mean_lead_h": float(np.mean(leads)) if leads else None,
        "leads_h": leads,
        "alert_points_per_pond_week": alert_points / (len(test_idx) * 60 / 7),
        "false_alert_points_per_pond_week":
            false_alert_points / (len(test_idx) * 60 / 7),
    }

    interventions = evaluate_interventions(
        [ponds[i] for i in test_idx], model, threshold)

    importance = model.feature_importance(X.shape[1])
    top = np.argsort(-importance)[:12]
    results = {
        "synthetic": True,
        "seed": seed,
        "n_ponds": n_ponds,
        "season_days": HOURS // 24,
        "split_ponds": {"train": len(train_idx), "val": len(val_idx),
                        "test": len(test_idx)},
        "windows": {k: int(masks[k].sum()) for k in masks},
        "positive_rate": {k: float(y[masks[k]].mean()) for k in masks},
        "ponds_with_bloom": int(sum(
            len(bloom_onsets(p["algae"])) > 0 for p in ponds)),
        "mean_bloom_days_all_ponds": float(np.mean(
            [bloom_days(p["algae"]) for p in ponds])),
        "operating_threshold_from_validation": threshold,
        "validation_f1_at_threshold": val_f1,
        "test_metrics": {name: _metrics(
            y_test, score,
            threshold if name == "gradient-boosted stumps" else None)
            for name, score in scores.items()},
        "warning_lead_time_test": lead,
        "interventions_test_ponds": interventions,
        "top_features": [{"feature": names[j],
                          "importance": float(importance[j])} for j in top],
        "n_stumps": len(model.stumps_),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    results_path = Path(results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2))
    make_plots(Path(images_dir), ponds, test_idx, model, threshold,
               y_test, scores, lead, interventions)
    return results
