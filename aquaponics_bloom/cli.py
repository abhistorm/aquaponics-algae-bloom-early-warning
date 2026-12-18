"""Command-line entry point: python -m aquaponics_bloom [--ponds N]."""
from __future__ import annotations

import argparse
import json

from .experiment import run_experiment


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Aquaponics algae-bloom early-warning experiment "
                    "(fully synthetic, seeded).")
    parser.add_argument("--ponds", type=int, default=180,
                        help="number of simulated pond-seasons")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results", default="results/results.json")
    parser.add_argument("--images", default="docs/images")
    args = parser.parse_args(argv)
    results = run_experiment(n_ponds=args.ponds, seed=args.seed,
                             results_path=args.results,
                             images_dir=args.images)
    gb = results["test_metrics"]["gradient-boosted stumps"]
    lead = results["warning_lead_time_test"]
    print(json.dumps({
        "test_roc_auc": gb["roc_auc"], "test_pr_auc": gb["pr_auc"],
        "precision": gb["precision"], "recall": gb["recall"],
        "median_lead_h": lead["median_lead_h"],
        "detection_rate": lead["detection_rate"],
        "runtime_seconds": results["runtime_seconds"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
