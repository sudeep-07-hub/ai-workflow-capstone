#!/usr/bin/env python3
"""Part 3 report: post-production monitoring on the unseen production months.

Run from the repository root (after the production models are trained)::

    python scripts/train_models.py
    python scripts/monitoring_report.py

Compares the 30-day forecasts with the revenue actually observed in
``cs-production/`` (2019-08-01 .. 2019-12-06): a static model trained on
``cs-train`` only, a month-by-month retraining simulation, and the naive
last-30-days baseline.  Outputs live in ``reports/``:

* ``monitoring_actual_vs_predicted.png``  first-of-month forecast vs actual
* ``monitoring_daily_tracking.png``       daily tracking over the production period
* ``monitoring_error_over_time.png``      APE over time with warn/drift thresholds
* ``monitoring_retraining.png``           MAPE of each retrained model
* ``part3_metrics.json``                  every number above
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aavail import monitoring  # noqa: E402


def main() -> dict:
    payload = monitoring.build_monitoring_report()
    monthly = payload["static_monthly"]
    daily = payload["static_daily"]["metrics"]
    print(
        "production period:",
        payload["production"]["first_date"],
        "..",
        payload["production"]["last_date"],
        f"({payload['production']['evaluated_starts']} forecast starts evaluated)",
    )
    print("monthly first-of-month forecasts:")
    for row in monthly["rows"]:
        print(
            f"  {row['target_month']}  actual={row['actual']:>10,.0f}  "
            f"forecast={row['predicted']:>10,.0f}  APE={row['ape_pct']:>6.2f}%  "
            f"naive={row['naive_predicted']:>10,.0f}  naive_APE={row['naive_ape_pct']:>6.2f}%"
        )
    print("monthly metrics:", json.dumps(monthly["metrics"], indent=2))
    print(
        "daily metrics: rmse=%.0f mape=%.2f%% bias=%.2f%% status=%s"
        % (daily["rmse"], daily["mape"], daily["bias_pct"], daily["status"])
    )
    retraining = payload.get("retraining")
    if retraining:
        rm = retraining["metrics"]
        print(
            "retraining simulation: rmse=%.0f mape=%.2f%% bias=%.2f%% status=%s"
            % (rm["rmse"], rm["mape"], rm["bias_pct"], rm["status"])
        )
    return payload


if __name__ == "__main__":
    main()
