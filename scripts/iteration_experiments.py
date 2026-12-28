#!/usr/bin/env python3
"""Part 2 iteration log: data transformations, features and ensembles tried.

Run from the repository root::

    python scripts/iteration_experiments.py

Every experiment is scored on the same time-ordered holdout of the
``all-countries`` series (the most recent 90 feature rows) so the numbers are
directly comparable with the candidate/baseline comparison in
``scripts/model_report.py``.  Outputs ``reports/part2_iterations.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aavail import config, features, ingestion, model  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    m = model.regression_metrics(y_true, np.maximum(y_pred, 0.0))
    return {
        "rmse": round(m["rmse"], 2),
        "mape": round(m["mape"], 2),
        "bias_pct": round(m["bias_pct"], 2),
    }


def _add_momentum(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["mom_7_30"] = out["prev_7"] / 7.0 - out["prev_30"] / 30.0
    out["mom_30_60"] = out["prev_30"] / 30.0 - (out["prev_60"] - out["prev_30"]) / 30.0
    out["yoy_ratio"] = out["prev_30"] / (out["prev_year_30"] + 1.0)
    return out


def run_iterations(reports: Path | None = None) -> dict:
    """Run the iteration experiments and write ``part2_iterations.json``."""
    reports = Path(reports) if reports is not None else config.reports_dir()
    reports.mkdir(parents=True, exist_ok=True)

    daily = ingestion.fetch_ts(config.data_dir())["all"]
    X, y, dates = features.engineer_features(daily, training=True)
    n = len(X)
    n_val = min(90, max(5, n // 4))
    n_val = min(n_val, n - 10)
    X_fit, y_fit = X.iloc[: n - n_val], y[: n - n_val]
    X_val, y_val = X.iloc[n - n_val :], y[n - n_val :]

    experiments: list[dict] = []

    def record(name: str, family: str, change: str, pred: np.ndarray) -> None:
        experiments.append(
            {
                "name": name,
                "family": family,
                "change": change,
                **{
                    "holdout_" + key: value
                    for key, value in _metrics(y_val, np.asarray(pred, dtype=float)).items()
                },
            }
        )

    # reference points ------------------------------------------------------
    record(
        "baseline_naive_last_30",
        "baseline",
        "repeat the previous 30 days",
        model.baseline_predictions("naive_last_30", X_val),
    )
    record(
        "baseline_seasonal_naive",
        "baseline",
        "same 30-day window one year earlier",
        model.baseline_predictions("seasonal_naive", X_val),
    )

    # candidate suite --------------------------------------------------------
    for name in model.CANDIDATE_MODELS:
        estimator = model.make_estimator(name, fast=False).fit(X_fit, y_fit)
        record(
            f"candidate_{name}",
            name,
            "full feature set, level target",
            estimator.predict(X_val),
        )

    # data transformations ---------------------------------------------------
    rf = lambda: model.make_estimator("random_forest", fast=False)  # noqa: E731
    gb = lambda: model.make_estimator("gradient_boosting", fast=False)  # noqa: E731

    pred_delta = rf().fit(X_fit, y_fit - X_fit["prev_30"].to_numpy()).predict(X_val)
    record(
        "rf_delta_target",
        "random_forest",
        "target transformed to revenue minus the previous 30 days",
        pred_delta + X_val["prev_30"].to_numpy(),
    )

    pred_log = rf().fit(X_fit, np.log1p(y_fit)).predict(X_val)
    record(
        "rf_log_target",
        "random_forest",
        "target transformed with log1p",
        np.expm1(pred_log),
    )

    X_fit_m, X_val_m = _add_momentum(X_fit), _add_momentum(X_val)
    record(
        "rf_momentum_features",
        "random_forest",
        "added 7/30 momentum, 30/60 momentum and year-over-year ratio features",
        rf().fit(X_fit_m, y_fit).predict(X_val_m),
    )
    record(
        "gb_momentum_features",
        "gradient_boosting",
        "added 7/30 momentum, 30/60 momentum and year-over-year ratio features",
        gb().fit(X_fit_m, y_fit).predict(X_val_m),
    )

    # expanded lookback windows (180 days) -------------------------------------
    X2, y2, _ = features.engineer_features(
        daily, training=True, windows=(7, 14, 30, 60, 90, 180)
    )
    n2 = len(X2)
    X2_fit, y2_fit = X2.iloc[: n2 - n_val], y2[: n2 - n_val]
    X2_val, y2_val = X2.iloc[n2 - n_val :], y2[n2 - n_val :]
    for name, factory in (("random_forest", rf), ("gradient_boosting", gb)):
        record(
            f"{name}_expanded_windows",
            name,
            "lookback windows include a trailing 180-day revenue sum",
            factory().fit(X2_fit, y2_fit).predict(X2_val),
        )

    # simple ensemble of the three candidates ---------------------------------
    ridge = Pipeline(
        [("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0)))]
    )
    pred_ridge = ridge.fit(X_fit, y_fit).predict(X_val)
    pred_rf = rf().fit(X_fit, y_fit).predict(X_val)
    pred_gb = gb().fit(X_fit, y_fit).predict(X_val)
    record(
        "ensemble_mean_ridge_rf_gb",
        "ensemble",
        "unweighted mean of the three candidate predictions",
        (pred_ridge + pred_rf + pred_gb) / 3.0,
    )

    payload = {
        "series": "all",
        "holdout": {
            "rows": int(n_val),
            "start": str(dates[n - n_val]),
            "end": str(dates[-1]),
        },
        "experiments": experiments,
    }
    out = reports / "part2_iterations.json"
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print("saved", out)
    return payload


def main() -> dict:
    payload = run_iterations()
    for row in payload["experiments"]:
        print(
            f"{row['name']:<32} rmse={row['holdout_rmse']:>10,.0f} "
            f"mape={row['holdout_mape']:>6.1f}%  {row['change']}"
        )
    return payload


if __name__ == "__main__":
    main()
