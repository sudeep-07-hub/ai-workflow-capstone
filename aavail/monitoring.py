"""Post-production monitoring for the AAVAIL revenue forecast.

Two views of the future data in ``cs-production/`` (2019-08-01 .. 2019-12-06):

* **static monitoring** — the production model (trained on ``cs-train`` only)
  forecasts every start date whose 30-day window is fully observed, and the
  forecast is compared with the revenue actually earned.  The first-of-month
  forecasts give the manager-facing monthly table (Aug–Nov 2019).
* **retraining simulation** — at each month boundary the ``all`` model is
  retrained on everything observed up to that boundary and used for that
  month's daily forecasts, mimicking a monthly retraining cadence.

Every run summarises the errors (RMSE, MAE, MAPE, bias), classifies the
health of the forecast (``ok`` / ``warn`` / ``drift`` against the thresholds
in :mod:`aavail.config`) and appends a ``monitor`` event to the audit log.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aavail import config, model
from aavail.errors import FeatureRangeError
from aavail.features import features_for_date, month_start_dates
from aavail.ingestion import combine_ts, fetch_ts, read_cache_manifest
from aavail.logging_utils import format_runtime, update_monitor_log


def classify_status(
    mape_pct: float,
    warn: float = config.MONITOR_WARN_MAPE,
    drift: float = config.MONITOR_DRIFT_MAPE,
) -> str:
    """Map a MAPE (percent) to the monitoring status ``ok``/``warn``/``drift``."""
    if not np.isfinite(mape_pct):
        return "unknown"
    if mape_pct < warn:
        return "ok"
    if mape_pct < drift:
        return "warn"
    return "drift"


def _prepare_daily(df: pd.DataFrame) -> pd.DataFrame:
    daily = df.copy()
    daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
    return daily.sort_values("date").reset_index(drop=True)


def forecast_day(
    bundle: dict[str, Any],
    daily: pd.DataFrame,
    target_date: str | pd.Timestamp,
    horizon: int = config.HORIZON_DAYS,
) -> dict[str, Any] | None:
    """Forecast one start date and compare with the actual, observed window.

    Returns ``None`` when the 30-day window is not fully observed in
    ``daily`` (or the date is outside the feature range).  The row includes
    the naive baseline (``prev_30``) for comparison.
    """
    date = pd.Timestamp(target_date).normalize()
    window_end = date + pd.Timedelta(days=horizon - 1)
    if daily["date"].max() < window_end:
        return None
    try:
        X_row, _ = features_for_date(daily, date, horizon=horizon)
    except FeatureRangeError:
        return None

    predicted = float(model.predict_from_bundle(bundle, X_row)[0])
    naive = float(X_row["prev_30"].iloc[0])
    window = daily[(daily["date"] >= date) & (daily["date"] <= window_end)]
    actual = float(window["revenue"].sum())
    error = predicted - actual
    ape = abs(error) / abs(actual) * 100.0 if abs(actual) > 1e-9 else float("nan")
    naive_ape = abs(naive - actual) / abs(actual) * 100.0 if abs(actual) > 1e-9 else float("nan")
    return {
        "target_date": str(date.date()),
        "target_month": date.strftime("%Y-%m"),
        "window_end": str(window_end.date()),
        "predicted": round(predicted, 2),
        "actual": round(actual, 2),
        "error": round(error, 2),
        "ape_pct": round(ape, 2),
        "naive_predicted": round(naive, 2),
        "naive_ape_pct": round(naive_ape, 2),
        "model": bundle["model_name"],
    }


def summarise_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Forecast error summary for evaluation rows (RMSE/MAE/MAPE/bias/status)."""
    if not rows:
        return {
            "n": 0,
            "rmse": float("nan"),
            "mae": float("nan"),
            "mape": float("nan"),
            "bias_pct": float("nan"),
            "status": "unknown",
        }
    actual = np.array([row["actual"] for row in rows], dtype=float)
    predicted = np.array([row["predicted"] for row in rows], dtype=float)
    metrics = model.regression_metrics(actual, predicted)
    metrics["status"] = classify_status(float(metrics["mape"]))
    metrics["total_absolute_error"] = float(np.sum(np.abs(predicted - actual)))
    naive_actual = actual
    naive_pred = np.array([row["naive_predicted"] for row in rows], dtype=float)
    naive_metrics = model.regression_metrics(naive_actual, naive_pred)
    metrics["naive_rmse"] = float(naive_metrics["rmse"])
    metrics["naive_mape"] = float(naive_metrics["mape"])
    metrics["naive_bias_pct"] = float(naive_metrics["bias_pct"])
    metrics["beats_naive"] = bool(float(metrics["rmse"]) < float(naive_metrics["rmse"]))
    return metrics


def evaluate_daily(
    bundle: dict[str, Any],
    daily: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    horizon: int = config.HORIZON_DAYS,
) -> dict[str, Any]:
    """Forecast every start date in ``[start_date, end_date]`` with ``bundle``."""
    daily = _prepare_daily(daily)
    rows: list[dict[str, Any]] = []
    for date in pd.date_range(pd.Timestamp(start_date), pd.Timestamp(end_date), freq="D"):
        row = forecast_day(bundle, daily, date, horizon=horizon)
        if row is not None:
            rows.append(row)
    return {
        "forecast_start": str(pd.Timestamp(start_date).date()),
        "forecast_end": str(pd.Timestamp(end_date).date()),
        "rows": rows,
        "metrics": summarise_rows(rows),
    }


def evaluate_month_starts(
    bundle: dict[str, Any],
    daily: pd.DataFrame,
    first_month: str | pd.Timestamp,
    last_month: str | pd.Timestamp,
    horizon: int = config.HORIZON_DAYS,
) -> list[dict[str, Any]]:
    """First-of-month forecasts between ``first_month`` and ``last_month``."""
    daily = _prepare_daily(daily)
    rows: list[dict[str, Any]] = []
    for date in month_start_dates(first_month, last_month):
        row = forecast_day(bundle, daily, date, horizon=horizon)
        if row is not None:
            rows.append(row)
    return rows


def simulate_retraining(
    daily_full: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    series: str = "all",
    fast: bool = True,
    horizon: int = config.HORIZON_DAYS,
) -> dict[str, Any]:
    """Walk forward month by month, retraining on data available at each boundary.

    At each first-of-month boundary the model is trained on every day before
    that boundary (training data + the production days seen so far) and then
    forecasts the days of that month whose 30-day window is observed.
    ``fast=True`` uses the smaller candidate set that the test suite uses, so
    the simulation stays quick.
    """
    daily = _prepare_daily(daily_full)
    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()
    boundaries = month_start_dates(start, end)
    if not boundaries or boundaries[0] != start:
        boundaries = [start, *boundaries]

    rows: list[dict[str, Any]] = []
    periods: list[dict[str, Any]] = []
    for index, boundary in enumerate(boundaries):
        period_end = (
            min(boundaries[index + 1] - pd.Timedelta(days=1), end)
            if index + 1 < len(boundaries)
            else end
        )
        if period_end < boundary:
            continue
        history = daily[daily["date"] < boundary]
        if len(history) < config.MIN_HISTORY_DAYS + horizon:
            continue
        bundle = model.train_series(history, series=series, model_name="auto", test=fast)
        period_rows: list[dict[str, Any]] = []
        for date in pd.date_range(boundary, period_end, freq="D"):
            row = forecast_day(bundle, daily, date, horizon=horizon)
            if row is None:
                continue
            row["retrain_date"] = str(boundary.date())
            row["model"] = bundle["model_name"]
            period_rows.append(row)
            rows.append(row)
        periods.append(
            {
                "retrain_date": str(boundary.date()),
                "model": bundle["model_name"],
                "train_end": str((boundary - pd.Timedelta(days=1)).date()),
                "rows": len(period_rows),
                "metrics": summarise_rows(period_rows),
            }
        )
    return {"periods": periods, "rows": rows, "metrics": summarise_rows(rows)}


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def _save(fig, name: str, reports: Path) -> Path:
    fig.tight_layout()
    out = reports / name
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("saved", out)
    return out


def build_monitoring_report(
    reports: Path | None = None,
    log: bool = True,
    retrain: bool = True,
) -> dict[str, Any]:
    """Run static + retraining monitoring on cs-production and write reports.

    Outputs ``reports/part3_metrics.json``, three figures and (unless
    ``log=False``) one monitor event in the audit log.  Raises if the
    production model for ``all`` has not been trained yet.
    """
    reports = Path(reports) if reports is not None else config.reports_dir()
    reports.mkdir(parents=True, exist_ok=True)
    started = time.time()

    train_dir = config.data_dir()
    prod_dir = config.production_data_dir()
    train_ts = fetch_ts(train_dir)
    train_map = read_cache_manifest(train_dir)["series"]
    display_names = [train_map[sid] for sid in train_ts if sid != "all"]
    prod_ts = fetch_ts(prod_dir, countries=display_names)
    combined = combine_ts(train_ts, prod_ts)
    daily_all = _prepare_daily(combined["all"])

    bundle = model.load_model("all")
    # production period = dates in cs-production (strictly after the training data)
    prod_start = pd.Timestamp(prod_ts["all"]["date"].min()).normalize()
    prod_end = pd.Timestamp(prod_ts["all"]["date"].max()).normalize()
    # last start date whose 30-day window is fully observed
    last_start = prod_end - pd.Timedelta(days=config.HORIZON_DAYS - 1)

    daily_result = evaluate_daily(bundle, daily_all, prod_start, last_start)
    monthly_rows = evaluate_month_starts(bundle, daily_all, prod_start, last_start)
    monthly_metrics = summarise_rows(monthly_rows)

    retraining: dict[str, Any] | None = None
    if retrain:
        retraining = simulate_retraining(daily_all, prod_start, last_start, fast=False)

    # ------------------------------------------------------------------ JSON
    payload: dict[str, Any] = {
        "model_version": bundle.get("model_version", config.MODEL_VERSION),
        "trained_at": bundle.get("trained_at"),
        "model": bundle.get("model_name"),
        "production": {
            "source": prod_dir.name,
            "first_date": str(prod_start.date()),
            "last_date": str(prod_end.date()),
            "days": int(len(daily_all[daily_all["date"] >= prod_start])),
            "forecast_starts": daily_result["forecast_start"] + " .. " + daily_result["forecast_end"],
            "evaluated_starts": len(daily_result["rows"]),
        },
        "static_daily": {
            "metrics": daily_result["metrics"],
            "rows": daily_result["rows"],
        },
        "static_monthly": {
            "rows": monthly_rows,
            "metrics": monthly_metrics,
        },
        "retraining": (
            {
                "metrics": retraining["metrics"],
                "periods": retraining["periods"],
                "rows": retraining["rows"],
            }
            if retraining is not None
            else None
        ),
    }
    out = reports / "part3_metrics.json"
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print("saved", out)

    # --------------------------------------------------------------- figures
    _monitoring_figures(payload, reports)

    payload["runtime"] = format_runtime(time.time() - started)
    if log:
        update_monitor_log(
            monthly_metrics["status"],
            {
                "mape": round(float(monthly_metrics["mape"]), 2),
                "rmse": round(float(monthly_metrics["rmse"]), 2),
                "bias_pct": round(float(monthly_metrics["bias_pct"]), 2),
                "naive_mape": round(float(monthly_metrics["naive_mape"]), 2),
                "naive_rmse": round(float(monthly_metrics["naive_rmse"]), 2),
                "daily_mape": round(float(daily_result["metrics"]["mape"]), 2),
                "monthly_rows": len(monthly_rows),
                "daily_rows": len(daily_result["rows"]),
            },
            payload["runtime"],
            str(bundle.get("model_version", config.MODEL_VERSION)),
            period=(str(prod_start.date()), str(prod_end.date())),
            extra={"model": bundle.get("model_name")},
        )
    return payload


def _monitoring_figures(payload: dict[str, Any], reports: Path) -> None:
    """Write the monitoring figures from the report payload."""
    plt.rcParams.update(
        {
            "figure.autolayout": True,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    monthly = payload["static_monthly"]["rows"]
    daily_rows = payload["static_daily"]["rows"]

    # 1. monthly actual vs forecast (model and naive) -------------------------
    months = [row["target_month"] for row in monthly]
    x = np.arange(len(months))
    actual = [row["actual"] for row in monthly]
    predicted = [row["predicted"] for row in monthly]
    naive = [row["naive_predicted"] for row in monthly]

    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.bar(x - 0.27, actual, width=0.27, label="actual", color="#1f3b5c")
    ax.bar(x, predicted, width=0.27, label=f"forecast ({payload['model']})", color="#2e8b57")
    ax.bar(x + 0.27, naive, width=0.27, label="naive last 30 days", color="#9e9e9e")
    for xi, (a, p) in enumerate(zip(actual, predicted)):
        ax.text(xi, max(a, p) * 1.015, f"APE {abs(p - a) / a * 100:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(months)
    ax.set_title(
        "Post-production monitoring — 30-day revenue at the first of each month (cs-production)"
    )
    ax.set_ylabel("30-day revenue (USD)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k"))
    ax.legend(loc="upper left")
    _save(fig, "monitoring_actual_vs_predicted.png", reports)

    # 2. daily tracking: actual vs forecast by forecast start date -----------
    dates = pd.to_datetime(pd.Series([row["target_date"] for row in daily_rows]))
    actual_series = [row["actual"] for row in daily_rows]
    pred_series = [row["predicted"] for row in daily_rows]

    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(dates, actual_series, color="#1f3b5c", linewidth=2.2, label="actual 30-day revenue")
    ax.plot(dates, pred_series, color="#2e8b57", linewidth=1.8, label=f"forecast ({payload['model']})")
    ax.set_title(
        "Daily monitoring — actual vs forecast 30-day revenue by forecast start date (cs-production)"
    )
    ax.set_ylabel("30-day revenue (USD)")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y-%m-%d"))
    ax.tick_params(axis="x", rotation=30)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k"))
    ax.legend()
    _save(fig, "monitoring_daily_tracking.png", reports)

    # 3. APE over time with warning / drift thresholds ------------------------
    ape = [row["ape_pct"] for row in daily_rows]
    fig, ax = plt.subplots(figsize=(11, 4.0))
    ax.plot(dates, ape, color="#8a6d3b", linewidth=1.2, label="absolute percentage error")
    ax.axhline(config.MONITOR_WARN_MAPE, color="#d08c00", linestyle="--", linewidth=1,
               label=f"warn threshold ({config.MONITOR_WARN_MAPE:.0f}%)")
    ax.axhline(config.MONITOR_DRIFT_MAPE, color="#b3564b", linestyle="--", linewidth=1,
               label=f"drift threshold ({config.MONITOR_DRIFT_MAPE:.0f}%)")
    ax.set_title("Forecast error by forecast start date (APE of the 30-day revenue forecast)")
    ax.set_ylabel("APE (%)")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y-%m-%d"))
    ax.tick_params(axis="x", rotation=30)
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, "monitoring_error_over_time.png", reports)

    # 4. monthly retraining simulation comparison ----------------------------
    retraining = payload.get("retraining")
    if retraining and retraining["periods"]:
        period_labels = [period["retrain_date"] for period in retraining["periods"]]
        period_mape = [period["metrics"]["mape"] for period in retraining["periods"]]
        overall = retraining["metrics"]
        fig, ax = plt.subplots(figsize=(10, 4.2))
        ax.bar(period_labels, period_mape, color="#3b6ea5")
        ax.axhline(config.MONITOR_WARN_MAPE, color="#d08c00", linestyle="--", linewidth=1)
        ax.axhline(config.MONITOR_DRIFT_MAPE, color="#b3564b", linestyle="--", linewidth=1)
        ax.set_title(
            "Monthly retraining simulation — MAPE of each retrained model "
            f"(overall {overall['mape']:.1f}%)"
        )
        ax.set_ylabel("MAPE (%)")
        ax.tick_params(axis="x", rotation=15)
        _save(fig, "monitoring_retraining.png", reports)
