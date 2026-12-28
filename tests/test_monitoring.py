"""Unit tests for post-production monitoring and the monitor audit log."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aavail import config, features, logging_utils, model, monitoring


def _flat_daily(days: int = 320, revenue: float = 100.0) -> pd.DataFrame:
    dates = pd.date_range("2019-01-01", periods=days, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "purchases": np.ones(days, dtype=int),
            "unique_invoices": np.ones(days, dtype=int),
            "unique_streams": np.ones(days, dtype=int),
            "total_views": np.ones(days, dtype=int) * 2,
            "year_month": dates.strftime("%Y-%m"),
            "revenue": np.full(days, revenue, dtype=float),
        }
    )


def _naive_bundle() -> dict:
    return {
        "series": "all",
        "model_name": "naive_last_30",
        "estimator": None,
        "features": features.feature_names(),
        "horizon_days": config.HORIZON_DAYS,
        "model_version": config.MODEL_VERSION,
    }


def test_classify_status_thresholds():
    assert monitoring.classify_status(5.0) == "ok"
    assert monitoring.classify_status(19.99) == "ok"
    assert monitoring.classify_status(20.0) == "warn"
    assert monitoring.classify_status(29.99) == "warn"
    assert monitoring.classify_status(30.0) == "drift"
    assert monitoring.classify_status(float("nan")) == "unknown"


def test_forecast_day_on_flat_series():
    daily = _flat_daily()
    row = monitoring.forecast_day(_naive_bundle(), daily, "2019-04-20")
    assert row is not None
    assert row["target_date"] == "2019-04-20"
    assert row["predicted"] == pytest.approx(3000.0)
    assert row["actual"] == pytest.approx(3000.0)
    assert row["naive_predicted"] == pytest.approx(3000.0)
    assert row["ape_pct"] == pytest.approx(0.0)
    assert row["model"] == "naive_last_30"


def test_forecast_day_returns_none_when_window_unobserved():
    daily = _flat_daily()
    # 2019-12-20 is past the end of the synthetic series (2019-11-16)
    assert monitoring.forecast_day(_naive_bundle(), daily, "2019-12-20") is None


def test_evaluate_daily_summary():
    daily = _flat_daily()
    result = monitoring.evaluate_daily(_naive_bundle(), daily, "2019-05-01", "2019-05-10")
    assert len(result["rows"]) == 10
    metrics = result["metrics"]
    assert metrics["n"] == 10
    assert metrics["rmse"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["status"] == "ok"
    assert metrics["beats_naive"] is False  # identical to the baseline


def test_evaluate_month_starts():
    daily = _flat_daily()
    rows = monitoring.evaluate_month_starts(_naive_bundle(), daily, "2019-04-01", "2019-06-30")
    assert [row["target_month"] for row in rows] == ["2019-04", "2019-05", "2019-06"]


def test_summarise_rows_empty():
    summary = monitoring.summarise_rows([])
    assert summary["n"] == 0
    assert summary["status"] == "unknown"


def test_simulate_retraining_structure():
    daily = _flat_daily(days=320)
    result = monitoring.simulate_retraining(daily, "2019-08-28", "2019-09-07", fast=True)
    assert len(result["periods"]) == 2  # start boundary + 2019-09-01 month boundary
    assert [p["retrain_date"] for p in result["periods"]] == ["2019-08-28", "2019-09-01"]
    assert len(result["rows"]) == 11
    assert result["metrics"]["n"] == 11
    for period in result["periods"]:
        assert period["model"] in model.CANDIDATE_MODELS
        assert period["rows"] > 0
    for row in result["rows"]:
        assert row["model"] in model.CANDIDATE_MODELS
        assert row["retrain_date"] in {"2019-08-28", "2019-09-01"}


def test_build_monitoring_report_writes_outputs(tmp_path):
    """End-to-end monitoring run against the real data in the test environment."""
    payload = monitoring.build_monitoring_report(
        reports=tmp_path, log=False, retrain=False
    )
    assert payload["production"]["days"] == 128
    assert payload["production"]["evaluated_starts"] == 99
    assert len(payload["static_daily"]["rows"]) == 99
    assert len(payload["static_monthly"]["rows"]) == 4
    assert payload["static_daily"]["metrics"]["n"] == 99
    assert payload["static_monthly"]["metrics"]["status"] in {"ok", "warn", "drift"}
    assert payload["retraining"] is None
    for name in (
        "part3_metrics.json",
        "monitoring_actual_vs_predicted.png",
        "monitoring_daily_tracking.png",
        "monitoring_error_over_time.png",
    ):
        assert (tmp_path / name).exists()


def test_monitoring_log_stream_roundtrip(tmp_path):
    entry = logging_utils.update_monitor_log(
        "warn",
        {"mape": 27.5, "rmse": 80700.0},
        "000:00:12",
        "1.0",
        test=True,
        period=("2019-08-01", "2019-12-06"),
        extra={"model": "random_forest"},
        log_dir=tmp_path,
    )
    assert entry["kind"] == "monitor"
    entries = logging_utils.read_log("monitor", test=True, log_dir=tmp_path)
    assert entries[-1]["status"] == "warn"
    assert entries[-1]["metrics"]["mape"] == 27.5
    assert entries[-1]["period"] == ["2019-08-01", "2019-12-06"]
