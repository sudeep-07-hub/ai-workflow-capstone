"""Unit tests for feature engineering and leakage safety."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aavail import features
from aavail.errors import FeatureRangeError


def test_engineer_features_shapes(ts_data):
    daily = ts_data["all"]
    X, y, dates = features.engineer_features(daily, training=True)
    assert len(X) == len(y) == len(dates)
    assert len(X) > 50
    assert not X.isna().any().any()
    assert np.isfinite(y).all()
    assert X.columns.tolist() == features.feature_names()
    assert np.all(dates[:-1] < dates[1:])  # dates strictly increasing


def test_target_is_revenue_over_next_30_days(ts_data):
    daily = ts_data["all"].copy()
    daily["date"] = pd.to_datetime(daily["date"])
    X, y, dates = features.engineer_features(daily, training=True)
    wanted = pd.Timestamp("2019-06-01")
    idx = int(np.flatnonzero(dates == np.datetime64(wanted.date(), "D"))[0])
    window = daily[(daily["date"] >= wanted) & (daily["date"] < wanted + pd.Timedelta(days=30))]
    assert len(window) == 30
    assert y[idx] == pytest.approx(window["revenue"].sum())


def test_trailing_windows_use_only_the_past(ts_data):
    daily = ts_data["all"].copy()
    daily["date"] = pd.to_datetime(daily["date"])
    X, _, dates = features.engineer_features(daily, training=True)
    wanted = pd.Timestamp("2019-06-01")
    idx = int(np.flatnonzero(dates == np.datetime64(wanted.date(), "D"))[0])
    row = X.iloc[idx]

    before = daily[daily["date"] < wanted]
    assert row["prev_7"] == pytest.approx(before.tail(7)["revenue"].sum())
    assert row["prev_30"] == pytest.approx(before.tail(30)["revenue"].sum())
    assert row["prev_90"] == pytest.approx(before.tail(90)["revenue"].sum())
    one_year = daily[
        (daily["date"] >= wanted - pd.Timedelta(days=365))
        & (daily["date"] < wanted - pd.Timedelta(days=365) + pd.Timedelta(days=30))
    ]
    assert row["prev_year_30"] == pytest.approx(one_year["revenue"].sum())


def test_future_values_do_not_change_the_feature_row(ts_data):
    """Perturbing revenue on/after the forecast date must not move features."""
    daily = ts_data["all"].copy()
    daily["date"] = pd.to_datetime(daily["date"])
    target = pd.Timestamp("2019-06-01")
    X_full, _ = features.features_for_date(daily, target)

    truncated = daily[daily["date"] < target].copy()
    perturbed = daily.copy()
    perturbed.loc[perturbed["date"] >= target, "revenue"] = 1_000_000.0
    X_perturbed, _ = features.features_for_date(perturbed, target)

    pd.testing.assert_frame_equal(X_full, X_perturbed)
    X_truncated, target_value = features.features_for_date(truncated, target)
    pd.testing.assert_frame_equal(X_full, X_truncated)
    assert target_value is None  # the 30-day window is not observed in truncated data


def test_features_for_date_returns_one_row(ts_data):
    daily = ts_data["all"]
    target = features.default_target_date(daily)
    assert str(target.date()) == "2019-08-01"
    X_row, target_value = features.features_for_date(daily, target)
    assert len(X_row) == 1
    assert not X_row.isna().any().any()
    assert target_value is None  # future window not observed


def test_features_for_date_out_of_range(ts_data):
    daily = ts_data["all"]
    with pytest.raises(FeatureRangeError):
        features.features_for_date(daily, "2030-01-01")
    with pytest.raises(FeatureRangeError):
        features.features_for_date(daily, "2017-11-28")
    with pytest.raises(FeatureRangeError):
        features.features_for_date(daily, "not-a-date")


def test_short_series_is_rejected():
    short = pd.DataFrame(
        {
            "date": pd.date_range("2019-01-01", periods=30, freq="D"),
            "revenue": np.arange(30, dtype=float),
        }
    )
    with pytest.raises(ValueError, match="at least"):
        features.engineer_features(short)


def test_month_start_dates():
    dates = features.month_start_dates("2019-08-15", "2019-11-02")
    assert [str(d.date()) for d in dates] == ["2019-09-01", "2019-10-01", "2019-11-01"]
