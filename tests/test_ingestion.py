"""Unit tests for data ingestion and the daily-series cache."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from aavail import ingestion
from aavail.errors import DataSourceError

ROOT = pathlib.Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "cs-train"
PROD_DIR = ROOT / "cs-production"


def _write_rows(path: pathlib.Path, rows: list[dict]) -> None:
    path.write_text(json.dumps(rows), encoding="utf-8")


def _row(**overrides) -> dict:
    base = {
        "country": "United Kingdom",
        "customer_id": 1.0,
        "invoice": "1001",
        "price": 10.0,
        "stream_id": "S1",
        "times_viewed": 2,
        "year": 2019,
        "month": 1,
        "day": 1,
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------- real dataset
def test_fetch_ts_returns_all_and_countries(ts_data):
    assert "all" in ts_data
    assert len(ts_data) == 11  # all + top-10 countries
    frame = ts_data["all"]
    assert frame.columns.tolist() == ingestion.DAILY_COLUMNS
    assert len(frame) == 611
    assert frame["revenue"].notna().all()
    assert (frame["date"].diff().dropna() == pd.Timedelta(days=1)).all()


def test_fetch_data_cleans_invoice_ids_and_types():
    raw = ingestion.fetch_data(TRAIN_DIR)
    assert len(raw) == 815011
    assert raw["invoice"].str.fullmatch(r"\d+").all()
    assert raw["price"].notna().all()
    assert raw["invoice_date"].notna().all()
    assert str(raw["invoice_date"].min().date()) == "2017-11-28"
    assert str(raw["invoice_date"].max().date()) == "2019-07-31"
    assert raw["invoice_date"].is_monotonic_increasing


def test_fetch_ts_rejects_missing_directory(tmp_path):
    with pytest.raises(DataSourceError):
        ingestion.fetch_ts(tmp_path / "does-not-exist")


def test_fetch_ts_rejects_empty_directory(tmp_path):
    with pytest.raises(DataSourceError):
        ingestion.fetch_ts(tmp_path)


def test_top_countries_are_sorted_by_revenue():
    raw = ingestion.fetch_data(TRAIN_DIR)
    top = ingestion.top_countries(raw, n=5)
    assert top == ["United Kingdom", "EIRE", "Germany", "France", "Norway"]


def test_production_is_disjoint_from_training():
    train = ingestion.fetch_ts(TRAIN_DIR)["all"]
    prod = ingestion.fetch_ts(PROD_DIR, countries=["United Kingdom"])["all"]
    assert train["date"].max() < prod["date"].min()
    assert str(prod["date"].min().date()) == "2019-08-01"
    assert str(prod["date"].max().date()) == "2019-12-06"


# ------------------------------------------------------------ schema handling
def test_alias_normalisation_and_invoice_cleaning(tmp_path):
    rows = [
        {
            "country": "United Kingdom",
            "customer_id": 1.0,
            "invoice": "C1001",
            "total_price": 12.5,
            "StreamID": "s1",
            "TimesViewed": 3,
            "year": 2019,
            "month": 1,
            "day": 1,
        },
        {
            "country": "United Kingdom",
            "customer_id": 1.0,
            "invoice": "C1001",
            "total_price": 2.5,
            "StreamID": "s1",
            "TimesViewed": 1,
            "year": 2019,
            "month": 1,
            "day": 1,
        },
    ]
    _write_rows(tmp_path / "invoices-2019-01.json", rows)
    raw = ingestion.fetch_data(tmp_path)
    assert raw["invoice"].tolist() == ["1001", "1001"]
    assert raw["price"].tolist() == [12.5, 2.5]
    assert raw["times_viewed"].tolist() == [3, 1]
    assert raw["stream_id"].tolist() == ["s1", "s1"]


def test_invoice_without_digits_is_rejected(tmp_path):
    _write_rows(tmp_path / "invoices-2019-01.json", [_row(invoice="ABC")])
    with pytest.raises(DataSourceError, match="invoice"):
        ingestion.fetch_data(tmp_path)


def test_missing_column_is_rejected(tmp_path):
    rows = [_row()]
    for key in ("price",):
        rows[0].pop(key)
    _write_rows(tmp_path / "invoices-2019-01.json", rows)
    with pytest.raises(DataSourceError, match="missing required column"):
        ingestion.fetch_data(tmp_path)


def test_invalid_json_is_rejected(tmp_path):
    (tmp_path / "invoices-2019-01.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(DataSourceError, match="invalid JSON"):
        ingestion.fetch_data(tmp_path)


def test_non_numeric_price_is_rejected(tmp_path):
    _write_rows(tmp_path / "invoices-2019-01.json", [_row(price="free")])
    with pytest.raises(DataSourceError, match="price"):
        ingestion.fetch_data(tmp_path)


def test_invalid_calendar_date_is_rejected(tmp_path):
    _write_rows(tmp_path / "invoices-2019-01.json", [_row(month=2, day=30)])
    with pytest.raises(DataSourceError, match="calendar date"):
        ingestion.fetch_data(tmp_path)


# ---------------------------------------------------------- daily aggregation
def test_aggregate_daily_groups_and_fills_gaps(tmp_path):
    _write_rows(
        tmp_path / "invoices-2019-01.json",
        [
            _row(invoice="1001", price=10.0, day=1, times_viewed=2),
            _row(invoice="1001", price=5.0, day=1, times_viewed=1),
            _row(invoice="1002", price=7.0, day=3, times_viewed=4, stream_id="S2"),
        ],
    )
    raw = ingestion.fetch_data(tmp_path)
    daily = ingestion.aggregate_daily(raw)
    assert len(daily) == 3  # 2019-01-01, 01-02 (zero-filled), 01-03
    assert daily["revenue"].tolist() == [15.0, 0.0, 7.0]
    assert daily["purchases"].tolist() == [2, 0, 1]
    assert daily["unique_invoices"].tolist() == [1, 0, 1]
    assert daily["unique_streams"].tolist() == [1, 0, 1]
    assert daily["total_views"].tolist() == [3, 0, 4]
    assert daily["year_month"].tolist() == ["2019-01"] * 3


def test_aggregate_daily_filters_country():
    raw = ingestion.fetch_data(TRAIN_DIR)
    uk = ingestion.aggregate_daily(raw, "United Kingdom")
    total = ingestion.aggregate_daily(raw)
    assert uk["revenue"].sum() <= total["revenue"].sum()
    assert len(uk) == len(total)
    with pytest.raises(DataSourceError):
        ingestion.aggregate_daily(raw, "Atlantis")


def test_fetch_ts_cache_roundtrip(tmp_path):
    data_dir = tmp_path / "invoices"
    data_dir.mkdir()
    _write_rows(
        data_dir / "invoices-2019-01.json",
        [
            _row(country="Country A", price=10.0, day=1, invoice="1"),
            _row(country="Country B", price=4.0, day=2, invoice="2"),
        ],
    )
    cache = tmp_path / "cache"
    first = ingestion.fetch_ts(data_dir, cache_dir=cache, verbose=False)
    assert set(first) == {"all", "country_a", "country_b"}
    assert (cache / "manifest.json").exists()
    assert sorted(p.name for p in cache.glob("ts-*.csv")) == [
        "ts-all.csv",
        "ts-country_a.csv",
        "ts-country_b.csv",
    ]
    manifest = ingestion.read_cache_manifest(data_dir, cache)
    assert manifest["series"]["country_a"] == "Country A"

    # second call is served from the cache and returns the same data
    second = ingestion.fetch_ts(data_dir, cache_dir=cache)
    pd.testing.assert_frame_equal(first["all"], second["all"])


def test_combine_ts_rejects_overlap(tmp_path):
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2019-01-01", "2019-01-02"]),
            "purchases": [1, 1],
            "unique_invoices": [1, 1],
            "unique_streams": [1, 1],
            "total_views": [2, 2],
            "year_month": ["2019-01", "2019-01"],
            "revenue": [10.0, 10.0],
        }
    )
    with pytest.raises(DataSourceError, match="overlap"):
        ingestion.combine_ts({"all": df}, {"all": df})


def test_combine_ts_stacks_disjoint_series():
    first = pd.DataFrame(
        {
            "date": pd.to_datetime(["2019-01-01", "2019-01-02"]),
            "purchases": [1, 1],
            "unique_invoices": [1, 1],
            "unique_streams": [1, 1],
            "total_views": [2, 2],
            "year_month": ["2019-01", "2019-01"],
            "revenue": [10.0, 10.0],
        }
    )
    second = pd.DataFrame(
        {
            "date": pd.to_datetime(["2019-01-04"]),
            "purchases": [2],
            "unique_invoices": [2],
            "unique_streams": [1],
            "total_views": [5],
            "year_month": ["2019-01"],
            "revenue": [20.0],
        }
    )
    combined = ingestion.combine_ts({"all": first}, {"all": second})["all"]
    assert len(combined) == 4  # gap day 2019-01-03 filled with zeros
    assert combined["revenue"].tolist() == [10.0, 10.0, 0.0, 20.0]
