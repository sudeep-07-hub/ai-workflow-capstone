"""Unit tests for model comparison, training, saving and prediction."""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest

from aavail import config, logging_utils, model
from aavail.errors import ModelNotFoundError, UnknownSeriesError

ROOT = pathlib.Path(__file__).resolve().parents[1]


# ----------------------------------------------------------- small components
def test_regression_metrics():
    metrics = model.regression_metrics(np.array([100.0, 200.0]), np.array([110.0, 190.0]))
    assert metrics["rmse"] == pytest.approx(10.0)
    assert metrics["mae"] == pytest.approx(10.0)
    assert metrics["mape"] == pytest.approx(7.5)
    assert metrics["bias_pct"] == pytest.approx(0.0)
    assert metrics["n"] == 2


def test_baseline_predictions():
    X = pd.DataFrame(
        {
            "prev_30": [100.0, 50.0, 80.0],
            "prev_year_30": [90.0, 0.0, 0.0],
        }
    )
    assert model.baseline_predictions("naive_last_30", X).tolist() == [100.0, 50.0, 80.0]
    # seasonal naive falls back to persistence when no year-ago window exists
    assert model.baseline_predictions("seasonal_naive", X).tolist() == [90.0, 50.0, 80.0]
    with pytest.raises(ValueError):
        model.baseline_predictions("banana", X)


def test_make_estimator_rejects_unknown_name():
    with pytest.raises(ValueError):
        model.make_estimator("banana")


def test_normalize_series():
    assert model.normalize_series(None) == "all"
    assert model.normalize_series("ALL") == "all"
    assert model.normalize_series("United Kingdom") == "united_kingdom"
    assert model.normalize_series("hong-kong") == "hong_kong"


# ----------------------------------------------------------- trained fixtures
def test_train_compares_candidates_and_baselines(trained_test_models):
    summary = trained_test_models
    assert summary["test"] is True
    assert set(summary["series"]) == {"all", "united_kingdom"}
    entry = summary["series"]["all"]
    assert entry["model"] in model.CANDIDATE_MODELS
    assert set(entry["candidates"]) == set(model.CANDIDATE_MODELS)
    assert set(entry["baselines"]) == set(model.BASELINE_MODELS)
    assert entry["validation"]["baseline_rmse"] > 0
    assert entry["validation"]["rmse"] >= 0
    assert entry["validation"]["n"] > 0


def test_test_models_use_test_prefix_and_separate_dir(trained_test_models):
    model_dir = pathlib.Path(config.model_dir())
    assert str(ROOT / "tests" / "_output") in str(model_dir)
    files = sorted(model_dir.glob("*.joblib"))
    assert len(files) >= 2
    assert all(path.name.startswith("test-sl-") for path in files)
    assert (model_dir / "test-sl-all-1_0.joblib").exists()
    assert (model_dir / "test-sl-united_kingdom-1_0.joblib").exists()


def test_model_train_unknown_series_raises(trained_test_models):
    with pytest.raises(UnknownSeriesError):
        model.model_train(test=True, series=["atlantis"], verbose=False)


def test_predict_for_all_and_country(trained_test_models):
    all_pred = model.model_predict("all", test=True)
    uk_pred = model.model_predict("united_kingdom", test=True)
    for pred in (all_pred, uk_pred):
        assert pred["prediction"] > 0
        assert pred["target_date"] == "2019-08-01"
        assert pred["target_month"] == "2019-08"
        assert pred["window_days"] == 30
        assert pred["model"] in model.CANDIDATE_MODELS
    assert all_pred["series"] == "all"
    assert all_pred["country"] == "all countries"
    assert uk_pred["series"] == "united_kingdom"
    assert uk_pred["country"] == "United Kingdom"


def test_predict_accepts_human_country_name(trained_test_models):
    by_name = model.model_predict("United Kingdom", test=True)
    by_slug = model.model_predict("united_kingdom", test=True)
    assert by_name["series"] == by_slug["series"] == "united_kingdom"
    assert by_name["prediction"] == by_slug["prediction"]


def test_predict_explicit_target_date(trained_test_models):
    pred = model.model_predict("all", target_date="2019-07-01", test=True)
    assert pred["target_date"] == "2019-07-01"
    assert pred["target_month"] == "2019-07"


def test_predict_unknown_series_raises(trained_test_models):
    with pytest.raises(UnknownSeriesError):
        model.model_predict("atlantis", test=True)


def test_predict_logs_to_the_test_stream(trained_test_models):
    logging_utils.read_log("predict", test=True, limit=None)  # ensure stream readable
    before = logging_utils.log_size("predict", test=True)
    model.model_predict("all", test=True)
    after = logging_utils.log_size("predict", test=True)
    assert after == before + 1
    entry = logging_utils.read_log("predict", test=True, limit=1)[0]
    assert entry["series"] == "all"
    assert entry["target_date"] == "2019-08-01"
    assert entry["test"] is True


def test_missing_model_raises_model_not_found(ts_data, tmp_path):
    with pytest.raises(ModelNotFoundError):
        model.load_model("all", test=True, model_dir=tmp_path)
