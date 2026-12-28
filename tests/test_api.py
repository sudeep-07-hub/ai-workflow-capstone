"""Unit tests for the Flask API (health, predict, train, logfile)."""

from __future__ import annotations

import pytest

from aavail import api, model


@pytest.fixture(scope="module")
def client(trained_test_models):
    app = api.create_app(test=True)
    app.config.update(TESTING=True)
    with app.test_client() as test_client:
        yield test_client


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["environment"] == "test"
    assert "all" in data["available_models"]
    assert "united_kingdom" in data["available_models"]


def test_predict_all_countries(client):
    resp = client.get("/predict?series=all")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["series"] == "all"
    assert data["country"] == "all countries"
    assert data["prediction"] > 0
    assert data["target_date"] == "2019-08-01"
    assert data["window_days"] == 30
    assert data["model"] in model.CANDIDATE_MODELS


def test_predict_specific_country_query_and_path(client):
    query = client.get("/predict?series=united_kingdom")
    path = client.get("/predict/united_kingdom")
    assert query.status_code == path.status_code == 200
    a, b = query.get_json(), path.get_json()
    assert a["series"] == b["series"] == "united_kingdom"
    assert a["prediction"] == b["prediction"]
    assert a["prediction"] > 0


def test_predict_accepts_human_country_name(client):
    resp = client.get("/predict", query_string={"series": "United Kingdom"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["series"] == "united_kingdom"
    assert data["country"] == "United Kingdom"


def test_predict_default_series_is_all(client):
    resp = client.get("/predict")
    assert resp.status_code == 200
    assert resp.get_json()["series"] == "all"


def test_predict_with_explicit_date(client):
    resp = client.get("/predict?series=all&date=2019-07-01")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["target_date"] == "2019-07-01"
    assert data["target_month"] == "2019-07"


def test_predict_unknown_series_is_404(client):
    resp = client.get("/predict/atlantis")
    assert resp.status_code == 404
    body = resp.get_json()
    assert "available" in body
    assert "all" in body["available"]


def test_predict_bad_date_is_400(client):
    resp = client.get("/predict?series=all&date=not-a-date")
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_predict_out_of_range_date_is_400(client):
    resp = client.get("/predict?series=all&date=2030-01-01")
    assert resp.status_code == 400


def test_logfile_returns_prediction_entries(client):
    client.get("/predict?series=all")
    resp = client.get("/logfile?kind=predict&limit=5")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["kind"] == "predict"
    assert data["count"] >= 1
    assert data["entries"][-1]["kind"] == "predict"
    assert data["entries"][-1]["series"] == "all"
    assert "tests" in data["path"] or "logs" in data["path"]


def test_logfile_limit_all_and_bad_limits(client):
    client.get("/predict?series=all")
    assert client.get("/logfile?kind=predict&limit=all").status_code == 200
    assert client.get("/logfile?kind=predict&limit=abc").status_code == 400
    assert client.get("/logfile?kind=predict&limit=0").status_code == 400


def test_logfile_bad_kind_is_400(client):
    assert client.get("/logfile?kind=banana").status_code == 400


def test_train_endpoint_trains_requested_series(client):
    resp = client.post("/train", json={"series": ["all"], "test": True})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["test"] is True
    assert "all" in data["series"]
    entry = data["series"]["all"]
    assert entry["model"] in model.CANDIDATE_MODELS
    assert entry["validation"]["baseline_rmse"] > 0


def test_train_endpoint_rejects_bad_model_name(client):
    resp = client.post("/train", json={"series": ["all"], "test": True, "model_name": "banana"})
    assert resp.status_code == 400


def test_train_endpoint_unknown_series_is_404(client):
    resp = client.post("/train", json={"series": ["atlantis"], "test": True})
    assert resp.status_code == 404


def test_train_query_string_variant(client):
    resp = client.get("/train?series=all&test=true")
    assert resp.status_code == 200
    assert resp.get_json()["series"]["all"]["model"] in model.CANDIDATE_MODELS


def test_404_and_405_return_json(client):
    resp = client.get("/nope")
    assert resp.status_code == 404
    assert resp.get_json()["error"] == "not found"
    resp = client.post("/health")
    assert resp.status_code == 405
    assert resp.get_json()["error"] == "method not allowed"
