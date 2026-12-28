"""Flask API for the AAVAIL monthly revenue forecasting service.

Endpoints
---------
``GET  /health``                    liveness probe + environment summary
``POST /train`` (also ``GET``)      (re)train models; JSON body / query:
                                   ``series``, ``test``, ``clean``, ``model_name``
``GET  /predict?series=<id>&date=`` forecast for ``all`` or a country (slug or
                                   display name) starting on ``date`` (default:
                                   the day after the last observed day)
``GET  /predict/<series>``          path variant, e.g. ``/predict/united_kingdom``
``GET  /logfile?kind=predict``      tail of the JSON-lines audit log;
                                   ``kind`` = ``train`` | ``predict`` | ``monitor``

Run with ``python -m aavail.api`` (binds ``0.0.0.0:5000``; override with
``AAVAIL_HOST`` / ``AAVAIL_PORT``).
"""

from __future__ import annotations

import os
from typing import Any

from flask import Flask, jsonify, request

from aavail import __version__, config, logging_utils, model
from aavail.errors import (
    AAVAILError,
    DataSourceError,
    FeatureRangeError,
    ModelNotFoundError,
    UnknownSeriesError,
)


def _bool_arg(value: Any, default: bool = False) -> bool:
    """Coerce query-string / JSON booleans (``true``, ``1``, ``yes``)."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _split_series(value: Any) -> list[str] | None:
    """Normalise a ``series`` argument (``'all,united_kingdom'`` or a list)."""
    if value is None:
        return None
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",") if part.strip()]
        return items or None
    if isinstance(value, (list, tuple)):
        items = [str(part).strip() for part in value if str(part).strip()]
        return items or None
    return [str(value)]


def create_app(test: bool | None = None) -> Flask:
    """Application factory.

    ``test=True`` runs the API in the isolated test environment (separate
    ``models_test/`` and ``logs_test/`` directories and fast training).  When
    ``test`` is None the ``AAVAIL_ENV`` environment variable decides.
    """
    app = Flask(__name__)
    app.json.sort_keys = False

    def _is_test() -> bool:
        return config.is_test_env() if test is None else bool(test)

    # ------------------------------------------------------------------ health
    @app.get("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "service": "aavail-revenue-forecast",
                "version": __version__,
                "environment": "test" if _is_test() else "prod",
                "model_dir": str(config.model_dir()),
                "log_dir": str(config.log_dir()),
                "available_models": model.available_series(test=_is_test()),
            }
        )

    # ------------------------------------------------------------------- train
    @app.route("/train", methods=["POST", "GET"])
    def train():
        payload = request.get_json(silent=True) or {}
        series = _split_series(payload.get("series", request.args.get("series")))
        model_name = payload.get("model_name", request.args.get("model_name"))
        clean = _bool_arg(payload.get("clean", request.args.get("clean")), False)
        test_flag = _bool_arg(payload.get("test", request.args.get("test")), _is_test())
        try:
            summary = model.model_train(
                test=test_flag,
                series=series,
                clean=clean,
                model_name=model_name or None,
                verbose=False,
            )
        except UnknownSeriesError as exc:
            return jsonify({"error": str(exc), "available": exc.available}), 404
        except DataSourceError as exc:
            return jsonify({"error": str(exc)}), 500
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except AAVAILError as exc:
            return jsonify({"error": str(exc)}), 500
        return jsonify(summary)

    # ----------------------------------------------------------------- predict
    def _predict(series: str | None, date: str | None) -> Any:
        test_flag = _bool_arg(request.args.get("test"), _is_test())
        result = model.model_predict(
            series=series or "all", target_date=date, test=test_flag
        )
        return jsonify(result)

    def _predict_response(series: str | None, date: str | None):
        try:
            return _predict(series, date)
        except UnknownSeriesError as exc:
            return jsonify({"error": str(exc), "available": exc.available}), 404
        except ModelNotFoundError as exc:
            return jsonify({"error": str(exc)}), 409
        except FeatureRangeError as exc:
            return jsonify({"error": str(exc)}), 400
        except DataSourceError as exc:
            return jsonify({"error": str(exc)}), 500
        except AAVAILError as exc:
            return jsonify({"error": str(exc)}), 500

    @app.get("/predict")
    def predict_query():
        series = request.args.get("series", "all")
        date = request.args.get("date") or request.args.get("target_date")
        return _predict_response(series, date)

    @app.get("/predict/<path:series>")
    def predict_series(series: str):
        date = request.args.get("date") or request.args.get("target_date")
        return _predict_response(series, date)

    # ----------------------------------------------------------------- logfile
    @app.get("/logfile")
    def logfile():
        kind = request.args.get("kind", "predict")
        raw_limit = request.args.get("limit", "50")
        try:
            limit = None if raw_limit in ("all", "") else int(raw_limit)
        except ValueError:
            return jsonify({"error": "limit must be an integer or 'all'"}), 400
        if limit is not None and limit < 1:
            return jsonify({"error": "limit must be positive"}), 400
        test_flag = _bool_arg(request.args.get("test"), _is_test())
        try:
            entries = logging_utils.read_log(kind=kind, test=test_flag, limit=limit)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        path = logging_utils.log_path(kind, test=test_flag)
        return jsonify(
            {"kind": kind, "path": str(path), "count": len(entries), "entries": entries}
        )

    # ------------------------------------------------------------ error routes
    @app.errorhandler(404)
    def not_found(_err):
        return jsonify({"error": "not found"}), 404

    @app.errorhandler(405)
    def method_not_allowed(_err):
        return jsonify({"error": "method not allowed"}), 405

    return app


# module-level WSGI callable: ``flask run`` / gunicorn / Docker
app = create_app()


def main() -> None:
    host = os.environ.get("AAVAIL_HOST", config.DEFAULT_HOST)
    port = int(os.environ.get("AAVAIL_PORT", str(config.DEFAULT_PORT)))
    app.run(host=host, port=port)


if __name__ == "__main__":
    main()
