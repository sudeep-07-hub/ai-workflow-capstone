# Part 3 — Model production: API, Docker, tests and monitoring

*Deliverable for Part 3 of the IBM AI Enterprise Workflow capstone: a draft API
with train / predict / logfile endpoints, Docker bundling of API + model +
tests, test-driven iteration that anticipates scale, load and drift, a
post-production analysis of model performance against the business metric, and
the final summary report.*

---

## 1. The service at a glance

| Component | Where |
|---|---|
| Flask API (`/health`, `/train`, `/predict`, `/logfile`) | [`aavail/api.py`](../aavail/api.py) |
| Model training / prediction / bundles | [`aavail/model.py`](../aavail/model.py) |
| Feature engineering, ingestion, logs | `aavail/features.py`, `aavail/ingestion.py`, `aavail/logging_utils.py` |
| Post-production monitoring | [`aavail/monitoring.py`](../aavail/monitoring.py), [`scripts/monitoring_report.py`](../scripts/monitoring_report.py) |
| Test suite (72 tests) | [`tests/`](../tests) |
| Container | [`Dockerfile`](../Dockerfile), [`.dockerignore`](../.dockerignore) |
| Continuous integration | [`.github/workflows/tests.yml`](../.github/workflows/tests.yml) |

## 2. The Flask API

`aavail/api.py` exposes an application factory `create_app(test=None)` and a
module-level WSGI callable (`app`), so the service runs locally with
`python -m aavail.api`, with `flask run`, or behind any WSGI server (gunicorn,
the container). Host/port come from `AAVAIL_HOST` / `AAVAIL_PORT`
(default `0.0.0.0:5000`).

| Endpoint | Method | Behaviour |
|---|---|---|
| `/health` | GET | liveness probe: status, service name, version, environment (`prod`/`test`), model/log directories, available model series |
| `/predict?series=<id>&date=<date>` | GET | 30-day revenue forecast for `all` or a country (slug or display name); `date` optional (default: day after the last observed day, 2019-08-01); `target_date` accepted as an alias for `date` |
| `/predict/<series>` | GET | path variant of the same endpoint, e.g. `/predict/united_kingdom?date=2019-07-01` |
| `/train` | POST (JSON body) or GET (query) | (re)train models; parameters `series` (list or comma-separated), `model_name` (`auto` or a model/baseline name), `clean` (rebuild ingestion cache), `test` (fast isolated mode) |
| `/logfile?kind=<kind>&limit=<n>` | GET | tail of the JSON-lines audit log; `kind` = `train`, `predict` or `monitor`; `limit` integer or `all` |

**Examples (verified against a running server):**

```bash
curl http://localhost:5000/health
# {"status":"ok","service":"aavail-revenue-forecast","version":"1.0.0",
#  "environment":"prod","model_dir":".../models","log_dir":".../logs",
#  "available_models":["all","eire","france",...,"united_kingdom"]}

curl "http://localhost:5000/predict?series=all"
# {"series":"all","country":"all countries","target_date":"2019-08-01",
#  "target_month":"2019-08","window_days":30,"prediction":159722.98,
#  "model":"random_forest","model_version":"1.0","runtime":"000:00:00"}

curl "http://localhost:5000/predict/united_kingdom?date=2019-07-01"
# {"series":"united_kingdom","country":"United Kingdom","target_date":"2019-07-01",
#  "target_month":"2019-07","window_days":30,"prediction":166255.65,...}

curl -X POST http://localhost:5000/train -H 'Content-Type: application/json' \
     -d '{"series":["all"]}'
# {... "series": {"all": {"model": "random_forest", "validation": {...}, ...}}}

curl "http://localhost:5000/logfile?kind=predict&limit=5"
# {"kind":"predict","path":".../logs/predict-prod.log","count":2,"entries":[...]}
```

**Design choices.**

* **Series resolution** — `aavail.model.normalize_series` slugs the input, so
  `all`, `ALL`, `United Kingdom` and `united_kingdom` all work; the response
  carries both the series id and the display name from the ingestion manifest.
* **Date handling** — the target date is validated in the feature layer; an
  invalid or out-of-range date raises `FeatureRangeError` and becomes a **400**
  with the valid feature range in the message.
* **Error contract** — every failure is JSON with an `error` message:

  | Status | Cause |
  |---|---|
  | 400 | bad date / date outside the feature range, bad `limit`, unknown `model_name` |
  | 404 | unknown series (body includes the `available` series) or unknown route |
  | 405 | method not allowed |
  | 409 | series is known but has no trained model artifact yet (message says how to train) |
  | 500 | data source or other package error |

* **Model caching** — loaded bundles are cached in-process keyed by
  `(path, mtime, size)`, so repeated predictions do not re-read joblib files
  while a retrain (which changes the file) is picked up immediately.
* **Single training path** — `/train`, `scripts/train_models.py` and the test
  suite all call `model.model_train`; there is no second implementation to
  drift out of sync.

## 3. Audit logging

Every train / predict / monitor event is one JSON object per line
(`aavail/logging_utils.py`):

```json
{"timestamp": "2026-12-28T16:29:34+00:00", "level": "INFO", "kind": "predict",
 "test": false, "series": "all", "target_date": "2019-08-01",
 "y_pred": 159722.98, "y_proba": null, "runtime": "000:00:00",
 "model_version": "1.0", "model": "random_forest"}
```

* Three streams: `train`, `predict`, `monitor` — exposed by `/logfile`.
* Non-finite floats (NaN/inf) are rejected on write so the log stays valid
  JSON; malformed lines are skipped on read so one bad write cannot take down
  `/logfile`.
* Appends are guarded by a thread lock and flushed per line.
* **Test/production isolation** — `AAVAIL_ENV=test` (and the `AAVAIL_LOG_DIR`
  override in `tests/conftest.py`) sends test events to `tests/_output/logs`
  and test model artifacts to `tests/_output/models`, with a `test-sl-`
  filename prefix. A test run cannot overwrite a production model or log.

## 4. Test-driven development and the test suite

The service was exercised through tests first at each boundary: the API
contract tests define the endpoint behaviour and error codes, the feature
tests encode the no-leakage rule, and the model/logging tests pin the
artifact, prefix and log-stream isolation guarantees.

```
$ ./run_tests.sh            # sets AAVAIL_ENV=test, runs pytest -q tests
72 passed in 21.67s
```

| File | Tests | Covers |
|---|---:|---|
| `tests/test_ingestion.py` | 17 | missing/empty folders, alias normalisation, invoice-id cleaning, bad JSON/numeric/date rejection, gap-free daily aggregation, cache + manifest, disjoint train/production stacking |
| `tests/test_features.py` | 8 | feature names/shapes, target = next-30-day sum, trailing windows use only the past, future perturbation does not change the feature row, range errors, short-series rejection, month-start helper |
| `tests/test_model.py` | 13 | metrics, baselines, estimator validation, candidate + baseline comparison, test-prefix/isolated artifacts, train/predict for `all` and a country, human names, explicit dates, unknown series, prediction log, missing model error |
| `tests/test_logging.py` | 8 | prod/test path isolation, JSON-lines round trip, three separate streams, unknown kind, non-finite rejection, empty read, limit handling |
| `tests/test_api.py` | 17 | health, predict (all / country / path / display name / default / date), 404 unknown series, 400 bad and out-of-range dates, logfile (entries, limit all/0/bad, bad kind), `/train` (JSON, query, bad model name, unknown series), JSON 404/405 |
| `tests/test_monitoring.py` | 9 | status thresholds, forecast-day evaluation on a flat series, unobserved-window handling, daily/month-start evaluation, retraining simulation structure, full monitoring run writing metrics + figures, monitor-log round trip |

**How the design anticipates scale, load and drift.**

* *Repeated use* — the ingestion cache (CSV + manifest) is built once and
  reused; model bundles are cached by file stat; predictions only rebuild a
  single feature row from the cached daily series.
* *Correctness under change* — the cache manifest records the source file
  names and is rebuilt when the invoice file list changes; model artifacts are
  versioned (`sl-<series>-1_0.joblib`) and keyed in the log by
  `model_version`; `/train` can retrain one series, several, or all with a
  chosen model family or `auto`.
* *Drift* — `aavail/monitoring.py` recomputes forecast error against observed
  revenue, classifies it against `MONITOR_WARN_MAPE` (20%) and
  `MONITOR_DRIFT_MAPE` (30%), and records a `monitor` event; `/logfile?kind=monitor`
  makes those runs visible to the same audit trail. The retraining simulation
  checks whether refreshing the model fixes the drift.
* *Load* — the brief says only a few managers will be active users, so the
  design optimises for simplicity and auditability rather than throughput. The
  WSGI callable can still sit behind gunicorn, and the health endpoint /
  `HEALTHCHECK` supports orchestration probes. No load-test harness is
  included; the dominant first-request cost is the one-off cache build
  (`cs-train` ≈ 8 s, then served from CSV), after which predictions take
  milliseconds.

## 5. Docker

`Dockerfile` (python:3.12-slim):

* installs `requirements.txt`;
* copies the repository — API, package, tests, reports and the starter invoice
  data;
* runs the ingestion cache build and `scripts/train_models.py` **during the
  build**, so the image starts with all 11 production models already saved in
  `models/` and `/predict` works immediately;
* exposes port 5000 with a `HEALTHCHECK` against `/health`;
* starts the API with `python -m aavail.api`.

```bash
docker build -t aavail-capstone .
docker run --rm -p 5000:5000 aavail-capstone
curl http://localhost:5000/health
curl "http://localhost:5000/predict?series=all"

# unit tests bundled in the image
docker run --rm aavail-capstone python -m pytest -q tests
```

`.dockerignore` keeps `.git`, virtualenvs, local `models/`, `logs/`, caches and
test outputs out of the build context.

**Verification.** The image was built and exercised on macOS (arm64) with
Colima + Docker: `docker build -t aavail-capstone .` succeeded (1.05 GB image,
models trained during the build); the container's `/health` HEALTHCHECK reached
`healthy`; `GET /health` and `GET /predict` (all countries, a single country,
unknown series → 404, `/logfile`) responded as documented; and
`docker run --rm aavail-capstone ./run_tests.sh` reported **72 passed**.
Build-time model selection can differ marginally across platform/library
versions when candidate holdout scores are near-ties (for example Norway's
random-forest vs gradient-boosting choice), which is expected for
float-sensitive tree models. The GitHub Actions workflow runs the same test
suite on every push/PR in a clean environment.

## 6. Post-production analysis: model performance vs the business metric

`scripts/monitoring_report.py` (backed by `aavail/monitoring.py`) uses the
**unseen** production invoices in `cs-production/` — 2019-08-01 to
2019-12-06, 128 days — and the production model for `all` (random forest,
trained on `cs-train` only). Results are in
[`reports/part3_metrics.json`](../reports/part3_metrics.json).

### 6.1 What is evaluated

1. **Static daily tracking** — every start date from 2019-08-01 to 2019-11-07
   whose 30-day window is fully observed (99 starts). For each date the
   features use only data before the start date, and the forecast is compared
   with the revenue actually earned over `[date, date + 30 days)`.
2. **First-of-month forecasts** — the four manager-facing month starts
   (2019-08-01, 09-01, 10-01, 11-01), compared with actual revenue and with
   the naive last-30-days baseline.
3. **Retraining simulation** — at each month boundary the `all` model is
   retrained with the same automatic selection on every day observed before
   that boundary (training data + production seen so far) and used for that
   month's daily forecasts.

The health status uses the thresholds in `aavail/config.py`: `ok` < 20% MAPE,
`warn` 20–30%, `drift` ≥ 30%.

### 6.2 First-of-month forecasts (business view)

![Monthly monitoring](../reports/monitoring_actual_vs_predicted.png)

| Forecast start | Actual 30-day revenue | Forecast (random forest) | APE | Naive last 30 days | Naive APE |
|---|---:|---:|---:|---:|---:|
| 2019-08-01 | 139,042 | 159,723 | 14.87% | 182,878 | 31.53% |
| 2019-09-01 | 201,293 | 263,931 | 31.12% | 132,564 | 34.14% |
| 2019-10-01 | 261,545 | 201,376 | 23.01% | 201,293 | 23.04% |
| 2019-11-01 | 325,456 | 190,999 | 41.31% | 259,204 | 20.36% |

* Mean APE **27.58% → status `warn`** (naive: 27.27%, also `warn`).
* RMSE 80,700; MAE 69,486; total bias **−12.0%** (the model under-forecasts
  the four months). Sum of forecasts $816,028 vs actual $927,335 — a **$111k
  shortfall**; the naive baseline would forecast $775,939 (−16.3%).
* The model is better than the naive baseline on 3 of the 4 month starts
  (Aug, Sep, Oct) and worse in November, when revenue ramps sharply. Across
  the four points the naive baseline has the lower MAE (59.8k vs 69.5k) and
  RMSE (60.5k vs 80.7k) because its errors are spread more evenly, while the
  model's error is concentrated in November.

### 6.3 Daily tracking (service view)

![Daily tracking](../reports/monitoring_daily_tracking.png)
![APE over time](../reports/monitoring_error_over_time.png)

* 99 start dates: **MAPE 19.65% → status `ok`**, RMSE 66,091, MAE 51,533,
  bias −8.36%. The naive baseline on the same windows: MAPE 25.17%,
  bias −21.62%, RMSE 65,657.
* The model has **lower percentage error and much lower systematic
  under-forecasting** than persistence (bias −8.4% vs −21.6%), though it is a
  hair worse on RMSE (66.1k vs 65.7k).
* Error grows through time: monthly MAPE of daily starts is 12.0% in August,
  17.9% in September, 23.3% in October and 44.8% for the first week of
  November. The APE line sits above the 20% warn threshold for much of
  October–November and crosses the 30% drift threshold repeatedly in late
  October and November — the forecast is reacting to a real level shift
  (production revenue rises from ~$139k in August to ~$325k in November, a
  +134% ramp) that the model, trained on data ending July 2019, does not
  expect.

### 6.4 Retraining simulation

![Retraining simulation](../reports/monitoring_retraining.png)

| Retrain on | Model chosen | 30-day window starts scored | MAPE | Bias |
|---|---|---:|---:|---:|
| 2019-07-31 (start of Aug) | random_forest | 31 | 12.03% | +3.7% |
| 2019-08-31 (start of Sep) | random_forest | 30 | 18.91% | +18.1% |
| 2019-09-30 (start of Oct) | gradient_boosting | 31 | 25.21% | −26.0% |
| 2019-10-31 (start of Nov) | gradient_boosting | 7 | 42.38% | −43.4% |

Overall retrained: MAPE 20.38% (`warn`), RMSE 68,839, bias −8.63% — slightly
*worse* than the static model's 19.65% / 66,091 / −8.36%. Retraining adapts
the bias temporarily (September becomes +18% after seeing the August data)
but the automatic selection switches families (random forest → gradient
boosting), and neither model anticipates the November peak. **More frequent
retraining alone does not fix this drift.**

### 6.5 What this means for the business metric

The business metric is 30-day revenue in USD. A mean absolute percentage error
of ~20–28% translates into a typical miss of **$52k–$69k per 30-day window**
(about one fifth to just under one third of the ~$232–240k average forecast
window). For budget, staffing and content planning that is material: the
forecast is a useful indicator of direction and level, but it is not precise
enough to make dollar-exact commitments late in a year when revenue is ramping.
The recommendation that follows from the monitoring is to (a) use the daily
rolling forecast (MAPE 19.7%) rather than a single month-start number, (b)
treat the monitor status as `warn` and re-check when it crosses `drift`, (c)
add leading indicators (marketing spend, content release calendar, pricing) or
a local trend/seasonality model so the model can anticipate ramps instead of
reacting to them, and (d) keep the naive baseline visible as a sanity check,
because on this data a simple "repeat last month" is competitive.

## 7. Reproduce

```bash
# from a fresh clone
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m aavail.ingestion --data-dir cs-train       # daily cache
python scripts/train_models.py                       # 11 production models
python scripts/monitoring_report.py                   # monitoring metrics + figures + monitor log

python -m aavail.api                                  # serve on :5000
curl "http://localhost:5000/predict?series=all"

./run_tests.sh                                        # 72 passed
```

Artifacts: `reports/monitoring_actual_vs_predicted.png`,
`reports/monitoring_daily_tracking.png`,
`reports/monitoring_error_over_time.png`,
`reports/monitoring_retraining.png`, `reports/part3_metrics.json`; production
logs under `logs/*-prod.log` (gitignored, recreated on run).

## 8. Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `AAVAIL_ENV` | `prod` | `test` switches model/log dirs to test variants |
| `AAVAIL_DATA_DIR` | `cs-train/` | training invoice JSON folder |
| `AAVAIL_PRODUCTION_DATA_DIR` | `cs-production/` | production invoice JSON folder |
| `AAVAIL_CACHE_DIR` | `data/cache/` | daily CSV cache |
| `AAVAIL_MODEL_DIR` | `models/` | model artifacts |
| `AAVAIL_LOG_DIR` | `logs/` | JSON-lines audit logs |
| `AAVAIL_REPORTS_DIR` | `reports/` | generated reports |
| `AAVAIL_HOST` / `AAVAIL_PORT` | `0.0.0.0` / `5000` | API bind address |

## 9. Final report

The consolidated summary of findings from all three parts is in
[`final-report.md`](final-report.md).
