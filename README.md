# AAVAIL — AI Workflow Capstone: 30-Day Revenue Forecasting Service

End-to-end implementation of the IBM AI Enterprise Workflow capstone for
**AAVAIL**, a subscription video-streaming company. Management wants a service
that predicts monthly revenue for the **next 30 days** — for all countries
combined and for a single country — so that budget, staffing and content
decisions can be made from a number instead of a spreadsheet.

> **Status:** Parts 1 (data investigation) and 2 (model iteration) are complete.
> Part 3 (Flask API, Docker, service tests, post-production monitoring) is
> being added in the next commit on `main`.

## Part 1 — Data investigation

* Report: [`docs/part1-data-story.md`](docs/part1-data-story.md) — business
  opportunity, testable hypotheses, ideal data, ingestion, EDA findings.
* Ingestion package: [`aavail/ingestion.py`](aavail/ingestion.py)
  (`fetch_data`, `aggregate_daily`, `fetch_ts`, `combine_ts`).
* EDA script: [`scripts/eda_report.py`](scripts/eda_report.py) →
  [`reports/part1_metrics.json`](reports/part1_metrics.json) and four figures.

![Monthly revenue](reports/eda_monthly_revenue.png)

Key findings: 21 months (611 days) of training data, 815,011 invoice rows and
$3.9M revenue; the **United Kingdom earns 90.0%** of revenue (top-10: 97.76%);
revenue peaks in **November–December 2018**; Tuesdays are the strongest day
and Saturdays are effectively zero; daily revenue correlates ~0.40–0.53 with
purchases, streams, invoices and views.

## Part 2 — Model iteration and selection

* Report: [`docs/part2-modeling.md`](docs/part2-modeling.md) — forecasting
  approach, models compared, validation design, iterations, per-series results.
* Feature engineering: [`aavail/features.py`](aavail/features.py);
  training and prediction: [`aavail/model.py`](aavail/model.py);
  audit logs: [`aavail/logging_utils.py`](aavail/logging_utils.py).
* Scripts: [`scripts/model_report.py`](scripts/model_report.py) (holdout
  comparison + figures), [`scripts/iteration_experiments.py`](scripts/iteration_experiments.py)
  (transformation/feature iteration log), [`scripts/train_models.py`](scripts/train_models.py)
  (production training).

![Model comparison](reports/model_comparison.png)

Key findings: the target is revenue over `[d, d + 30 days)`, built from
trailing revenue windows (7/14/30/60/90 days), the same window one year earlier
and 30-day mean invoices/views. Three candidates — **ridge, random forest,
gradient boosting** — and two baselines — **naive last 30 days**, **seasonal
naive** — were scored on the same time-ordered holdout (last 90 feature rows):

* For `all countries`, the naive persistence baseline is strongest
  (RMSE 28.6k vs 45.5k for the best candidate, random forest); the candidate
  was still selected by the stated rule and the gap is reported in every
  training bundle and monitoring report.
* Iterations (delta target, log target, momentum features, longer lookbacks,
  an ensemble) are recorded in `reports/part2_iterations.json`; the delta
  target closes the gap (31.5k) but does not beat persistence on this holdout.
* **Machine learning beats the naive baseline on 7 of the 10 country series**
  (e.g. Singapore 0.16×, France 0.42×, Eire 0.53×), while it loses for `all`,
  the UK, Norway and Spain.

Selected families per series: random forest (6), gradient boosting (3),
ridge (2). `python scripts/train_models.py` retrains all 11 series on all
rows and writes `models/sl-<series>-1_0.joblib` plus `logs/train-prod.log`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Part 1: ingest the training invoices into cached daily series
python -m aavail.ingestion --data-dir cs-train --verbose

# Part 1: regenerate the EDA figures and metrics
python scripts/eda_report.py

# Part 2: model comparison, iteration log and production models
python scripts/model_report.py
python scripts/iteration_experiments.py
python scripts/train_models.py

# tests
pytest -q tests
```

## Repository layout

```
aavail/                      Python package (the service)
  config.py                  lazy paths, environment overrides, thresholds
  errors.py                  package exception types
  ingestion.py               invoice JSON -> daily series (+ CSV cache, CLI)
  features.py                30-day-ahead feature engineering
  model.py                   model comparison, training, saving, prediction
  logging_utils.py           JSON-lines train/predict/monitor logs
scripts/                     part-by-part report and training scripts
reports/                     generated figures and metrics.json files (committed)
docs/                        part-by-part reports and the original brief
cs-train/                    starter data: monthly invoices 2017-11 .. 2019-07
cs-production/               starter data: monthly invoices 2019-08 .. 2019-12
solution-guidance/           reference notes shipped with the original brief
tests/                       pytest suite
```

`cs-train/`, `cs-production/`, `solution-guidance/` and
`docs/assignment-brief.md` are the starter material from
[`aavail/ai-workflow-capstone`](https://github.com/aavail/ai-workflow-capstone).
