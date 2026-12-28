# AAVAIL — AI Workflow Capstone: 30-Day Revenue Forecasting Service

End-to-end implementation of the IBM AI Enterprise Workflow capstone for
**AAVAIL**, a subscription video-streaming company. Management wants a service
that predicts monthly revenue for the **next 30 days** — for all countries
combined and for a single country — so that budget, staffing and content
decisions can be made from a number instead of a spreadsheet.

> **Status:** Part 1 (data investigation) is complete. Part 2 (model comparison
> and training) and Part 3 (Flask API, Docker, tests, post-production
> monitoring) are being added in the next commits on `main`.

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

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Part 1: ingest the training invoices into cached daily series
python -m aavail.ingestion --data-dir cs-train --verbose

# Part 1: regenerate the EDA figures and metrics
python scripts/eda_report.py

# tests
pytest -q tests
```

## Repository layout

```
aavail/                      Python package (the service)
  config.py                  lazy paths, environment overrides, thresholds
  errors.py                  package exception types
  ingestion.py               invoice JSON -> daily series (+ CSV cache, CLI)
scripts/eda_report.py        Part 1 EDA figures and metrics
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
