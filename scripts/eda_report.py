#!/usr/bin/env python3
"""Part 1 report: explore the AAVAIL invoice data and generate EDA figures.

Run from the repository root::

    python scripts/eda_report.py

Outputs (under ``reports/`` unless ``AAVAIL_REPORTS_DIR`` is set):

* ``eda_monthly_revenue.png``   monthly revenue across the training months
* ``eda_top_countries.png``     top-10 countries by total revenue
* ``eda_daily_revenue.png``     daily revenue with a 30-day rolling mean
* ``eda_weekday_revenue.png``   average daily revenue by day of week
* ``part1_metrics.json``        every number quoted in the Part 1 report
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aavail import config, ingestion  # noqa: E402

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

plt.rcParams.update(
    {
        "figure.autolayout": True,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _save(fig: plt.Figure, name: str, reports: Path) -> Path:
    fig.tight_layout()
    out = reports / name
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("saved", out)
    return out


def build_eda(reports: Path | None = None) -> dict:
    """Compute the Part 1 metrics and write the EDA figures and JSON."""
    reports = Path(reports) if reports is not None else config.reports_dir()
    reports.mkdir(parents=True, exist_ok=True)

    data_dir = config.data_dir()
    raw = ingestion.fetch_data(data_dir)
    daily = ingestion.fetch_ts(data_dir)["all"]
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])

    file_names = [p.name for p in ingestion.list_invoice_files(data_dir)]
    monthly = (
        daily.groupby("year_month", as_index=False)["revenue"].sum().sort_values("year_month")
    )
    monthly["month_start"] = pd.to_datetime(monthly["year_month"] + "-01")

    totals = (
        raw.groupby("country", observed=True)["price"]
        .sum()
        .sort_values(ascending=False)
    )
    top = totals.head(config.TOP_N_COUNTRIES)
    total_revenue = float(totals.sum())

    # ------------------------------------------------------------------ figure 1
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(monthly["month_start"], monthly["revenue"], width=24, color="#3b6ea5", alpha=0.85)
    ax.plot(monthly["month_start"], monthly["revenue"], color="#1f3b5c", marker="o", linewidth=1.5)
    ax.set_title("AAVAIL monthly revenue — all countries (cs-train, 2017-11 to 2019-07)")
    ax.set_xlabel("month")
    ax.set_ylabel("revenue (USD)")
    ax.tick_params(axis="x", rotation=45)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k"))
    _save(fig, "eda_monthly_revenue.png", reports)

    # ------------------------------------------------------------------ figure 2
    fig, ax = plt.subplots(figsize=(10, 5))
    ordered = top.iloc[::-1]
    bars = ax.barh(list(ordered.index), ordered.values, color="#3b6ea5")
    for bar, value in zip(bars, ordered.values):
        ax.text(
            bar.get_width() * 1.01,
            bar.get_y() + bar.get_height() / 2,
            f"{value / total_revenue * 100:.1f}%",
            va="center",
            fontsize=9,
        )
    ax.set_title("Top-10 countries by total revenue (cs-train)")
    ax.set_xlabel("total revenue (USD)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k"))
    ax.set_xlim(0, float(ordered.max()) * 1.18)
    _save(fig, "eda_top_countries.png", reports)

    # ------------------------------------------------------------------ figure 3
    dl = daily.copy()
    dl["rolling_30d"] = dl["revenue"].rolling(30, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(dl["date"], dl["revenue"], color="#9db8d2", alpha=0.7, linewidth=0.8, label="daily revenue")
    ax.plot(dl["date"], dl["rolling_30d"], color="#1f3b5c", linewidth=2, label="30-day rolling mean")
    ax.set_title("Daily revenue — all countries (cs-train)")
    ax.set_xlabel("date")
    ax.set_ylabel("revenue (USD)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k"))
    ax.legend()
    _save(fig, "eda_daily_revenue.png", reports)

    # ------------------------------------------------------------------ figure 4
    weekday = (
        daily.assign(weekday=daily["date"].dt.dayofweek)
        .groupby("weekday")["revenue"]
        .mean()
        .reindex(range(7))
    )
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(WEEKDAYS, weekday.values, color="#3b6ea5")
    ax.set_title("Average daily revenue by day of week (cs-train)")
    ax.set_ylabel("mean daily revenue (USD)")
    _save(fig, "eda_weekday_revenue.png", reports)

    # ------------------------------------------------------------------ metrics
    daily_corr = {
        column: round(float(np.corrcoef(daily["revenue"], daily[column])[0, 1]), 3)
        for column in ("purchases", "unique_invoices", "unique_streams", "total_views")
    }

    metrics = {
        "dataset": {
            "source": data_dir.name,
            "files": len(file_names),
            "files_list": file_names,
            "rows": int(len(raw)),
            "first_date": str(daily["date"].min().date()),
            "last_date": str(daily["date"].max().date()),
            "calendar_days": int(len(daily)),
            "months": int(len(monthly)),
            "countries": int(raw["country"].nunique()),
            "customers": int(raw["customer_id"].dropna().nunique()),
            "invoices": int(raw["invoice"].nunique()),
            "streams": int(raw["stream_id"].nunique()),
        },
        "revenue": {
            "total": round(total_revenue, 2),
            "mean_daily": round(float(daily["revenue"].mean()), 2),
            "median_daily": round(float(daily["revenue"].median()), 2),
            "max_daily": round(float(daily["revenue"].max()), 2),
            "max_daily_date": str(daily.loc[daily["revenue"].idxmax(), "date"].date()),
            "min_daily": round(float(daily["revenue"].min()), 2),
            "mean_monthly": round(float(monthly["revenue"].mean()), 2),
            "best_month": str(monthly.loc[monthly["revenue"].idxmax(), "year_month"]),
            "best_month_revenue": round(float(monthly["revenue"].max()), 2),
            "worst_month": str(monthly.loc[monthly["revenue"].idxmin(), "year_month"]),
            "worst_month_revenue": round(float(monthly["revenue"].min()), 2),
        },
        "monthly_revenue": [
            {"month": row.year_month, "revenue": round(float(row.revenue), 2)}
            for row in monthly.itertuples(index=False)
        ],
        "top_countries": [
            {
                "country": str(country),
                "revenue": round(float(revenue), 2),
                "share_pct": round(float(revenue) / total_revenue * 100.0, 2),
            }
            for country, revenue in top.items()
        ],
        "top10_share_pct": round(float(top.sum()) / total_revenue * 100.0, 2),
        "weekday_mean_revenue": {
            name: round(float(value), 2) for name, value in zip(WEEKDAYS, weekday.values)
        },
        "daily_correlations": daily_corr,
    }
    out = reports / "part1_metrics.json"
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print("saved", out)
    return metrics


def main() -> dict:
    metrics = build_eda()
    print(json.dumps(metrics["dataset"], indent=2))
    print(json.dumps(metrics["revenue"], indent=2))
    print("top countries:", [c["country"] for c in metrics["top_countries"]])
    print("top-10 share %:", metrics["top10_share_pct"])
    print("daily correlations:", metrics["daily_correlations"])
    return metrics


if __name__ == "__main__":
    main()
