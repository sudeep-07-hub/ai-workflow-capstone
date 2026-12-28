#!/usr/bin/env python3
"""Part 2 report: compare candidate models and baselines on a time-ordered holdout.

Run from the repository root::

    python scripts/model_report.py

For every series (``all`` plus the top-10 countries) the script trains the
model family via ``aavail.model.train_series`` and records the holdout scores
of the three candidate learners and the two baselines.

Outputs (under ``reports/`` unless ``AAVAIL_REPORTS_DIR`` is set):

* ``model_comparison.png``           holdout RMSE of baselines vs candidates (all countries)
* ``baseline_comparison.png``        holdout actual vs chosen model vs naive baseline
* ``model_vs_baseline_by_series.png`` chosen candidate RMSE / naive baseline RMSE per series
* ``part2_metrics.json``             per-series holdout metrics and selections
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

from aavail import config, features, ingestion, model  # noqa: E402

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


def _summarise_bundle(bundle: dict) -> dict:
    return {
        "series": bundle["series"],
        "chosen_model": bundle["model_name"],
        "train_rows": bundle["train_rows"],
        "train_start": bundle["train_start"],
        "train_end": bundle["train_end"],
        "holdout": bundle["holdout"],
        "validation": bundle["validation"],
        "candidates": bundle["candidates"],
        "baselines": bundle["baseline_holdout"],
        "target_mean": bundle["target_mean"],
        "target_std": bundle["target_std"],
    }


def build_model_report(reports: Path | None = None) -> dict:
    """Compute the Part 2 metrics, write the figures and the metrics JSON."""
    reports = Path(reports) if reports is not None else config.reports_dir()
    reports.mkdir(parents=True, exist_ok=True)

    ts_data = ingestion.fetch_ts(config.data_dir())
    series: dict[str, dict] = {}
    for sid, daily in ts_data.items():
        bundle = model.train_series(daily, series=sid, model_name="auto", test=False)
        series[sid] = _summarise_bundle(bundle)

    aggregate = series["all"]

    # ------------------------------------------------------- model comparison
    labels = [*model.BASELINE_MODELS, *model.CANDIDATE_MODELS]
    rmse = [
        *(aggregate["baselines"][name]["rmse"] for name in model.BASELINE_MODELS),
        *(aggregate["candidates"][name]["rmse"] for name in model.CANDIDATE_MODELS),
    ]
    colors = ["#9e9e9e"] * len(model.BASELINE_MODELS) + ["#3b6ea5"] * len(model.CANDIDATE_MODELS)
    chosen = aggregate["chosen_model"]
    colors[labels.index(chosen)] = "#2e8b57"

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    bars = ax.bar(labels, rmse, color=colors)
    for bar, value in zip(bars, rmse):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.01,
            f"{value / 1000:,.1f}k",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title(
        "Holdout RMSE — baselines vs candidate models, all countries (last 90 feature rows)"
    )
    ax.set_ylabel("RMSE (USD, 30-day revenue)")
    ax.tick_params(axis="x", rotation=15)
    ax.set_ylim(0, max(rmse) * 1.15)
    _save(fig, "model_comparison.png", reports)

    # --------------------------------------------------- baseline comparison
    daily = ts_data["all"]
    X, y, dates = features.engineer_features(daily, training=True)
    n = len(X)
    n_val = min(90, max(5, n // 4))
    n_val = min(n_val, n - 10)
    X_fit, y_fit = X.iloc[: n - n_val], y[: n - n_val]
    X_val, y_val = X.iloc[n - n_val :], y[n - n_val :]
    val_dates = pd.to_datetime(pd.Series(dates[n - n_val :]))

    estimator = model.make_estimator(chosen, fast=False).fit(X_fit, y_fit)
    pred_model = np.maximum(np.asarray(estimator.predict(X_val), dtype=float), 0.0)
    pred_base = model.baseline_predictions("naive_last_30", X_val)

    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(val_dates, y_val, color="#1f3b5c", linewidth=2.2, label="actual 30-day revenue")
    ax.plot(val_dates, pred_model, color="#2e8b57", linewidth=1.8, label=f"model ({chosen})")
    ax.plot(
        val_dates,
        pred_base,
        color="#9e9e9e",
        linewidth=1.6,
        linestyle="--",
        label="baseline (naive last 30 days)",
    )
    ax.set_title("Holdout window — actual vs forecast, all countries")
    ax.set_ylabel("30-day revenue (USD)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k"))
    ax.legend()
    _save(fig, "baseline_comparison.png", reports)

    # ------------------------------------------- model vs baseline by series
    ratio_rows = []
    for sid, entry in series.items():
        naive_rmse = float(entry["baselines"]["naive_last_30"]["rmse"])
        chosen_rmse = float(entry["validation"]["rmse"])
        ratio_rows.append(
            {
                "series": sid,
                "chosen_model": entry["chosen_model"],
                "model_rmse": chosen_rmse,
                "naive_rmse": naive_rmse,
                "ratio": chosen_rmse / naive_rmse if naive_rmse > 0 else float("nan"),
            }
        )
    ratio_df = pd.DataFrame(ratio_rows).sort_values("ratio")
    bar_colors = ["#2e8b57" if r < 1.0 else "#b3564b" for r in ratio_df["ratio"]]

    fig, ax = plt.subplots(figsize=(11, 4.8))
    bars = ax.bar(ratio_df["series"], ratio_df["ratio"], color=bar_colors)
    ax.axhline(1.0, color="#333333", linewidth=1, linestyle="--")
    for bar, (_, row) in zip(bars, ratio_df.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{row['ratio']:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_title(
        "Selected candidate RMSE relative to the naive baseline (below 1.0 = model beats persistence)"
    )
    ax.set_ylabel("RMSE ratio (candidate / naive)")
    ax.set_ylim(0, max(1.8, float(ratio_df["ratio"].max()) * 1.15))
    ax.tick_params(axis="x", rotation=30)
    _save(fig, "model_vs_baseline_by_series.png", reports)

    # ------------------------------------------------------------------ JSON
    selected_counts: dict[str, int] = {}
    for entry in series.values():
        selected_counts[entry["chosen_model"]] = selected_counts.get(entry["chosen_model"], 0) + 1

    metrics = {
        "methodology": {
            "target": "revenue over the 30 days starting on the forecast date",
            "validation": "time-ordered holdout: the most recent 90 feature rows of each series",
            "candidates": list(model.CANDIDATE_MODELS),
            "baselines": list(model.BASELINE_MODELS),
            "selection": "lowest holdout RMSE among candidates (model_name='auto')",
        },
        "aggregate": aggregate,
        "series": series,
        "selected_counts": selected_counts,
        "baseline_comparison": {
            "holdout_rows": int(n_val),
            "model_rmse": round(
                float(np.sqrt(np.mean((pred_model - y_val) ** 2))), 2
            ),
            "model_mape": round(
                float(np.mean(np.abs(pred_model - y_val) / y_val) * 100.0), 2
            ),
            "baseline_rmse": round(
                float(np.sqrt(np.mean((pred_base - y_val) ** 2))), 2
            ),
            "baseline_mape": round(
                float(np.mean(np.abs(pred_base - y_val) / y_val) * 100.0), 2
            ),
        },
        "model_vs_baseline_by_series": ratio_rows,
    }
    out = reports / "part2_metrics.json"
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print("saved", out)
    return metrics


def main() -> dict:
    metrics = build_model_report()
    print("selected models:", metrics["selected_counts"])
    for sid, entry in metrics["series"].items():
        print(
            f"{sid:<18} model={entry['chosen_model']:<17} "
            f"rmse={entry['validation']['rmse']:>10,.0f} "
            f"naive_rmse={entry['baselines']['naive_last_30']['rmse']:>10,.0f}"
        )
    print(json.dumps(metrics["baseline_comparison"], indent=2))
    return metrics


if __name__ == "__main__":
    main()
