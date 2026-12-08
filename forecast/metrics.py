"""Backtest metrics for positive-demand accuracy and errors across all days."""

from pathlib import Path

import numpy as np
import pandas as pd

PRIORITY_VENUES = ("담하", "미라시아")


def scored_rows(batch, prediction):
    prediction = np.asarray(prediction)
    if prediction.shape != batch.target.shape or not np.isfinite(prediction).all():
        raise ValueError("Expected one finite prediction for each validation target.")
    horizon = prediction.shape[1]
    rows = pd.DataFrame({
        "venue": np.repeat(batch.venues, horizon),
        "menu": np.repeat(batch.keys, horizon),
        "date": batch.dates.ravel(),
        "horizon": np.tile(np.arange(1, horizon + 1), len(batch.keys)),
        "actual": batch.target.ravel(),
        "forecast": np.maximum(prediction.ravel(), 0),
    }).dropna(subset=["actual"])
    rows["absolute_error"] = (rows["actual"] - rows["forecast"]).abs()
    positive = rows["actual"].gt(0)
    rows["positive_smape"] = (
        2 * rows["absolute_error"] / (rows["actual"] + rows["forecast"]).where(positive)
    )
    return rows


def grouped_metrics(rows, group):
    return rows.groupby(group, observed=True).agg(
        rows=("actual", "size"),
        positive_rows=("positive_smape", "count"),
        positive_smape=("positive_smape", "mean"),
        mae=("absolute_error", "mean"),
    ).reset_index()


def score(batch, prediction):
    rows = scored_rows(batch, prediction)
    venues = grouped_metrics(rows, "venue")
    priority = venues.loc[venues["venue"].isin(PRIORITY_VENUES), "positive_smape"]
    zeros = rows.loc[rows["actual"].eq(0), "forecast"]
    return {
        "venue_macro_positive_smape": venues["positive_smape"].mean(),
        "priority_venue_positive_smape": priority.mean(),
        "pooled_positive_smape": rows["positive_smape"].mean(),
        "mae": rows["absolute_error"].mean(),
        "zero_day_forecast_ge_1": zeros.ge(1).mean(),
    }


def save_backtest(batch, predictions, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary, venues, horizons = [], [], []
    for model, prediction in predictions.items():
        summary.append({"model": model, **score(batch, prediction)})
        rows = scored_rows(batch, prediction)
        venues.append(grouped_metrics(rows, "venue").assign(model=model))
        horizons.append(grouped_metrics(rows, "horizon").assign(model=model))
    result = pd.DataFrame(summary)
    result.to_csv(output_dir / "validation.csv", index=False)
    pd.concat(venues, ignore_index=True).to_csv(
        output_dir / "validation_by_venue.csv", index=False, encoding="utf-8-sig"
    )
    pd.concat(horizons, ignore_index=True).to_csv(output_dir / "validation_by_horizon.csv", index=False)
    return result.sort_values("venue_macro_positive_smape", kind="stable")
