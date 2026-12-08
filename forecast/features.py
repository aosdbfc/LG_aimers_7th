"""Construct causal menu features from a single lookback and known calendar dates."""

import numpy as np
import pandas as pd

from forecast.data import HORIZON, LOOKBACK

LAG_COLUMNS = [f"lag_{lag}" for lag in (1, 2, 7, 14, 21, 28)]
GROUPS = {
    "base": ["series", "venue", "horizon", *LAG_COLUMNS],
    "level": ["mean_7", "mean_14", "mean_28", "recent_level_change", "max_28", "std_28"],
    "intermittency": ["sold_fraction_28", "mean_positive_28", "days_since_sale", "missing_fraction_28"],
    "weekly": ["same_weekday_mean", "same_weekday_sold_fraction"],
    "calendar": ["weekday", "is_weekend", "month", "annual_sin", "annual_cos", "fixed_holiday"],
    "menu": ["group_menu", "option_menu", "drink_menu"],
}
FULL = tuple(GROUPS)[1:]
CATEGORICAL = ["series", "venue"]
FIXED_HOLIDAYS = {101, 301, 505, 606, 815, 1003, 1009, 1225}


def observed_mean(values, axis):
    count = np.isfinite(values).sum(axis=axis)
    total = np.nansum(values, axis=axis)
    return np.divide(total, count, out=np.zeros_like(total), where=count > 0)


def tabular_features(batch, blocks=FULL):
    history = batch.history
    dates = pd.DatetimeIndex(batch.dates.ravel())
    n_windows = len(batch.keys)

    def repeat(values):
        return np.repeat(values, HORIZON)

    features = {
        "series": pd.Categorical(repeat(batch.keys)),
        "venue": pd.Categorical(repeat(batch.venues)),
        "horizon": np.tile(np.arange(1, HORIZON + 1), n_windows),
    }
    for lag in (1, 2, 7, 14, 21, 28):
        features[f"lag_{lag}"] = repeat(history[:, -lag])

    known = np.isfinite(history)
    positive = (history > 0) & known
    if "level" in blocks:
        mean_7 = observed_mean(history[:, -7:], axis=1)
        mean_28 = observed_mean(history, axis=1)
        std_28 = np.sqrt(observed_mean((history - mean_28[:, None]) ** 2, axis=1))
        features.update({
            "mean_7": repeat(mean_7),
            "mean_14": repeat(observed_mean(history[:, -14:], axis=1)),
            "mean_28": repeat(mean_28),
            "recent_level_change": repeat(np.log1p(mean_7) - np.log1p(mean_28)),
            "max_28": repeat(np.nan_to_num(history, nan=0.0).max(axis=1)),
            "std_28": repeat(std_28),
        })

    if "intermittency" in blocks:
        days_since_sale = np.where(positive.any(axis=1), positive[:, ::-1].argmax(axis=1), LOOKBACK)
        features.update({
            "sold_fraction_28": repeat(observed_mean(np.where(known, positive, np.nan), axis=1)),
            "mean_positive_28": repeat(observed_mean(np.where(positive, history, np.nan), axis=1)),
            "days_since_sale": repeat(days_since_sale),
            "missing_fraction_28": repeat(1 - known.mean(axis=1)),
        })

    if "weekly" in blocks:
        weeks = history.reshape(n_windows, LOOKBACK // HORIZON, HORIZON)
        sold = np.where(np.isfinite(weeks), weeks > 0, np.nan)
        features["same_weekday_mean"] = observed_mean(weeks, axis=1).ravel()
        features["same_weekday_sold_fraction"] = observed_mean(sold, axis=1).ravel()

    if "calendar" in blocks:
        angle = 2 * np.pi * dates.dayofyear.to_numpy() / 365.25
        features.update({
            "weekday": dates.dayofweek,
            "is_weekend": dates.dayofweek >= 5,
            "month": dates.month,
            "annual_sin": np.sin(angle),
            "annual_cos": np.cos(angle),
            "fixed_holiday": np.isin(dates.month * 100 + dates.day, list(FIXED_HOLIDAYS)),
        })

    if "menu" in blocks:
        items = pd.Series(batch.keys).str.split("_", n=1).str[-1].str.casefold()
        features.update({
            "group_menu": repeat(items.str.contains("단체|세트|패키지|뷔페|코스").to_numpy()),
            "option_menu": repeat(items.str.contains("추가|대여|옵션|포장|일회용").to_numpy()),
            "drink_menu": repeat(items.str.contains("커피|라떼|에이드|차|맥주|하이볼|콜라").to_numpy()),
        })
    return pd.DataFrame(features)


def tabular_training(batch, blocks=FULL):
    target = batch.target.ravel()
    observed = np.isfinite(target)
    return tabular_features(batch, blocks).loc[observed], target[observed]
