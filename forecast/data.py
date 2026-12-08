"""Read daily sales, create 28→7 windows and match the submission template."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATE = "영업일자"
KEY = "영업장명_메뉴명"
QTY = "매출수량"
LOOKBACK = 28
HORIZON = 7


@dataclass
class ForecastBatch:
    history: np.ndarray
    dates: np.ndarray
    keys: np.ndarray
    target: np.ndarray | None = None

    @property
    def venues(self):
        return pd.Index(self.keys).str.split("_", n=1).str[0].to_numpy()


def read_sales(path):
    sales = pd.read_csv(path, usecols=[DATE, KEY, QTY], encoding="utf-8-sig")
    sales[DATE] = pd.to_datetime(sales[DATE], format="%Y-%m-%d")
    sales[QTY] = pd.to_numeric(sales[QTY], errors="raise")
    if sales.empty or sales[[DATE, KEY]].isna().any().any():
        raise ValueError(f"Missing sales records, dates, or menu keys in {path}.")
    if sales.duplicated([DATE, KEY]).any():
        raise ValueError(f"Duplicate date/menu rows in {path}.")
    return sales


def daily_panel(sales):
    return sales.pivot(index=DATE, columns=KEY, values=QTY).sort_index().asfreq("D")


def load_training_panel(data_dir):
    return daily_panel(read_sales(Path(data_dir) / "train" / "train.csv"))


def make_windows(panel, origins, with_target=True):
    origins = np.asarray(origins, dtype=int)
    if origins.size == 0 or origins.min() < LOOKBACK - 1:
        raise ValueError(f"At least {LOOKBACK} days of history are required for every origin.")
    if origins.max() + (HORIZON if with_target else 0) >= len(panel):
        raise ValueError("Forecast origins extend beyond the available panel.")
    quantities = panel.to_numpy(dtype=np.float32)
    # Returns and corrections remain visible in EDA. Model inputs represent nonnegative demand.
    quantities = np.maximum(quantities, 0.0)
    history_index = origins[:, None] - np.arange(LOOKBACK - 1, -1, -1)
    history = quantities[history_index].transpose(0, 2, 1).reshape(-1, LOOKBACK)
    dates = panel.index.to_numpy(dtype="datetime64[D]")
    offsets = np.arange(1, HORIZON + 1)
    future_dates = np.repeat(
        dates[origins, None] + offsets.astype("timedelta64[D]"), panel.shape[1], axis=0
    )
    keys = np.tile(panel.columns.to_numpy(dtype=str), len(origins))

    target = None
    if with_target:
        target_index = origins[:, None] + offsets
        target = quantities[target_index].transpose(0, 2, 1).reshape(-1, HORIZON)
    return ForecastBatch(history, future_dates, keys, target)


def training_windows(panel, stride=4):
    origins = np.arange(LOOKBACK - 1, len(panel) - HORIZON, stride)
    return make_windows(panel, origins)


def backtest_windows(panel, weeks=4, stride=4):
    """Fit once before the first holdout week, then predict each week from its own history."""
    first_origin = len(panel) - 1 - weeks * HORIZON
    train = training_windows(panel.iloc[:first_origin + 1], stride=stride)
    origins = first_origin + np.arange(weeks) * HORIZON
    valid = make_windows(panel, origins)
    return train, valid, panel.index[first_origin]


def submit(data_dir, predict, output_path):
    data_dir = Path(data_dir)
    template = pd.read_csv(data_dir / "sample_submission.csv", encoding="utf-8-sig")
    if template[DATE].duplicated().any() or template.columns.duplicated().any():
        raise ValueError("Submission dates and menu columns must be unique.")
    blocks = template[DATE].str.extract(r"^(TEST_\d{2})\+([1-7])일$")
    if blocks.isna().any().any():
        raise ValueError("Expected template dates such as TEST_00+1일.")

    frames = []
    for name in blocks[0].drop_duplicates():
        test = daily_panel(read_sales(data_dir / "test" / f"{name}.csv"))
        if len(test) != LOOKBACK:
            raise ValueError(f"{name} must contain a {LOOKBACK}-day forecast window.")
        batch = make_windows(test, [len(test) - 1], with_target=False)
        prediction = np.asarray(predict(batch))
        if prediction.shape != (len(batch.keys), HORIZON) or not np.isfinite(prediction).all():
            raise ValueError(f"Expected one finite {HORIZON}-day forecast per menu in {name}.")
        frames.append(pd.DataFrame(
            np.maximum(prediction.T, 0),
            index=[f"{name}+{day}일" for day in range(1, HORIZON + 1)],
            columns=batch.keys,
        ))

    ordered = pd.concat(frames).reindex(index=template[DATE], columns=template.columns[1:])
    if len(ordered) != len(pd.concat(frames)) or ordered.isna().any().any():
        raise ValueError("Test menu keys or horizon labels do not match sample_submission.csv.")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered.to_csv(path, index_label=DATE, encoding="utf-8-sig", float_format="%.6f")
    return path
