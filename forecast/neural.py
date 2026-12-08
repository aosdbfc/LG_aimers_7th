"""Common CPU/GPU training for direct multi-horizon PyTorch models."""

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from forecast.features import FIXED_HOLIDAYS, observed_mean

CALENDAR_CHANNELS = 6


def tensors(batch):
    history = batch.history
    observed = np.isfinite(history)
    # Returning a residual against the same-weekday mean makes scales easier to learn.
    weeks = history.reshape(len(history), -1, batch.dates.shape[1])
    baseline = np.log1p(observed_mean(weeks, axis=1)).astype(np.float32)
    log_history = np.log1p(np.nan_to_num(history, nan=0.0)).astype(np.float32)
    inputs = np.stack([log_history, observed.astype(np.float32)], axis=-1)
    return torch.from_numpy(inputs), torch.from_numpy(baseline)


def calendar_tensors(batch):
    """Return calendar information available at the forecast origin."""
    horizon_dates = np.asarray(batch.dates, dtype="datetime64[D]")
    lookback = batch.history.shape[1]
    offsets = np.arange(lookback, 0, -1, dtype="timedelta64[D]")
    history_dates = horizon_dates[:, :1] - offsets
    dates = np.concatenate([history_dates, horizon_dates], axis=1)
    calendar = pd.DatetimeIndex(dates.ravel())
    weekday = calendar.dayofweek.to_numpy()
    weekly = weekday * (2 * np.pi / 7)
    annual = calendar.dayofyear.to_numpy() * (2 * np.pi / 365.25)
    solar_day = calendar.month.to_numpy() * 100 + calendar.day.to_numpy()
    channels = np.column_stack(
        [
            np.sin(weekly),
            np.cos(weekly),
            weekday >= 5,
            np.sin(annual),
            np.cos(annual),
            np.isin(solar_day, list(FIXED_HOLIDAYS)),
        ]
    ).astype(np.float32)
    channels = channels.reshape(*dates.shape, CALENDAR_CHANNELS)
    return torch.from_numpy(channels[:, :lookback]), torch.from_numpy(channels[:, lookback:])


def network_inputs(batch, with_calendar):
    history, baseline = tensors(batch)
    inputs = (history, *calendar_tensors(batch)) if with_calendar else (history,)
    return inputs, baseline


def fit_network(network_type, train, *, epochs, batch_size=256, seed=42, with_calendar=False):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = network_type().to(device)
    features, baseline = network_inputs(train, with_calendar)
    label_mask = np.isfinite(train.target)
    y = torch.from_numpy(np.log1p(np.nan_to_num(train.target, nan=0.0)))
    loader = DataLoader(
        TensorDataset(*features, baseline, y, torch.from_numpy(label_mask)),
        batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    objective = nn.SmoothL1Loss(reduction="none")
    model.train()
    for _ in range(epochs):
        for *inputs, level, target, mask in loader:
            optimizer.zero_grad()
            prediction = model(*(value.to(device) for value in inputs)) + level.to(device)
            residual = objective(prediction, target.to(device))
            mask = mask.to(device)
            loss = (residual * mask).sum() / mask.sum().clamp_min(1)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

    upper = float(np.log1p(np.nanmax(train.target)) + 1)

    def predict(batch):
        features, level = network_inputs(batch, with_calendar)
        loader = DataLoader(TensorDataset(*features, level), batch_size=batch_size)
        model.eval()
        with torch.inference_mode():
            forecasts = []
            for *inputs, scale in loader:
                prediction = model(*(value.to(device) for value in inputs)) + scale.to(device)
                forecasts.append(torch.expm1(prediction.clamp(0, upper)).cpu().numpy())
        return np.concatenate(forecasts)

    return predict
