"""Common CPU/GPU training for direct multi-horizon PyTorch models."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from forecast.features import observed_mean


def tensors(batch):
    history = batch.history
    observed = np.isfinite(history)
    # Returning a residual against the same-weekday mean makes scales easier to learn.
    weeks = history.reshape(len(history), -1, batch.dates.shape[1])
    baseline = np.log1p(observed_mean(weeks, axis=1)).astype(np.float32)
    log_history = np.log1p(np.nan_to_num(history, nan=0.0)).astype(np.float32)
    inputs = np.stack([log_history, observed.astype(np.float32)], axis=-1)
    return torch.from_numpy(inputs), torch.from_numpy(baseline)


def fit_network(network_type, train, *, epochs, batch_size=256, seed=42):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = network_type().to(device)
    x, baseline = tensors(train)
    label_mask = np.isfinite(train.target)
    y = torch.from_numpy(np.log1p(np.nan_to_num(train.target, nan=0.0)))
    loader = DataLoader(
        TensorDataset(x, baseline, y, torch.from_numpy(label_mask)),
        batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    objective = nn.SmoothL1Loss(reduction="none")
    model.train()
    for _ in range(epochs):
        for inputs, level, target, mask in loader:
            optimizer.zero_grad()
            prediction = model(inputs.to(device)) + level.to(device)
            residual = objective(prediction, target.to(device))
            mask = mask.to(device)
            loss = (residual * mask).sum() / mask.sum().clamp_min(1)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

    upper = float(np.log1p(np.nanmax(train.target)) + 1)

    def predict(batch):
        x, level = tensors(batch)
        loader = DataLoader(TensorDataset(x, level), batch_size=batch_size)
        model.eval()
        with torch.inference_mode():
            forecasts = [
                torch.expm1((model(inputs.to(device)) + scale.to(device)).clamp(0, upper)).cpu().numpy()
                for inputs, scale in loader
            ]
        return np.concatenate(forecasts)

    return predict
