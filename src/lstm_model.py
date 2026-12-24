"""Compact recurrent forecast of standardized log returns, refit per origin."""

import numpy as np


def create_sequences(data: np.ndarray, seq_length: int = 60):
    values = np.asarray(data, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 1 or not 1 <= seq_length < len(values):
        raise ValueError("Expected an (n, 1) series longer than the lookback")
    windows = np.lib.stride_tricks.sliding_window_view(values[:, 0], seq_length + 1)
    return windows[:, :-1, None].copy(), windows[:, -1].copy()


def build_lstm_model(input_shape, units=16):
    import torch.nn as nn

    class ReturnModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.LSTM(input_shape[-1], units, batch_first=True)
            self.head = nn.Linear(units, 1)

        def forward(self, x):
            values, _ = self.encoder(x)
            return self.head(values[:, -1]).squeeze(-1)

    return ReturnModel()


def predict(prices, horizon, epochs=8, lookback=20, seed=42):
    import torch

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    if min(horizon, epochs, lookback) < 1:
        raise ValueError("Positive horizon, epoch count and lookback required")
    values = np.asarray(prices, dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Expected finite, positive closes")
    returns = np.diff(np.log(values))
    if len(returns) <= lookback:
        raise ValueError("Insufficient training history")
    mu = returns.mean()
    sigma = returns.std()
    if sigma < 1e-12:
        return values[-1] * np.exp(np.arange(1, horizon + 1) * mu)
    z = ((returns - mu) / sigma).astype(np.float32)[:, None]
    windows, targets = create_sequences(z, lookback)
    x, y = torch.from_numpy(windows), torch.from_numpy(targets)
    model = build_lstm_model((lookback, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    for _ in range(epochs):
        for xb, yb in zip(x.split(64), y.split(64)):
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    preds = []
    with torch.no_grad():
        context = torch.from_numpy(z[-lookback:]).unsqueeze(0)
        for _ in range(horizon):
            nxt = model(context)
            preds.append(nxt.item() * sigma + mu)
            context = torch.cat([context[:, 1:], nxt.reshape(1, 1, 1)], dim=1)
    return values[-1] * np.exp(np.cumsum(preds))
