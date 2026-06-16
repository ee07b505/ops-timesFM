"""Forecast accuracy metrics for BTC/USDT backtest."""

from __future__ import annotations

import numpy as np


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(y - yhat)))


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def mape(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(y - yhat) / np.abs(y)) * 100.0)


def directional_accuracy(last_obs: np.ndarray, y: np.ndarray, yhat: np.ndarray) -> float:
    """Fraction of horizon steps where predicted direction matches actual.

    last_obs: (n_windows,) last observed price per window
    y, yhat:  (n_windows, horizon)
    """
    last_obs = last_obs[:, None]
    true_sign = np.sign(y - last_obs)
    pred_sign = np.sign(yhat - last_obs)
    hit = (true_sign == pred_sign) & (true_sign != 0)
    total = np.count_nonzero(true_sign != 0)
    if total == 0:
        return float("nan")
    return float(np.count_nonzero(hit) / total)


def compute_all(last_obs: np.ndarray, y: np.ndarray, yhat: np.ndarray) -> dict:
    y_flat = y.reshape(-1)
    yhat_flat = yhat.reshape(-1)
    return {
        "mae_usd": mae(y_flat, yhat_flat),
        "rmse_usd": rmse(y_flat, yhat_flat),
        "mape_pct": mape(y_flat, yhat_flat),
        "directional_accuracy": directional_accuracy(last_obs, y, yhat),
    }
