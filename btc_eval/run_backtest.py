"""Rolling-window backtest of TimesFM 2.5 on BTC/USDT 1h close prices."""

from __future__ import annotations

import csv
import datetime as dt
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import timesfm

from metrics import compute_all

ROOT = Path(__file__).parent.parent
DATA_CSV = Path(__file__).parent / "data" / "btcusdt_1h.csv"
RESULTS_DIR = ROOT / "results"
CONTEXT_LEN = 512
HORIZON = 24
STEP = 24


def load_close() -> pd.DataFrame:
    df = pd.read_csv(DATA_CSV)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df["close"] = df["close"].astype(float)
    return df[["open_time", "close"]]


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")

    print("Loading model TimesFM_2p5_200M_torch ...")
    t0 = time.time()
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        "google/timesfm-2.5-200m-pytorch"
    )
    model.compile(
        timesfm.ForecastConfig(
            max_context=CONTEXT_LEN,
            max_horizon=HORIZON,
            normalize_inputs=True,
            use_continuous_quantile_head=False,
            force_flip_invariance=True,
            infer_is_positive=True,
            fix_quantile_crossing=False,
        )
    )
    print(f"  model ready in {time.time() - t0:.1f}s")

    df = load_close()
    close = df["close"].to_numpy(dtype=np.float32)
    times = df["open_time"].to_numpy()
    print(f"Loaded {len(close)} bars, {times[0]} -> {times[-1]}")

    origins = list(range(CONTEXT_LEN, len(close) - HORIZON, STEP))
    print(f"Running {len(origins)} rolling windows (context={CONTEXT_LEN}, horizon={HORIZON}, step={STEP})")

    preds = np.zeros((len(origins), HORIZON), dtype=np.float32)
    truths = np.zeros((len(origins), HORIZON), dtype=np.float32)
    last_obs = np.zeros(len(origins), dtype=np.float32)

    t_start = time.time()
    for i, o in enumerate(origins):
        ctx = close[o - CONTEXT_LEN : o]
        truth = close[o : o + HORIZON]
        point, _ = model.forecast(horizon=HORIZON, inputs=[ctx.astype(np.float32)])
        preds[i] = np.asarray(point[0], dtype=np.float32)[:HORIZON]
        truths[i] = truth
        last_obs[i] = ctx[-1]
        if (i + 1) % 10 == 0 or i == len(origins) - 1:
            elapsed = time.time() - t_start
            eta = elapsed / (i + 1) * (len(origins) - i - 1)
            print(f"  window {i + 1}/{len(origins)} elapsed={elapsed:.0f}s eta={eta:.0f}s")

    metrics = compute_all(last_obs, truths, preds)
    metrics["n_windows"] = len(origins)
    metrics["horizon"] = HORIZON
    metrics["context_len"] = CONTEXT_LEN
    metrics["step"] = STEP
    metrics["data_start"] = str(pd.Timestamp(times[0]))
    metrics["data_end"] = str(pd.Timestamp(times[-1]))
    metrics["run_at"] = dt.datetime.now().isoformat(timespec="seconds")
    print("\nSummary:")
    print(json.dumps(metrics, indent=2, default=str))
    (RESULTS_DIR / "summary.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

    with (RESULTS_DIR / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["window_idx", "origin_time", "step_ahead", "last_obs", "truth", "pred"])
        for i, o in enumerate(origins):
            for h in range(HORIZON):
                w.writerow([i, pd.Timestamp(times[o]), h + 1, last_obs[i], truths[i, h], preds[i, h]])

    mid = len(origins) // 2
    o = origins[mid]
    ctx_times = times[o - 48 : o]
    fut_times = times[o : o + HORIZON]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(ctx_times, close[o - 48 : o], label="recent context", color="#888")
    ax.plot(fut_times, truths[mid], label="truth", color="#1f77b4", linewidth=2)
    ax.plot(fut_times, preds[mid], label="TimesFM forecast", color="#d62728", linestyle="--", linewidth=2)
    ax.set_title(f"BTC/USDT 1h — Window {mid}  (origin={pd.Timestamp(times[o])})")
    ax.set_ylabel("Price (USDT)")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "plot.png", dpi=120)
    print(f"\nWrote {RESULTS_DIR / 'plot.png'}")


if __name__ == "__main__":
    sys.exit(main())
