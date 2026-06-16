"""Stream the 10-day mock CPU series through the TimesFM dynamic-threshold detector."""

from __future__ import annotations

import csv
import datetime as dt
import json
import time
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import timesfm

from detector import BandConfig, evaluate_stream, extract_band

ROOT = Path(__file__).parent
DATA_CSV = ROOT / "data" / "cpu.csv"
RESULTS_DIR = ROOT / "results"

CONTEXT_LEN = 1440    # 24 h history
HORIZON = 60          # predict 60 min ahead
REFORECAST_EVERY = 60 # re-forecast every 60 min (exactly matches horizon -> no gaps)


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_CSV)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")

    df = load_data()
    values = df["cpu_pct"].to_numpy(dtype=np.float32)
    timestamps = df["timestamp"].to_numpy()
    truth_labels = df["is_anomaly"].to_numpy()
    n = len(values)
    print(f"Loaded {n} samples, {timestamps[0]} -> {timestamps[-1]}")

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
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=True,
            fix_quantile_crossing=True,
        )
    )
    print(f"  model ready in {time.time() - t0:.1f}s")

    cfg = BandConfig(lower_q=0.10, upper_q=0.90, safety_margin_pct=3.0, consecutive_k=2)

    lower_full = np.full(n, np.nan, dtype=np.float32)
    upper_full = np.full(n, np.nan, dtype=np.float32)
    mean_full = np.full(n, np.nan, dtype=np.float32)
    oob_full = np.zeros(n, dtype=bool)
    alert_full = np.zeros(n, dtype=bool)

    origins = list(range(CONTEXT_LEN, n - HORIZON + 1, REFORECAST_EVERY))
    print(f"Running {len(origins)} rolling forecasts (context={CONTEXT_LEN}, horizon={HORIZON}, step={REFORECAST_EVERY})")

    streak = 0
    t_start = time.time()
    for i, o in enumerate(origins):
        ctx = values[o - CONTEXT_LEN : o]
        _, q = model.forecast(horizon=HORIZON, inputs=[ctx])
        q = np.asarray(q[0], dtype=np.float32)  # (horizon, 10)
        lo, hi = extract_band(q, cfg)
        actual = values[o : o + HORIZON]
        oob, alerts, streak = evaluate_stream(actual, lo, hi, cfg, initial_streak=streak)
        lower_full[o : o + HORIZON] = lo
        upper_full[o : o + HORIZON] = hi
        mean_full[o : o + HORIZON] = q[:, 0]
        oob_full[o : o + HORIZON] = oob
        alert_full[o : o + HORIZON] = alerts
        if (i + 1) % 20 == 0 or i == len(origins) - 1:
            elapsed = time.time() - t_start
            eta = elapsed / (i + 1) * (len(origins) - i - 1)
            print(f"  tick {i + 1}/{len(origins)} elapsed={elapsed:.0f}s eta={eta:.0f}s")

    alert_idx = np.flatnonzero(alert_full)
    print(f"\nAlerts raised: {len(alert_idx)}")

    with (RESULTS_DIR / "alerts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "timestamp", "observed", "band_lower", "band_upper", "mean_forecast", "labelled_anomaly_type"])
        for i in alert_idx:
            ts = pd.Timestamp(timestamps[i])
            kind = df.loc[i, "anomaly_type"] if truth_labels[i] else ""
            w.writerow([int(i), ts.isoformat(), values[i], lower_full[i], upper_full[i], mean_full[i], kind])

    # Recall/precision against labelled ground truth (only where we produced forecasts)
    valid = ~np.isnan(lower_full)
    tp = int(np.sum(alert_full & (truth_labels == 1) & valid))
    fp = int(np.sum(alert_full & (truth_labels == 0) & valid))
    fn_label = int(np.sum((truth_labels == 1) & ~alert_full & valid))
    recall = tp / (tp + fn_label) if (tp + fn_label) else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")

    per_type: dict[str, dict[str, int]] = {}
    for idx_val in np.flatnonzero(truth_labels == 1):
        if not valid[idx_val]:
            continue
        kind = df.loc[idx_val, "anomaly_type"]
        d = per_type.setdefault(kind, {"samples": 0, "alerted_samples": 0})
        d["samples"] += 1
        if alert_full[idx_val]:
            d["alerted_samples"] += 1
    for d in per_type.values():
        d["recall"] = round(d["alerted_samples"] / d["samples"], 3) if d["samples"] else None

    summary = {
        "context_len": CONTEXT_LEN,
        "horizon": HORIZON,
        "reforecast_every": REFORECAST_EVERY,
        "band": {"lower_q": cfg.lower_q, "upper_q": cfg.upper_q,
                 "safety_margin_pct": cfg.safety_margin_pct,
                 "consecutive_k": cfg.consecutive_k},
        "alerts_total": int(np.sum(alert_full)),
        "oob_total": int(np.sum(oob_full)),
        "labelled_anomaly_samples": int(np.sum(truth_labels)),
        "tp_samples": tp,
        "fp_samples": fp,
        "fn_samples": fn_label,
        "sample_recall": round(recall, 3) if recall == recall else None,
        "sample_precision": round(precision, 3) if precision == precision else None,
        "per_anomaly_type": per_type,
        "run_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    print("\nSummary:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ---- Visualisation ----
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.fill_between(timestamps, lower_full, upper_full, color="#2ca02c", alpha=0.18, label="Predicted normal band (P10-P90 +/-3)")
    ax.plot(timestamps, values, color="#1f77b4", linewidth=0.7, label="Actual CPU %")
    ax.plot(timestamps, mean_full, color="#2ca02c", linewidth=0.9, linestyle="--", alpha=0.7, label="Forecast mean")
    # Labelled ground-truth anomaly regions (faint red band)
    in_anom = False
    start = 0
    for i, lbl in enumerate(truth_labels):
        if lbl and not in_anom:
            in_anom, start = True, i
        elif not lbl and in_anom:
            ax.axvspan(timestamps[start], timestamps[i], color="#d62728", alpha=0.12)
            in_anom = False
    if in_anom:
        ax.axvspan(timestamps[start], timestamps[-1], color="#d62728", alpha=0.12)
    # Raised alerts
    if len(alert_idx):
        ax.scatter(timestamps[alert_idx], values[alert_idx], color="#d62728", marker="x", s=30, label="Alert")
    ax.set_title("TimesFM dynamic-threshold anomaly detection on mock CPU %")
    ax.set_ylabel("CPU utilisation (%)")
    ax.legend(loc="upper left", fontsize=9)
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "timeline.png", dpi=130)
    print(f"Wrote {RESULTS_DIR / 'timeline.png'}")


if __name__ == "__main__":
    main()
