"""Mock transaction P95 latency (ms), temporally aligned with CPU mock.

Same 10 days × 1-minute grid. Daily cycle follows CPU (busy = higher latency),
with ramp-in / plateau / ramp-out anomalies matching each CPU anomaly:
  * Day 3 14:30 +30m — DB slowdown (10m ramp to ~400ms, 10m plateau, 10m decay)
  * Day 5 22:00 +4h  — slow GC loop (15m ramp to ~245ms, plateau, 15m decay)
  * Day 7 11:00 +30m — service crash: latency instantly ≈5 ms (no requests = no time)
  * Day 8 03:00 +1h  — off-hours activity (10m ramp to ~185ms, plateau, 10m decay)
"""

from __future__ import annotations

import csv
import datetime as dt
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "data" / "latency.csv"
START = dt.datetime(2026, 4, 1, 0, 0)
DAYS = 10
STEP_MIN = 1
N = DAYS * 24 * 60 // STEP_MIN

RNG = np.random.default_rng(1337)


def daily_latency(hour: float) -> float:
    morning = 60 * math.exp(-((hour - 10.5) ** 2) / (2 * 2.0 ** 2))
    afternoon = 55 * math.exp(-((hour - 15.0) ** 2) / (2 * 2.3 ** 2))
    lunch_dip = -15 * math.exp(-((hour - 12.5) ** 2) / (2 * 0.7 ** 2))
    return 55 + max(0.0, morning + afternoon + lunch_dip)


def weekly_factor(weekday: int) -> float:
    return 0.65 if weekday >= 5 else 1.0


def main() -> None:
    ts = [START + dt.timedelta(minutes=i * STEP_MIN) for i in range(N)]
    values = np.zeros(N, dtype=np.float64)
    ar = 0.0
    for i, t in enumerate(ts):
        hour = t.hour + t.minute / 60.0
        base = daily_latency(hour)
        wf = weekly_factor(t.weekday())
        ar = 0.9 * ar + RNG.normal(0.0, 4.0)
        values[i] = 55 + (base - 55) * wf + ar

    labels = np.zeros(N, dtype=np.int8)
    kinds: list[str] = [""] * N

    def blend(s: int, e: int, ramp_in: int, ramp_out: int, target_fn, kind: str) -> None:
        total = e - s
        plateau_end = total - ramp_out
        for j in range(s, e):
            k = j - s
            if k < ramp_in:
                w = k / max(1, ramp_in)
            elif k < plateau_end:
                w = 1.0
            else:
                w = max(0.0, (total - k) / max(1, ramp_out))
            target = target_fn(k, values[j])
            values[j] = values[j] * (1 - w) + target * w
            labels[j] = 1
            kinds[j] = kind

    s = (3 * 24 + 14) * 60 + 30
    blend(s, s + 30, 10, 10, lambda k, v: 400 + RNG.normal(0, 18), "db_slowdown")

    s = (5 * 24 + 22) * 60
    blend(s, s + 240, 15, 15,
          lambda k, v: 245 + 18 * math.sin(k / 28.0) + RNG.normal(0, 9),
          "slow_gc_loop")

    s = (7 * 24 + 11) * 60
    blend(s, s + 30, 1, 1, lambda k, v: 4 + RNG.normal(0, 1.3),
          "service_crash_no_traffic")

    s = (8 * 24 + 3) * 60
    blend(s, s + 60, 10, 10, lambda k, v: 185 + RNG.normal(0, 8),
          "off_hours_slow")

    values = np.clip(values, 0.0, 1000.0)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "latency_p95_ms", "is_anomaly", "anomaly_type"])
        for t, v, lbl, kd in zip(ts, values, labels, kinds):
            w.writerow([t.isoformat(timespec="minutes"), round(float(v), 3), int(lbl), kd])
    print(f"Wrote {N} rows -> {OUT}; anomaly samples: {int(labels.sum())}")


if __name__ == "__main__":
    main()
