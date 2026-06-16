"""Mock QPS / request throughput with a textbook service-crash anomaly.

10 days × 1-minute samples. Daily cycle: ~200 QPS at night, peaks ~1500
QPS at 10:30 / 15:00 business peaks, weekend factor 0.6.

Injected anomaly: Day 7 11:00 +30 min — a service crash where QPS collapses
to single digits. This is a LOW-side anomaly: a traditional upper-only
threshold is blind to it; a dynamic lower band catches it immediately.
"""

from __future__ import annotations

import csv
import datetime as dt
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "data" / "qps.csv"
START = dt.datetime(2026, 4, 1, 0, 0)
DAYS = 10
STEP_MIN = 1
N = DAYS * 24 * 60
RNG = np.random.default_rng(7)


def daily_baseline(hour: float) -> float:
    morning = 900 * math.exp(-((hour - 10.5) ** 2) / (2 * 1.8 ** 2))
    afternoon = 800 * math.exp(-((hour - 15.0) ** 2) / (2 * 2.0 ** 2))
    lunch_dip = -150 * math.exp(-((hour - 12.5) ** 2) / (2 * 0.6 ** 2))
    return 200.0 + max(0.0, morning + afternoon + lunch_dip)


def weekly_factor(weekday: int) -> float:
    return 0.6 if weekday >= 5 else 1.0


def main() -> None:
    ts = [START + dt.timedelta(minutes=i) for i in range(N)]
    values = np.zeros(N, dtype=np.float64)
    ar = 0.0
    for i, t in enumerate(ts):
        hour = t.hour + t.minute / 60.0
        base = daily_baseline(hour) * weekly_factor(t.weekday())
        ar = 0.7 * ar + RNG.normal(0.0, 10.0)
        values[i] = base + ar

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

    # 2026-04-07 11:00 +30m — sudden service crash (ramp=1 = effectively instant)
    # code 索引 6 = 第 7 个日历日（data 起点是 2026-04-01 00:00 = day index 0）
    s = (6 * 24 + 11) * 60
    blend(s, s + 30, ramp_in=1, ramp_out=1,
          target_fn=lambda k, v: 8 + RNG.normal(0, 2.0),
          kind="service_crash")

    values = np.clip(values, 0.0, 5000.0)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "qps", "is_anomaly", "anomaly_type"])
        for t, v, lbl, kd in zip(ts, values, labels, kinds):
            w.writerow([t.isoformat(timespec="minutes"), round(float(v), 1), int(lbl), kd])
    print(f"Wrote {N} rows -> {OUT}; crash samples: {int(labels.sum())}")


if __name__ == "__main__":
    main()
