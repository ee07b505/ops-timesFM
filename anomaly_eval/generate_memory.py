"""Mock memory utilisation (%) with a textbook slow-leak anomaly.

10 days × 1-minute samples. Baseline sits ~40% with a mild daily cycle.
Starting Day 3, a linear leak adds 0.4 %/hour to the value, growing from
40% at Day 3 to ~80% by Day 10. No sudden spikes — the whole point is the
static threshold (e.g., 85%) only fires in the final hours, while the
dynamic baseline can catch the drift days earlier.
"""

from __future__ import annotations

import csv
import datetime as dt
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "data" / "memory.csv"
START = dt.datetime(2026, 4, 1, 0, 0)
DAYS = 10
STEP_MIN = 1
N = DAYS * 24 * 60
RNG = np.random.default_rng(2024)

LEAK_START_DAY = 7        # 泄漏从 2026-04-08 00:00 开始（code 索引 7 = 第 8 个日历日，与 viz origin 对齐）
LEAK_RATE_PER_HOUR = 0.7  # %/hour —— 72 小时 horizon 内从 40% 爬到 ~90%


def daily_cycle(hour: float) -> float:
    # Business-hour bulges — amplitude ~±9% so the learned dynamic band has
    # meaningful width instead of looking razor-thin next to a 50pp climb.
    morning = 8.0 * math.exp(-((hour - 10.5) ** 2) / (2 * 2.2 ** 2))
    afternoon = 7.0 * math.exp(-((hour - 15.0) ** 2) / (2 * 2.4 ** 2))
    lunch_dip = -2.5 * math.exp(-((hour - 12.5) ** 2) / (2 * 0.7 ** 2))
    return max(-4.0, morning + afternoon + lunch_dip - 4.5)


def weekly_factor(weekday: int) -> float:
    return 0.75 if weekday >= 5 else 1.0


def main() -> None:
    ts = [START + dt.timedelta(minutes=i) for i in range(N)]
    values = np.zeros(N, dtype=np.float64)
    ar = 0.0
    leak_start_min = LEAK_START_DAY * 24 * 60
    leak_rate_per_min = LEAK_RATE_PER_HOUR / 60.0

    for i, t in enumerate(ts):
        hour = t.hour + t.minute / 60.0
        base = 40.0 + daily_cycle(hour) * weekly_factor(t.weekday())
        ar = 0.82 * ar + RNG.normal(0.0, 2.8)
        leak_add = max(0, i - leak_start_min) * leak_rate_per_min
        values[i] = base + ar + leak_add

    values = np.clip(values, 0.0, 100.0)

    labels = np.zeros(N, dtype=np.int8)
    kinds: list[str] = [""] * N
    for i in range(leak_start_min, N):
        labels[i] = 1
        kinds[i] = "memory_leak"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "memory_pct", "is_anomaly", "anomaly_type"])
        for t, v, lbl, kd in zip(ts, values, labels, kinds):
            w.writerow([t.isoformat(timespec="minutes"), round(float(v), 3), int(lbl), kd])
    print(f"Wrote {N} rows -> {OUT}; leak samples: {int(labels.sum())}")


if __name__ == "__main__":
    main()
