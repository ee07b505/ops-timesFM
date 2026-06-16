"""Generate a realistic-looking mock CPU-utilisation time series.

Simulates what an eBPF agent might collect at 1-minute granularity over 10 days:
  * daily cycle  (low at night, peaks mid-morning and afternoon, lunch dip)
  * weekly cycle (weekends at ~55% of weekday load)
  * AR(1) noise
  * 4 injected anomalies, each with a ramp-in / plateau / ramp-out so the
    transition is continuous (critical for showing "dynamic threshold fires
    BEFORE the static one" on the viz).

Output columns: timestamp, cpu_pct, is_anomaly, anomaly_type
"""

from __future__ import annotations

import csv
import datetime as dt
import math
from pathlib import Path

import numpy as np

OUT_PATH = Path(__file__).parent / "data" / "cpu.csv"
START = dt.datetime(2026, 4, 1, 0, 0)
DAYS = 10
STEP_MIN = 1
N = DAYS * 24 * 60 // STEP_MIN

RNG = np.random.default_rng(42)


def daily_baseline(hour: float) -> float:
    morning = 45 * math.exp(-((hour - 10.5) ** 2) / (2 * 1.8 ** 2))
    afternoon = 40 * math.exp(-((hour - 15.0) ** 2) / (2 * 2.0 ** 2))
    lunch_dip = -10 * math.exp(-((hour - 12.5) ** 2) / (2 * 0.6 ** 2))
    return 18 + max(0.0, morning + afternoon + lunch_dip)


def weekly_factor(weekday: int) -> float:
    return 0.55 if weekday >= 5 else 1.0


def generate() -> list[dict]:
    timestamps = [START + dt.timedelta(minutes=i * STEP_MIN) for i in range(N)]
    values = np.zeros(N, dtype=np.float64)
    ar = 0.0
    for i, ts in enumerate(timestamps):
        hour = ts.hour + ts.minute / 60.0
        base = daily_baseline(hour)
        wf = weekly_factor(ts.weekday())
        ar = 0.88 * ar + RNG.normal(0.0, 2.5)
        values[i] = 18 + (base - 18) * wf + ar

    labels = np.zeros(N, dtype=np.int8)
    kinds: list[str] = [""] * N

    def blend(s: int, e: int, ramp_in: int, ramp_out: int, target_fn, kind: str) -> None:
        """Blend between natural baseline and target_fn output using a trapezoidal weight.

        0 → ramp_in : w linearly 0 → 1       (anomaly phase-in)
        ramp_in → end - ramp_out : w = 1     (plateau)
        end - ramp_out → end : w linearly 1 → 0  (phase-out back to baseline)
        """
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

    # 1. Day 3 14:30 (+30m) — runaway process with 10-min ramp / 10-min plateau / 10-min decay
    s = (3 * 24 + 14) * 60 + 30
    blend(s, s + 30, ramp_in=10, ramp_out=10,
          target_fn=lambda k, v: 93 + RNG.normal(0, 1.0),
          kind="spike_runaway")

    # 2. Day 5 22:00 (+4h) — slow climb to a stuck-at-82% plateau
    s = (5 * 24 + 22) * 60
    blend(s, s + 240, ramp_in=15, ramp_out=15,
          target_fn=lambda k, v: 82 + 3 * math.sin(k / 30.0) + RNG.normal(0, 1.5),
          kind="sustained_high_night")

    # 3. Day 7 11:00 (+30m) — crash: effectively instant (ramp=1m) so we showcase
    #    the asymmetric case (static upper never fires, dynamic lower does)
    s = (7 * 24 + 11) * 60
    blend(s, s + 30, ramp_in=1, ramp_out=1,
          target_fn=lambda k, v: 5 + RNG.normal(0, 0.8),
          kind="crash_dip")

    # 4. Day 8 03:00 (+1h) — gradual climb to off-hours activity (~60%)
    s = (8 * 24 + 3) * 60
    blend(s, s + 60, ramp_in=10, ramp_out=10,
          target_fn=lambda k, v: 60 + RNG.normal(0, 2.0),
          kind="off_hours_activity")

    values = np.clip(values, 0.0, 100.0)
    return [
        {"timestamp": ts.isoformat(timespec="minutes"),
         "cpu_pct": round(float(v), 3),
         "is_anomaly": int(lbl),
         "anomaly_type": kd}
        for ts, v, lbl, kd in zip(timestamps, values, labels, kinds)
    ]


def main() -> None:
    rows = generate()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    labelled = sum(1 for r in rows if r["is_anomaly"])
    print(f"Wrote {len(rows)} rows -> {OUT_PATH}")
    print(f"Labelled anomaly samples: {labelled} ({labelled / len(rows) * 100:.2f}%)")


if __name__ == "__main__":
    main()
