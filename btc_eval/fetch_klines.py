"""Download BTC/USDT 1h klines from Binance public API.

Fetches ~6 months of data (rolling window ending now) and saves to CSV.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import requests

SYMBOL = "BTCUSDT"
INTERVAL = "1h"
LIMIT = 1000
MONTHS_BACK = 6
ENDPOINT = "https://api.binance.com/api/v3/klines"
OUT_PATH = Path(__file__).parent / "data" / "btcusdt_1h.csv"


def fetch_batch(start_ms: int, end_ms: int) -> list[list]:
    params = {
        "symbol": SYMBOL,
        "interval": INTERVAL,
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": LIMIT,
    }
    r = requests.get(ENDPOINT, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def fetch_all() -> list[list]:
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - MONTHS_BACK * 30 * 24 * 3600 * 1000
    all_rows: list[list] = []
    cursor = start_ms
    while cursor < now_ms:
        batch = fetch_batch(cursor, now_ms)
        if not batch:
            break
        all_rows.extend(batch)
        last_open = batch[-1][0]
        next_cursor = last_open + 3600 * 1000
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        print(f"  fetched {len(all_rows)} bars, cursor={cursor}")
        if len(batch) < LIMIT:
            break
        time.sleep(0.2)
    return all_rows


def dedupe_sorted(rows: list[list]) -> list[list]:
    seen: dict[int, list] = {}
    for r in rows:
        seen[r[0]] = r
    return [seen[k] for k in sorted(seen)]


def save_csv(rows: list[list], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["open_time", "open", "high", "low", "close", "volume", "close_time"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], r[3], r[4], r[5], r[6]])


def main() -> None:
    print(f"Fetching {SYMBOL} {INTERVAL} for last {MONTHS_BACK} months...")
    rows = fetch_all()
    rows = dedupe_sorted(rows)
    save_csv(rows, OUT_PATH)
    print(f"Saved {len(rows)} bars to {OUT_PATH}")
    if rows:
        import datetime as dt
        t0 = dt.datetime.fromtimestamp(rows[0][0] / 1000)
        t1 = dt.datetime.fromtimestamp(rows[-1][0] / 1000)
        print(f"  range: {t0} -> {t1}")


if __name__ == "__main__":
    main()
