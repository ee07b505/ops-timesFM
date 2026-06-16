"""Build data.json feeding the monitoring-dashboard viz.

Two metrics (CPU% and transaction P95 ms), three granularities each (1m / 5m / 15m).
Per panel:
  * context + horizon time series
  * TimesFM continuous quantile forecast (mean, Q10, Q90)
  * rule-based alerts computed against the band, each enriched with:
      - severity  (warning / critical)
      - reason    (numeric characterisation)
      - probable_cause  (mapped from injected anomaly_type if present, else generic)
  * static threshold line (for on-chart comparison against "death by fixed rule")
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch

import timesfm

ROOT = Path(__file__).parent.parent
OUT = Path(__file__).parent / "data.json"
CPU_CSV = ROOT / "anomaly_eval" / "data" / "cpu.csv"
LAT_CSV = ROOT / "anomaly_eval" / "data" / "latency.csv"
MEM_CSV = ROOT / "anomaly_eval" / "data" / "memory.csv"
QPS_CSV = ROOT / "anomaly_eval" / "data" / "qps.csv"

CAUSE_HINT = {
    "spike_runaway":         "容量·失控进程（疑似 OOM 或死循环占核）",
    "sustained_high_night":  "容量·夜间卡死循环（应静默时段反而高负载）",
    "crash_dip":             "容量·服务崩溃（业务时段利用率骤降）",
    "off_hours_activity":    "容量·非计划凌晨活动（疑似定时任务/入侵）",
    "db_slowdown":           "性能·DB 慢查询或锁等待",
    "slow_gc_loop":          "性能·JVM/GC 持续停顿",
    "service_crash_no_traffic": "性能·服务无响应（请求链路断）",
    "off_hours_slow":        "性能·凌晨异常流量导致排队",
    "memory_leak":           "容量·内存泄漏（缓慢爬升）—— 疑似进程未释放堆对象，建议 jmap / heap dump 分析",
    "service_crash":         "性能·服务崩溃（请求量骤降）—— 核对心跳 / systemd 状态；确认后端进程存活与端口监听",
}

# Per-panel configuration. Each entry describes one card on the viz page.
PANELS = [
    {"key": "cpu",     "label": "CPU 利用率",
     "subtitle": "容量维度 · capacity",
     "csv": CPU_CSV, "col": "cpu_pct", "unit": "%",
     "rule": "1min", "ctx_len": 1440, "horizon": 60,
     "origin": "2026-04-04T14:15:00",
     "static_upper": 80.0, "static_lower": 5.0, "min_delta": 0.5},
    {"key": "latency", "label": "交易耗时 P95",
     "subtitle": "性能维度 · performance",
     "csv": LAT_CSV, "col": "latency_p95_ms", "unit": " ms",
     "rule": "1min", "ctx_len": 1440, "horizon": 60,
     "origin": "2026-04-04T14:15:00",
     "static_upper": 300.0, "static_lower": 10.0, "min_delta": 10.0},
    {"key": "memory",  "label": "内存使用率",
     "subtitle": "容量维度 · 内存泄漏（缓慢爬升）",
     "csv": MEM_CSV, "col": "memory_pct", "unit": "%",
     "rule": "1h", "ctx_len": 168, "horizon": 72,
     "origin": "2026-04-08T00:00:00",
     "static_upper": 85.0, "static_lower": 2.0, "min_delta": 1.5},
    {"key": "qps",     "label": "QPS (请求量)",
     "subtitle": "性能维度 · 服务崩溃（低位失能）",
     "csv": QPS_CSV, "col": "qps", "unit": "",
     "rule": "1min", "ctx_len": 1440, "horizon": 60,
     "origin": "2026-04-07T10:30:00",
     # 传统只设上限阈值（QPS > 3000 告警），无下限——正好演示"低位失能完全漏报"
     "static_upper": 3000.0, "static_lower": 0.0, "min_delta": 120.0,
     # 服务崩溃持续 30 分钟，每 10 分钟再报一次"仍在异常"
     "repeat_every_k": 10},
]


def _format_unit(v: float, unit: str) -> str:
    return f"{v:.1f}{unit}"


def _times_iso(arr: Iterable) -> list[str]:
    return [pd.Timestamp(t).isoformat() for t in arr]


def _round_list(a: np.ndarray, n: int = 3) -> list[float]:
    return [float(round(x, n)) for x in a.tolist()]


def aggregate(df: pd.DataFrame, metric_col: str, rule: str) -> pd.DataFrame:
    agg = df.set_index("timestamp").resample(rule).agg({
        metric_col: "mean",
        "is_anomaly": "max",
    }).dropna().reset_index()
    # Keep first-observed anomaly_type per bucket (best-effort label propagation).
    type_col = df.set_index("timestamp")["anomaly_type"].resample(rule).agg(
        lambda s: next((x for x in s if x), "")
    )
    agg["anomaly_type"] = type_col.values[: len(agg)]
    return agg


def compute_alerts(
    times: np.ndarray,
    truth: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    labels: np.ndarray,
    kinds: np.ndarray,
    unit: str,
    consecutive_k: int = 2,
    min_delta: float = 0.0,
    repeat_every_k: int | None = None,
) -> list[dict]:
    """Return list of alert dicts.

    - onset alert fires at the K-th consecutive OOB sample
    - if repeat_every_k is set, additional "still anomalous" alerts fire every
      repeat_every_k samples while the streak continues (models real OPs
      systems that escalate on sustained outages)
    - violations with |delta| < min_delta are treated as boundary noise and
      do NOT count toward the streak.
    """
    alerts: list[dict] = []
    streak = 0
    for i in range(len(truth)):
        delta_high = truth[i] - hi[i]
        delta_low = lo[i] - truth[i]
        oob_high = delta_high > min_delta
        oob_low = delta_low > min_delta
        oob = oob_high or oob_low
        streak = streak + 1 if oob else 0
        fire = streak == consecutive_k
        if (not fire) and repeat_every_k and streak > consecutive_k \
           and (streak - consecutive_k) % repeat_every_k == 0:
            fire = True
        if not fire:
            continue
        is_repeat = streak > consecutive_k
        if oob_high:
            delta = truth[i] - hi[i]
            direction = "超过上限"
        else:
            delta = lo[i] - truth[i]
            direction = "跌破下限"
        severity = "critical" if delta > (hi[i] - lo[i]) else "warning"
        kind = kinds[i] or kinds[max(0, i - 1)]
        cause = CAUSE_HINT.get(kind, "未标注（可能是真实异常或噪声）")
        prefix = f"持续告警（已 {streak} 点 OOB）·" if is_repeat else ""
        alerts.append({
            "t": pd.Timestamp(str(times[i])).isoformat(),
            "observed": round(float(truth[i]), 2),
            "band_lo": round(float(lo[i]), 2),
            "band_hi": round(float(hi[i]), 2),
            "delta": round(float(delta), 2),
            "direction": direction,
            "severity": severity,
            "probable_cause": (prefix + cause).lstrip("·").strip(),
            "reason": f"{direction} {_format_unit(float(abs(delta)), unit)}（观测 {_format_unit(float(truth[i]), unit)}，预期 [{_format_unit(float(lo[i]), unit)}, {_format_unit(float(hi[i]), unit)}]）",
            "labelled_type": kind,
            "is_repeat": is_repeat,
        })
    return alerts


def first_crossing(times: np.ndarray, values: np.ndarray, oob_fn, consecutive_k: int = 2) -> str | None:
    """Return ISO timestamp at which oob_fn(value) is True for consecutive_k samples."""
    streak = 0
    for i in range(len(values)):
        streak = streak + 1 if oob_fn(values[i]) else 0
        if streak == consecutive_k:
            return pd.Timestamp(str(times[i])).isoformat()
    return None


def run_one_panel(
    model,
    df: pd.DataFrame,
    metric_col: str,
    origin_iso: str,
    ctx_len: int,
    horizon: int,
    safety_margin: float,
) -> dict:
    origin = pd.Timestamp(origin_iso)
    pos = int((df["timestamp"] == origin).idxmax())
    ctx = df.iloc[pos - ctx_len: pos]
    hz = df.iloc[pos: pos + horizon]
    ctx_arr = ctx[metric_col].to_numpy(dtype=np.float32)

    _, q = model.forecast(horizon=horizon, inputs=[ctx_arr])
    q = np.asarray(q[0], dtype=np.float32)
    mean = q[:, 0]
    lo = np.maximum(q[:, 1] - safety_margin, 0.0)
    hi = q[:, 9] + safety_margin

    return {
        "origin_iso": origin_iso,
        "context_len": ctx_len,
        "horizon": horizon,
        "context_times": _times_iso(ctx["timestamp"].to_numpy()),
        "context_values": _round_list(ctx[metric_col].to_numpy()),
        "horizon_times": _times_iso(hz["timestamp"].to_numpy()),
        "truth": _round_list(hz[metric_col].to_numpy()),
        "pred_mean": _round_list(mean),
        "band_lo": _round_list(lo),
        "band_hi": _round_list(hi),
        "labels": hz["is_anomaly"].astype(int).tolist(),
        "kinds": hz["anomaly_type"].fillna("").tolist(),
    }


def build_model(ctx_len: int, horizon: int):
    torch.set_float32_matmul_precision("high")
    m = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        "google/timesfm-2.5-200m-pytorch"
    )
    m.compile(
        timesfm.ForecastConfig(
            max_context=ctx_len,
            max_horizon=horizon,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=True,
            fix_quantile_crossing=True,
        )
    )
    return m


def main() -> None:
    metrics: dict = {}
    model_cache: dict[tuple[int, int], object] = {}

    for cfg in PANELS:
        key = cfg["key"]
        print(f"\n== {key}  rule={cfg['rule']}  ctx={cfg['ctx_len']} hz={cfg['horizon']}  origin={cfg['origin']} ==")
        df = pd.read_csv(cfg["csv"])
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        rs = aggregate(df, cfg["col"], cfg["rule"])
        print(f"  resampled: {len(rs)} rows")

        cache_key = (cfg["ctx_len"], cfg["horizon"])
        if cache_key not in model_cache:
            t0 = time.time()
            model_cache[cache_key] = build_model(cfg["ctx_len"], cfg["horizon"])
            print(f"  model compiled in {time.time() - t0:.1f}s  (cache key={cache_key})")
        m = model_cache[cache_key]

        panel = run_one_panel(m, rs, cfg["col"], cfg["origin"],
                              cfg["ctx_len"], cfg["horizon"], safety_margin=0.0)

        times = np.array(panel["horizon_times"])
        truth = np.array(panel["truth"])
        panel["alerts"] = compute_alerts(
            times, truth,
            np.array(panel["band_lo"]), np.array(panel["band_hi"]),
            np.array(panel["labels"]), np.array(panel["kinds"]),
            cfg["unit"].strip() or "",
            min_delta=cfg["min_delta"],
            repeat_every_k=cfg.get("repeat_every_k"),
        )
        # Static-threshold geometric first-crossing (no debounce).
        panel["static_upper_hit_t"] = first_crossing(
            times, truth, lambda v, u=cfg["static_upper"]: v > u, 1)
        panel["static_lower_hit_t"] = first_crossing(
            times, truth, lambda v, l=cfg["static_lower"]: v < l, 1)
        dyn = panel["alerts"][0] if panel["alerts"] else None
        panel["dynamic_hit_t"] = dyn["t"] if dyn else None
        if dyn:
            relevant = (panel["static_upper_hit_t"] if "超过" in dyn["direction"]
                        else panel["static_lower_hit_t"])
            panel["static_hit_t"] = relevant
            if relevant:
                gap = (pd.Timestamp(relevant) - pd.Timestamp(dyn["t"])).total_seconds() / 60.0
                panel["early_warning_minutes"] = int(round(gap))
            else:
                panel["early_warning_minutes"] = None
        else:
            panel["static_hit_t"] = None
            panel["early_warning_minutes"] = None

        panel["granularity_label"] = cfg["rule"]
        panel["rule"] = cfg["rule"]

        metrics[key] = {
            "label": cfg["label"],
            "subtitle": cfg["subtitle"],
            "unit": cfg["unit"],
            "static_upper": cfg["static_upper"],
            "static_lower": cfg["static_lower"],
            "granularities": {"m1": panel},
        }
        print(f"  alerts={len(panel['alerts'])}  dynamic_hit={panel['dynamic_hit_t']}  "
              f"static_hit={panel['static_hit_t']}  early_warn={panel['early_warning_minutes']}")

    payload = {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "default_granularity": "m1",
        "granularities": [{"id": "m1", "label": "1 分钟"}],
        "metrics": metrics,
        "panel_order": [p["key"] for p in PANELS],
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                   encoding="utf-8")
    print(f"\nWrote {OUT}  ({OUT.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
