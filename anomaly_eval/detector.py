"""Dynamic-threshold anomaly detector built on TimesFM quantile forecasts.

Pipeline for a single evaluation tick:
  1. Take the most recent CONTEXT minutes.
  2. Ask TimesFM for the next HORIZON minutes, using the continuous quantile
     head. Output shape: (horizon, 10) = [mean, Q10, Q20, ..., Q90].
  3. Choose a lower / upper quantile as the "normal range" (default P10–P90).
     Optionally widen the band with a fixed safety margin to absorb sensor jitter.
  4. For every incoming actual value, mark it OOB if outside the band.
  5. Debounce: only raise an alert after K consecutive OOB samples.
"""

from __future__ import annotations

import dataclasses
import numpy as np


@dataclasses.dataclass
class BandConfig:
    lower_q: float = 0.10          # Q10
    upper_q: float = 0.90          # Q90
    safety_margin_pct: float = 3.0 # widen band by +/- 3 percentage points
    consecutive_k: int = 2         # require K consecutive OOB samples


QUANTILE_INDEX = {                  # TimesFM 2.5 output: [mean, Q10..Q90]
    0.10: 1, 0.20: 2, 0.30: 3, 0.40: 4, 0.50: 5,
    0.60: 6, 0.70: 7, 0.80: 8, 0.90: 9,
}


def extract_band(
    quantile_forecast: np.ndarray,  # (horizon, 10)
    cfg: BandConfig,
) -> tuple[np.ndarray, np.ndarray]:
    lo_idx = QUANTILE_INDEX[cfg.lower_q]
    hi_idx = QUANTILE_INDEX[cfg.upper_q]
    lo = quantile_forecast[:, lo_idx] - cfg.safety_margin_pct
    hi = quantile_forecast[:, hi_idx] + cfg.safety_margin_pct
    return lo, hi


def evaluate_stream(
    actual: np.ndarray,  # (horizon,) observations for the same horizon
    lower: np.ndarray,   # (horizon,) band lower
    upper: np.ndarray,   # (horizon,) band upper
    cfg: BandConfig,
    initial_streak: int = 0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (oob_mask, alert_mask, final_streak).

    oob_mask[i]    : True if actual[i] is outside the band
    alert_mask[i]  : True when streak first reaches cfg.consecutive_k
    final_streak   : streak value at end (carry across batches)
    """
    oob = (actual < lower) | (actual > upper)
    alerts = np.zeros_like(oob)
    streak = initial_streak
    for i, o in enumerate(oob):
        streak = streak + 1 if o else 0
        if streak == cfg.consecutive_k:
            alerts[i] = True
    return oob, alerts, streak
