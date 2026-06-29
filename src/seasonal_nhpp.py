"""
seasonal_nhpp.py : fitted seasonal non-homogeneous Poisson arrival process.

  fourier  log-linear truncated Fourier, H harmonics, exp link (positivity
           guaranteed; summer intensity -> ~0 without going negative):
             lambda(tau) = exp(b0 + sum_{k=1..H} a_k cos(2pi k tau)
                                            + b_k sin(2pi k tau))
  monthly  piecewise-constant calendar-month rates

tau in [0,1) is the leap-safe fractional position within an event's own
calendar year. Intensity units: events/year. The fitted intensity is
renormalised so its integral over one year equals the empirical mean rate
(events / full-record-span).

`start_time` in the catalogue is tz-aware UTC; arrivals are a seasonal
(day-of-year) process, so NO DST/local-time handling is needed, everything
stays in UTC.

Part of the public deterministic-fits stage (calibrated-CF catalogue; DIEM
calibration upstream is proprietary and excluded, see DATA_PROVENANCE.md).

Python 3.9 compatible.

CITATION
--------
TODO: add the paper reference here once published.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

_MONTH_LEN = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31],
                      dtype=float)
_MONTH_EDGE = np.concatenate([[0.0], np.cumsum(_MONTH_LEN) / 365.0])  # 13 pts


def year_fraction(ts) -> np.ndarray:
    """Leap-safe fractional position within each event's own calendar year."""
    ts = pd.DatetimeIndex(ts)
    yr = ts.year.to_numpy()
    y0 = pd.to_datetime([f"{y}-01-01" for y in yr], utc=True)
    y1 = pd.to_datetime([f"{y + 1}-01-01" for y in yr], utc=True)
    num = (ts.tz_convert("UTC") - y0).total_seconds()
    den = (y1 - y0).total_seconds()
    return num / den


def _fourier_raw(tau: np.ndarray, p: dict) -> np.ndarray:
    coef = np.asarray(p["coef"], dtype=float)        # [b0, a1, b1, a2, b2, ...]
    H = (coef.size - 1) // 2
    a = 2.0 * np.pi * np.asarray(tau, dtype=float)
    s = np.full(np.shape(a), coef[0], dtype=float)
    for k in range(1, H + 1):
        s = s + coef[2 * k - 1] * np.cos(k * a) + coef[2 * k] * np.sin(k * a)
    return np.exp(s)


def _monthly_raw(tau: np.ndarray, p: dict) -> np.ndarray:
    rates = np.asarray(p["month_rates"], dtype=float)
    idx = np.clip(np.searchsorted(_MONTH_EDGE, tau, side="right") - 1, 0, 11)
    return rates[idx]


_SHAPES = {"fourier": _fourier_raw, "monthly": _monthly_raw}


class ArrivalProcess:
    """Fitted seasonal NHPP reconstructed from an arrivals params dict."""

    _GRID = np.linspace(0.0, 1.0, 4001)

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.tau_frac = float(cfg.get("tau_frac", cfg.get("theta", float("nan"))))
        self.annual_mean = float(cfg["annual_mean_rate"])
        it = cfg["intensity"]
        self.form = it["form"]
        if self.form not in _SHAPES:
            raise ValueError(f"Unknown intensity form: {self.form}")
        self._p = it["params"]
        self._shape = _SHAPES[self.form]
        raw = self._shape(self._GRID, self._p)
        self._raw_integral = float(np.trapezoid(raw, self._GRID))
        if not np.isfinite(self._raw_integral) or self._raw_integral <= 0:
            raise ValueError(f"intensity '{self.form}' has non-positive "
                             f"integral {self._raw_integral}.")
        self._norm = self.annual_mean / self._raw_integral

        od = cfg.get("overdispersion", {"model": "poisson"})
        self.model = od.get("model", "poisson")

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "ArrivalProcess":
        with open(path) as fh:
            blob = json.load(fh)
        # accept either a full params file or the operative sub-block
        cfg = blob.get("operative_nhpp", blob)
        return cls(cfg)

    def intensity(self, tau) -> np.ndarray:
        tau = np.mod(np.asarray(tau, dtype=float), 1.0)
        return self._shape(tau, self._p) * self._norm

    def annual_integral(self) -> float:
        return float(np.trapezoid(self.intensity(self._GRID), self._GRID))

    def describe(self) -> str:
        return (f"ArrivalProcess(tau={self.tau_frac:g}, form={self.form}, "
                f"annual_mean={self.annual_mean:.4f}, "
                f"int={self.annual_integral():.4f}, model={self.model})")
