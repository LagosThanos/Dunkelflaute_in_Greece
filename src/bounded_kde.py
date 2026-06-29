"""
bounded_kde.py : reflection-method boundary-corrected Gaussian KDE with a
hard lower bound. This is the marginal the scenario generator uses, and its CDF / inverse-CDF
are exactly what the copula PIT will consume (u = F_kde(x);
x = F_kde^{-1}(u)). It is ESTIMATED, not selected -- no AIC is run on it.

Method
  Reflect the sample about the lower bound L and sum the kernel over the data
  and its reflection, so the density is boundary-bias-corrected and carries
  NO mass below L:
      f(x) = 1/(n h) * sum_i [ K((x - X_i)/h) + K((x - (2L - X_i))/h) ],  x >= L
      f(x) = 0,                                                            x <  L
  with K the standard normal kernel. A fine grid on [L, U] gives a numerical
  PDF; cumulative-trapezoid + renormalisation gives a monotone CDF; linear
  interpolation of (CDF -> grid) gives the inverse-CDF / sampler.

Bandwidth: Silverman's rule of thumb by default; any positive
override is accepted. Silverman can over-smooth multimodal data, so callers
should check peak capture (the whole point of using a KDE here is to retain
the near-floor / diurnal duration peak the smooth parametric laws erase).

Reconstruction: a KDE is determined by (data, lower, bandwidth). Rather than
serialise a large grid, persist {lower, bandwidth, grid_n, upper_pad_bw} to
JSON and rebuild via `BoundedKDE(data, lower, bandwidth=...)` after re-loading
the catalogue through catalogue_io -- so Phase 3 gets the identical F / F^{-1}.

Part of the fitting stage, which begins from the calibrated-CF
event catalogue (DIEM calibration upstream is proprietary and excluded; see
DATA_PROVENANCE.md). The ``sample`` method (rng-driven inverse-CDF draws) is used
only for diagnostic sim-moments, never for a fitted parameter.

Python 3.9 compatible.

CITATION
--------
TODO: add the paper reference here once published.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def silverman_bandwidth(data: np.ndarray) -> float:
    """Silverman's rule: h = 0.9 * min(sd, IQR/1.349) * n^(-1/5)."""
    data = np.asarray(data, dtype=float)
    n = data.size
    sd = float(np.std(data, ddof=1))
    q75, q25 = np.percentile(data, [75, 25])
    iqr = float(q75 - q25)
    spread = min(sd, iqr / 1.349) if iqr > 0 else sd
    if spread <= 0:
        raise ValueError("degenerate data: zero spread, cannot set bandwidth.")
    return float(0.9 * spread * n ** (-1.0 / 5.0))


class BoundedKDE:
    """Reflection-corrected Gaussian KDE on [lower, inf), with numerical
    CDF / inverse-CDF / sampler."""

    def __init__(self, data, lower: float, bandwidth: Optional[float] = None,
                 grid_n: int = 4001, upper_pad_bw: float = 8.0):
        data = np.asarray(data, dtype=float)
        if data.ndim != 1 or data.size < 2:
            raise ValueError("data must be a 1-D array with >= 2 points.")
        self.lower = float(lower)
        below = data[data < self.lower]
        if below.size:
            raise ValueError(
                f"{below.size} data point(s) below the lower bound "
                f"{self.lower}; refusing (would violate the hard bound).")
        self.data = data
        self.n = int(data.size)
        self.bandwidth = (float(bandwidth) if bandwidth is not None
                          else silverman_bandwidth(data))
        if self.bandwidth <= 0:
            raise ValueError(f"bandwidth must be > 0, got {self.bandwidth}.")
        self.grid_n = int(grid_n)
        self.upper_pad_bw = float(upper_pad_bw)
        self.upper = float(data.max() + self.upper_pad_bw * self.bandwidth)

        self.grid = np.linspace(self.lower, self.upper, self.grid_n)
        raw_pdf = self._reflected_pdf(self.grid)
        cdf = np.concatenate([[0.0], np.cumsum(
            0.5 * (raw_pdf[1:] + raw_pdf[:-1]) * np.diff(self.grid))])
        self.grid_mass = float(cdf[-1])          # ~1; <1 => grid truncates tail
        if not np.isfinite(self.grid_mass) or self.grid_mass <= 0:
            raise RuntimeError("KDE produced non-positive total mass.")
        self.pdf_grid = raw_pdf / self.grid_mass
        self.cdf_grid = cdf / cdf[-1]
        # enforce strict monotonicity for stable inversion
        self.cdf_grid = np.maximum.accumulate(self.cdf_grid)

    # -- core estimator -------------------------------------------------
    def _reflected_pdf(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)[:, None]
        Xi = self.data[None, :]
        h = self.bandwidth
        L = self.lower
        c = 1.0 / np.sqrt(2.0 * np.pi)
        k1 = np.exp(-0.5 * ((x - Xi) / h) ** 2)
        k2 = np.exp(-0.5 * ((x - (2.0 * L - Xi)) / h) ** 2)
        return c * (k1 + k2).sum(axis=1) / (self.n * h)

    # -- public surface (mirrors a frozen scipy dist) -------------------
    def pdf(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        out = np.interp(x, self.grid, self.pdf_grid, left=0.0, right=0.0)
        return np.where(x < self.lower, 0.0, out)

    def cdf(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        out = np.interp(x, self.grid, self.cdf_grid, left=0.0, right=1.0)
        return np.where(x < self.lower, 0.0, out)

    def ppf(self, u) -> np.ndarray:
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        return np.interp(u, self.cdf_grid, self.grid)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.ppf(rng.random(n))

    # -- diagnostics ----------------------------------------------------
    def mode(self) -> float:
        """Grid location of the density maximum (the captured peak)."""
        return float(self.grid[int(np.argmax(self.pdf_grid))])

    def roundtrip_error(self, probs=None) -> float:
        """max |ppf(cdf(x)) - x| over interior test points."""
        if probs is None:
            probs = np.linspace(0.01, 0.99, 99)
        x = self.ppf(probs)
        return float(np.max(np.abs(self.ppf(self.cdf(x)) - x)))

    def boundary_mass_below(self) -> float:
        """Probability mass assigned below the hard bound (must be 0)."""
        return float(self.cdf(self.lower - 1e-9))

    def grid_spec(self) -> dict:
        return {"lower": self.lower, "upper": self.upper,
                "grid_n": self.grid_n, "upper_pad_bw": self.upper_pad_bw,
                "bandwidth": self.bandwidth, "grid_mass_pre_norm": self.grid_mass}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    d = np.concatenate([rng.gamma(3, 10, 400) + 48, rng.gamma(8, 12, 200) + 48])
    k = BoundedKDE(d, lower=48.0)
    print(f"n={k.n} h={k.bandwidth:.3f} mode={k.mode():.1f} "
          f"mass<L={k.boundary_mass_below():.2e} "
          f"rt_err={k.roundtrip_error():.2e} grid_mass={k.grid_mass:.5f}")
    s = k.sample(100000, rng)
    print(f"sample min={s.min():.2f} (>=48? {s.min() >= 48}) "
          f"mean={s.mean():.1f} vs data {d.mean():.1f}")
