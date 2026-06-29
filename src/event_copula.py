"""
event_copula.py : bivariate 1-parameter copulas for the (duration,
exceedance) dependence.

Self-contained implementations (no copula library dependency) of the six
candidate families, each with: log-density (for MLE), closed-form Kendall's
tau, exact upper/lower tail-dependence coefficients, and a sampler driven by
an explicit numpy Generator. Hand-rolled because statsmodels 0.14 lacks Joe
and survival/rotated copulas; the four families statsmodels does provide are
cross-validated against these.

Families
  gaussian          rho in (-1, 1)        lambda_U = lambda_L = 0
  frank             theta != 0            lambda_U = lambda_L = 0
  clayton           theta > 0             lambda_L = 2^(-1/theta), U = 0
  gumbel            theta >= 1            lambda_U = 2 - 2^(1/theta), L = 0
  joe               theta >= 1            lambda_U = 2 - 2^(1/theta), L = 0
  survival_clayton  theta > 0  (Clayton rotated 180 deg)
                                          lambda_U = 2^(-1/theta), L = 0

Numerical conventions: pseudo-observations are clipped to [EPS, 1-EPS] before
any log/quantile evaluation. MLE is 1-D bounded optimisation of the mean
log-density; a failed/again non-finite optimisation raises (no silent
fallback). Samplers: Gaussian by Cholesky; Clayton/Gumbel by the
Marshall-Olkin frailty algorithm (gamma / positive-stable); Joe by vectorised
bisection of the conditional CDF; survival_clayton by 180-deg reflection of
Clayton.

Part of the public deterministic-fits stage (calibrated-CF catalogue; DIEM
calibration upstream is proprietary and excluded, see DATA_PROVENANCE.md). The
copula MLE (``minimize_scalar`` / ``L-BFGS-B``) is deterministic; the samplers
here drive (a) the Gaussian-null upper-tail test that justifies copula selection
and (b) the cross-checks in validate_copulas.

Python 3.9 compatible.

CITATION
--------
TODO: add the paper reference here once published.
"""
from __future__ import annotations

from typing import Tuple, Union

import numpy as np
from scipy import optimize, stats
from scipy.special import gammaln, spence  # Frank tau via dilog; t-cop dens

EPS = 1e-10
ArrayLike = Union[float, np.ndarray]


def _clip01(a: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(a, dtype=float), EPS, 1.0 - EPS)


def _debye1(x: float) -> float:
    """First Debye function D1(x) = (1/x) * int_0^x t/(e^t-1) dt."""
    # D1(x) = -x/4 + ... ; use the dilogarithm identity:
    # int_0^x t/(e^t-1) dt = x*ln(1-e^{-x}) - Li2(e^{-x}) + pi^2/6
    # scipy.special.spence(z) = Li2(1 - z)  ->  Li2(y) = spence(1 - y)
    if x == 0.0:
        return 1.0
    ex = np.exp(-abs(x))
    li2 = spence(1.0 - ex)  # Li2(e^{-|x|})
    integ = abs(x) * np.log(1.0 - ex) - li2 + np.pi ** 2 / 6.0
    d1 = integ / abs(x)
    return float(d1)


# ---------------------------------------------------------------------------
# Copula family registry
# ---------------------------------------------------------------------------

class Copula:
    name = "base"
    n_param = 1

    def __init__(self, param: float):
        self.param = float(param)
        self._validate(self.param)

    def params_list(self) -> list:
        return [self.param]

    # -- per-family hooks (override) ------------------------------------
    @staticmethod
    def _validate(p: float) -> None: ...
    @staticmethod
    def bounds() -> Tuple[float, float]: ...
    def logpdf(self, u: np.ndarray, v: np.ndarray) -> np.ndarray: ...
    def cdf(self, u: np.ndarray, v: np.ndarray) -> np.ndarray: ...
    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray: ...
    def kendall_tau(self) -> float: ...
    def lambda_upper(self) -> float: ...
    def lambda_lower(self) -> float: ...

    # -- shared ---------------------------------------------------------
    def loglik(self, u: np.ndarray, v: np.ndarray) -> float:
        ll = np.sum(self.logpdf(_clip01(u), _clip01(v)))
        if not np.isfinite(ll):
            raise RuntimeError(
                f"{self.name}: non-finite log-likelihood at param={self.param}")
        return float(ll)

    @classmethod
    def fit(cls, u: np.ndarray, v: np.ndarray) -> "Copula":
        u, v = _clip01(u), _clip01(v)
        lo, hi = cls.bounds()

        def neg_ll(p):
            try:
                val = -np.sum(cls(p).logpdf(u, v))
            except Exception:  # noqa: BLE001
                return 1e18
            return val if np.isfinite(val) else 1e18

        res = optimize.minimize_scalar(
            neg_ll, bounds=(lo, hi), method="bounded",
            options={"xatol": 1e-8})
        if not res.success or not np.isfinite(res.fun):
            raise RuntimeError(
                f"{cls.name}: MLE failed (success={res.success}, "
                f"fun={res.fun}). No silent fallback.")
        obj = cls(float(res.x))
        # guard against optimiser parking on a bound (degenerate fit)
        if abs(res.x - lo) < 1e-6 or abs(res.x - hi) < 1e-6:
            raise RuntimeError(
                f"{cls.name}: MLE hit the parameter bound ({res.x:.6g} in "
                f"[{lo},{hi}]); fit is degenerate, refusing to report it.")
        return obj


# ---- Gaussian -------------------------------------------------------------

class Gaussian(Copula):
    name = "gaussian"

    @staticmethod
    def _validate(p):
        if not (-0.999 < p < 0.999):
            raise ValueError(f"gaussian rho out of range: {p}")

    @staticmethod
    def bounds():
        return (-0.999, 0.999)

    def logpdf(self, u, v):
        r = self.param
        x = stats.norm.ppf(u)
        y = stats.norm.ppf(v)
        d = 1.0 - r * r
        return (-0.5 * np.log(d)
                - (r * r * (x * x + y * y) - 2.0 * r * x * y) / (2.0 * d))

    def cdf(self, u, v):
        u, v = _clip01(u), _clip01(v)
        r = self.param
        x = stats.norm.ppf(u)
        y = stats.norm.ppf(v)
        mvn = stats.multivariate_normal(mean=[0.0, 0.0],
                                        cov=[[1.0, r], [r, 1.0]])
        return mvn.cdf(np.column_stack([np.ravel(x), np.ravel(y)])
                       ).reshape(np.shape(x))

    def sample(self, n, rng):
        r = self.param
        z1 = rng.standard_normal(n)
        z2 = rng.standard_normal(n)
        x = z1
        y = r * z1 + np.sqrt(1.0 - r * r) * z2
        return np.column_stack([stats.norm.cdf(x), stats.norm.cdf(y)])

    def kendall_tau(self):
        return 2.0 / np.pi * np.arcsin(self.param)

    def lambda_upper(self):
        return 0.0

    def lambda_lower(self):
        return 0.0


# ---- Frank ----------------------------------------------------------------

class Frank(Copula):
    name = "frank"

    @staticmethod
    def _validate(p):
        if p == 0.0:
            raise ValueError("frank theta must be != 0")

    @staticmethod
    def bounds():
        return (-40.0, 40.0)

    def logpdf(self, u, v):
        t = self.param
        em = np.expm1(-t)               # e^{-t} - 1  ( = -(1-e^{-t}) )
        # c = theta (1-e^{-t}) e^{-t(u+v)} / [ (1-e^{-t})
        #     - (1-e^{-tu})(1-e^{-tv}) ]^2
        # with 1-e^{-t} = -em, (1-e^{-tu})(1-e^{-tv}) = expm1(-tu)expm1(-tv)
        a = np.expm1(-t * u)
        b = np.expm1(-t * v)
        num = t * (-em) * np.exp(-t * (u + v))
        den = (-em - a * b) ** 2
        return np.log(num) - np.log(den)

    def cdf(self, u, v):
        u, v = _clip01(u), _clip01(v)
        t = self.param
        em = np.expm1(-t)
        return -1.0 / t * np.log1p(
            np.expm1(-t * u) * np.expm1(-t * v) / em)

    def sample(self, n, rng):
        t = self.param
        u = rng.random(n)
        w = rng.random(n)
        em = np.exp(-t)
        # Frank conditional inversion (closed form)
        eu = np.exp(-t * u)
        v = -1.0 / t * np.log(
            1.0 + w * (1.0 - em) / (w * (eu - 1.0) - eu))
        return np.column_stack([u, _clip01(v)])

    def kendall_tau(self):
        t = self.param
        return 1.0 - 4.0 / t * (1.0 - _debye1(t))

    def lambda_upper(self):
        return 0.0

    def lambda_lower(self):
        return 0.0


# ---- Clayton --------------------------------------------------------------

class Clayton(Copula):
    name = "clayton"

    @staticmethod
    def _validate(p):
        if p <= 0.0:
            raise ValueError(f"clayton theta must be > 0: {p}")

    @staticmethod
    def bounds():
        return (1e-4, 50.0)

    def logpdf(self, u, v):
        t = self.param
        s = u ** (-t) + v ** (-t) - 1.0
        return (np.log1p(t)
                - (t + 1.0) * (np.log(u) + np.log(v))
                - (2.0 + 1.0 / t) * np.log(s))

    def cdf(self, u, v):
        u, v = _clip01(u), _clip01(v)
        t = self.param
        s = u ** (-t) + v ** (-t) - 1.0
        return s ** (-1.0 / t)

    def sample(self, n, rng):
        t = self.param
        g = rng.gamma(shape=1.0 / t, scale=1.0, size=n)
        e1 = rng.exponential(1.0, n)
        e2 = rng.exponential(1.0, n)
        u = (1.0 + e1 / g) ** (-1.0 / t)
        v = (1.0 + e2 / g) ** (-1.0 / t)
        return np.column_stack([_clip01(u), _clip01(v)])

    def kendall_tau(self):
        return self.param / (self.param + 2.0)

    def lambda_upper(self):
        return 0.0

    def lambda_lower(self):
        return 2.0 ** (-1.0 / self.param)


# ---- Survival Clayton (Clayton rotated 180 deg) ---------------------------

class SurvivalClayton(Clayton):
    name = "survival_clayton"

    def logpdf(self, u, v):
        return Clayton.logpdf(self, 1.0 - u, 1.0 - v)

    def cdf(self, u, v):
        u, v = _clip01(u), _clip01(v)
        return u + v - 1.0 + Clayton.cdf(self, 1.0 - u, 1.0 - v)

    def sample(self, n, rng):
        s = Clayton.sample(self, n, rng)
        return _clip01(1.0 - s)

    def lambda_upper(self):
        return 2.0 ** (-1.0 / self.param)

    def lambda_lower(self):
        return 0.0
    # kendall_tau identical to Clayton (rotation preserves |tau|)


# ---- Gumbel ---------------------------------------------------------------

class Gumbel(Copula):
    name = "gumbel"

    @staticmethod
    def _validate(p):
        if p < 1.0:
            raise ValueError(f"gumbel theta must be >= 1: {p}")

    @staticmethod
    def bounds():
        return (1.0, 30.0)

    def logpdf(self, u, v):
        t = self.param
        a = -np.log(u)
        b = -np.log(v)
        w = a ** t + b ** t
        wt = w ** (1.0 / t)
        logC = -wt
        # c = C (a b)^{t-1} (uv)^{-1} w^{1/t-2} (A + t - 1), A = w^{1/t}
        return (logC
                + (t - 1.0) * (np.log(a) + np.log(b))
                - (np.log(u) + np.log(v))
                + (1.0 / t - 2.0) * np.log(w)
                + np.log(wt + t - 1.0))

    def cdf(self, u, v):
        u, v = _clip01(u), _clip01(v)
        t = self.param
        a = -np.log(u)
        b = -np.log(v)
        return np.exp(-(a ** t + b ** t) ** (1.0 / t))

    def sample(self, n, rng):
        t = self.param
        alpha = 1.0 / t
        # positive-stable frailty S with Laplace transform exp(-s^alpha)
        # via Chambers-Mallows-Stuck (theta ~ Uniform(0, pi))
        theta_u = rng.random(n) * np.pi
        w_exp = rng.exponential(1.0, n)
        term = (np.sin(alpha * theta_u)
                / np.sin(theta_u) ** (1.0 / alpha)
                * (np.sin((1.0 - alpha) * theta_u) / w_exp)
                ** ((1.0 - alpha) / alpha))
        s = term  # positive stable, LT exp(-s^alpha)
        e1 = rng.exponential(1.0, n)
        e2 = rng.exponential(1.0, n)
        u = np.exp(-(e1 / s) ** alpha)
        v = np.exp(-(e2 / s) ** alpha)
        return np.column_stack([_clip01(u), _clip01(v)])

    def kendall_tau(self):
        return 1.0 - 1.0 / self.param

    def lambda_upper(self):
        return 2.0 - 2.0 ** (1.0 / self.param)

    def lambda_lower(self):
        return 0.0


# ---- Joe ------------------------------------------------------------------

class Joe(Copula):
    name = "joe"

    @staticmethod
    def _validate(p):
        if p < 1.0:
            raise ValueError(f"joe theta must be >= 1: {p}")

    @staticmethod
    def bounds():
        return (1.0, 30.0)

    def logpdf(self, u, v):
        t = self.param
        p = 1.0 - u
        q = 1.0 - v
        pt = p ** t
        qt = q ** t
        s = pt + qt - pt * qt
        return ((1.0 / t - 2.0) * np.log(s)
                + (t - 1.0) * (np.log(p) + np.log(q))
                + np.log(t - 1.0 + s))

    def cdf(self, u, v):
        u, v = _clip01(u), _clip01(v)
        t = self.param
        p = 1.0 - u
        q = 1.0 - v
        pt = p ** t
        qt = q ** t
        return 1.0 - (pt + qt - pt * qt) ** (1.0 / t)

    def _h(self, v, u):
        """Conditional CDF C(V<=v | U=u) = dC/du, monotone increasing in v."""
        t = self.param
        p = 1.0 - u
        q = 1.0 - v
        pt = p ** t
        qt = q ** t
        s = pt + qt - pt * qt
        return s ** (1.0 / t - 1.0) * p ** (t - 1.0) * (1.0 - qt)

    def sample(self, n, rng):
        u = rng.random(n)
        target = rng.random(n)
        lo = np.full(n, EPS)
        hi = np.full(n, 1.0 - EPS)
        for _ in range(60):  # vectorised bisection (~1e-18 after 60 it.)
            mid = 0.5 * (lo + hi)
            f = self._h(mid, u) - target
            pos = f > 0.0
            hi = np.where(pos, mid, hi)
            lo = np.where(pos, lo, mid)
        v = 0.5 * (lo + hi)
        return np.column_stack([u, _clip01(v)])

    def kendall_tau(self):
        # Joe tau series: tau = 1 - 4 * sum_{k>=1} 1/(k (t k + 2)(t(k-1)+2))
        t = self.param
        k = np.arange(1, 200000)
        terms = 1.0 / (k * (t * k + 2.0) * (t * (k - 1.0) + 2.0))
        return float(1.0 - 4.0 * np.sum(terms))

    def lambda_upper(self):
        return 2.0 - 2.0 ** (1.0 / self.param)

    def lambda_lower(self):
        return 0.0


# ---- Student-t (2-parameter: rho, nu) -------------------------------------

class StudentT(Copula):
    """Bivariate Student-t copula. Symmetric upper/lower tail dependence;
    -> Gaussian as nu -> inf."""

    name = "studentt"
    n_param = 2
    RHO_BOUNDS = (-0.999, 0.999)
    NU_BOUNDS = (2.0, 150.0)  # nu>=2 (finite var); nu->150 ~ Gaussian limit

    def __init__(self, rho: float, nu: float):
        self.rho = float(rho)
        self.nu = float(nu)
        if not (self.RHO_BOUNDS[0] < self.rho < self.RHO_BOUNDS[1]):
            raise ValueError(f"studentt rho out of range: {self.rho}")
        if self.nu <= 0:
            raise ValueError(f"studentt nu must be > 0: {self.nu}")
        self.param = self.rho  # primary param (kept for generic interfaces)

    def params_list(self):
        return [self.rho, self.nu]

    def logpdf(self, u, v):
        r, nu = self.rho, self.nu
        x = stats.t.ppf(u, df=nu)
        y = stats.t.ppf(v, df=nu)
        d = 1.0 - r * r
        quad = (x * x + y * y - 2.0 * r * x * y) / (nu * d)
        log_num = (gammaln((nu + 2.0) / 2.0) + gammaln(nu / 2.0)
                   - 2.0 * gammaln((nu + 1.0) / 2.0)
                   - 0.5 * np.log(d)
                   - (nu + 2.0) / 2.0 * np.log1p(quad))
        log_den = (-(nu + 1.0) / 2.0
                   * (np.log1p(x * x / nu) + np.log1p(y * y / nu)))
        return log_num - log_den

    def cdf(self, u, v):
        u, v = _clip01(u), _clip01(v)
        r, nu = self.rho, self.nu
        x = stats.t.ppf(u, df=nu)
        y = stats.t.ppf(v, df=nu)
        mvt = stats.multivariate_t(loc=[0.0, 0.0],
                                   shape=[[1.0, r], [r, 1.0]], df=nu)
        return mvt.cdf(np.column_stack([np.ravel(x), np.ravel(y)])
                       ).reshape(np.shape(x))

    def sample(self, n, rng):
        r, nu = self.rho, self.nu
        z1 = rng.standard_normal(n)
        z2 = rng.standard_normal(n)
        zx = z1
        zy = r * z1 + np.sqrt(1.0 - r * r) * z2
        w = rng.chisquare(nu, n) / nu
        tx = zx / np.sqrt(w)
        ty = zy / np.sqrt(w)
        return np.column_stack([stats.t.cdf(tx, df=nu),
                                stats.t.cdf(ty, df=nu)])

    def kendall_tau(self):
        return 2.0 / np.pi * np.arcsin(self.rho)

    def _lambda(self):
        arg = -np.sqrt((self.nu + 1.0) * (1.0 - self.rho)
                       / (1.0 + self.rho))
        return float(2.0 * stats.t.cdf(arg, df=self.nu + 1.0))

    def lambda_upper(self):
        return self._lambda()

    def lambda_lower(self):
        return self._lambda()

    @classmethod
    def fit(cls, u: np.ndarray, v: np.ndarray) -> "StudentT":
        u, v = _clip01(u), _clip01(v)
        # start: rho from normal-score correlation, nu moderate
        rho0 = float(np.clip(
            np.corrcoef(stats.norm.ppf(u), stats.norm.ppf(v))[0, 1],
            -0.95, 0.95))
        nu0 = 8.0

        def neg_ll(p):
            rho, nu = p
            try:
                val = -np.sum(cls(rho, nu).logpdf(u, v))
            except Exception:  # noqa: BLE001
                return 1e18
            return val if np.isfinite(val) else 1e18

        res = optimize.minimize(
            neg_ll, x0=[rho0, nu0], method="L-BFGS-B",
            bounds=[cls.RHO_BOUNDS, cls.NU_BOUNDS])
        if not res.success or not np.isfinite(res.fun):
            raise RuntimeError(
                f"studentt: 2-D MLE failed (success={res.success}, "
                f"fun={res.fun}). No silent fallback.")
        rho_hat, nu_hat = float(res.x[0]), float(res.x[1])
        if (abs(rho_hat - cls.RHO_BOUNDS[0]) < 1e-4
                or abs(rho_hat - cls.RHO_BOUNDS[1]) < 1e-4):
            raise RuntimeError(
                f"studentt: rho hit its bound ({rho_hat:.5g}); degenerate.")
        return cls(rho_hat, nu_hat)


FAMILIES = {
    "gaussian": Gaussian,
    "frank": Frank,
    "clayton": Clayton,
    "survival_clayton": SurvivalClayton,
    "gumbel": Gumbel,
    "joe": Joe,
    "studentt": StudentT,
}


# ---------------------------------------------------------------------------
# Empirical upper-tail dependence diagnostics
# ---------------------------------------------------------------------------

def empirical_lambda_upper(u: np.ndarray, v: np.ndarray,
                           q: float) -> float:
    """Nonparametric conditional estimate P(V>q | U>q) at quantile level q."""
    u, v = np.asarray(u), np.asarray(v)
    cu = np.quantile(u, q)
    cv = np.quantile(v, q)
    cond = u > cu
    nc = cond.sum()
    if nc == 0:
        return float("nan")
    return float(np.sum(cond & (v > cv)) / nc)


def empirical_lambda_upper_log(u: np.ndarray, v: np.ndarray,
                               q: float) -> float:
    """Log-copula estimator: 2 - ln C_n(q,q)/ln q  (chi-bar style)."""
    u, v = np.asarray(u), np.asarray(v)
    cu = np.quantile(u, q)
    cv = np.quantile(v, q)
    cn = np.mean((u <= cu) & (v <= cv))
    if cn <= 0.0:
        return float("nan")
    return float(2.0 - np.log(cn) / np.log(q))

