"""
Characterization distribution fitting stage (entry point 2):
phase1 marginals -> phase2 seasonal NHPP arrivals -> phase3 (duration, deficit)
copula, in that order.

Phase order matters: Phase 3 reads Phase 1's operative bounded-KDE bandwidths
from results/characterization/phase1/marginals_params_tau<NN>.json, and
Phase 2 reads the ERA5_cal exposure window from results/vmbt_detection/meta.json.

All fits begin from the public calibrated-CF event catalogue; the upstream DIEM
calibration is proprietary and excluded (see DATA_PROVENANCE.md). Estimators,
optimizer settings, start values, the Silverman bandwidth rule, the per-tau
Fourier harmonic selection, the duration-tie jitter draw order, and SEED are
unchanged from the published study.


Usage (from the repo root, after running detection.py)::
    python src/fitting.py                  # phase1 -> phase2 -> phase3
    python src/fitting.py --phase 1        # a single phase (3 needs phase1 on disk)

CITATION
--------
TODO: add the paper reference here once published.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy import optimize, special, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))  # src/ -> config + siblings
from config import CHAR_DIR, DETECTION_META  # noqa: E402
from catalogue_io import available_taus, load_catalogue  # noqa: E402
from bounded_kde import BoundedKDE, silverman_bandwidth  # noqa: E402
from seasonal_nhpp import ArrivalProcess, _MONTH_EDGE, year_fraction  # noqa: E402
from event_copula import (FAMILIES, Gaussian,  # noqa: E402
                          empirical_lambda_upper, empirical_lambda_upper_log)



# --- shared constants (deduplicated; SEED/floors/AIC-tie defined once) ---




DURATION_FLOOR = 48.0
DURATION_CONT_OFFSET = 0.5
DEFICIT_FLOOR = 0.0
DELTA_AIC_TIE = 2.0
SEED = 20260605
N_BOOT = 1000
DUR_BIN_WIDTH = 24.0        # h -- resolution-matched to the diurnal cycle
DEF_N_BINS = 10             # deficit: equal-width bins anchored at 0 (max/10)
KDE_MAX_SIM_B = 2000        # reps for the n-sample-max diagnostic
KDE_MOMENT_N = 100000       # large sample for stable KDE moments

# Track-B candidate specs: label -> (scipy name, fixed-loc, n_free)
DUR_SPECS = {
    "shifted_exponential": ("expon", DURATION_FLOOR, 1),
    "shifted_weibull":     ("weibull_min", DURATION_FLOOR, 2),
    "shifted_gamma":       ("gamma", DURATION_FLOOR, 2),
    "shifted_lognormal":   ("lognorm", DURATION_FLOOR, 2),
    "shifted_fisk":        ("fisk", DURATION_FLOOR, 2),
    "shifted_genpareto":   ("genpareto", DURATION_FLOOR, 2),
    "shifted_gengamma":    ("gengamma", DURATION_FLOOR, 3),
    "shifted_burr12":      ("burr12", DURATION_FLOOR, 3),
    "shifted_johnsonsb":   ("johnsonsb", DURATION_FLOOR, 3),
}
DEF_SPECS = {
    "gamma":     ("gamma", DEFICIT_FLOOR, 2),
    "lognormal": ("lognorm", DEFICIT_FLOOR, 2),
    "weibull":   ("weibull_min", DEFICIT_FLOOR, 2),
    "fisk":      ("fisk", DEFICIT_FLOOR, 2),
    "genpareto": ("genpareto", DEFICIT_FLOOR, 2),
    "gengamma":  ("gengamma", DEFICIT_FLOOR, 3),
    "burr12":    ("burr12", DEFICIT_FLOOR, 3),
    "johnsonsb": ("johnsonsb", DEFICIT_FLOOR, 3),
}
# Interpretability tie-break (within dAIC<2): parsimony + standard/light tails
# first; 3-param and bounded/odd-support laws last.
DUR_INTERP_RANK = ["shifted_exponential", "shifted_weibull", "shifted_gamma",
                   "shifted_lognormal", "shifted_fisk", "shifted_genpareto",
                   "shifted_gengamma", "shifted_burr12", "shifted_johnsonsb"]
DEF_INTERP_RANK = ["gamma", "lognormal", "weibull", "fisk", "genpareto",
                   "gengamma", "burr12", "johnsonsb"]
PARAM_NAMES = {
    "expon": ["loc", "scale"], "weibull_min": ["c", "loc", "scale"],
    "gamma": ["a", "loc", "scale"], "lognorm": ["s", "loc", "scale"],
    "genpareto": ["c", "loc", "scale"], "fisk": ["c", "loc", "scale"],
    "gengamma": ["a", "c", "loc", "scale"], "burr12": ["c", "d", "loc", "scale"],
    "johnsonsb": ["a", "b", "loc", "scale"],
}




# Exposure window (rate denominator) = full ERA5_cal record span, read from the
# detection meta written by the public detection step (repo-relative).
META_PATH = DETECTION_META
HARMONICS = (1, 2, 3, 4)
OVERDISP_ESCALATE = 1.3
GRID = np.linspace(0.0, 1.0, 4001)
_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_YEAR_DAYS = 365.2425




PHASE1_DIR = CHAR_DIR / "phase1"
UPPER_TAIL_FAMILIES = ("gumbel", "joe", "survival_clayton", "studentt")
NULL_BOOT = 2000     # Gaussian-null parametric bootstrap
EPS = 1e-10


# ===== PHASE 1: MARGINALS (operative bounded-KDE + reference parametric) =====

def anderson_darling_stat(cdf_vals: np.ndarray) -> float:
    F = np.sort(np.asarray(cdf_vals, dtype=float))
    F = np.clip(F, 1e-12, 1.0 - 1e-12)
    n = F.size
    i = np.arange(1, n + 1)
    s = np.sum((2 * i - 1) / n * (np.log(F) + np.log(1.0 - F[::-1])))
    return float(-n - s)

def _pool_forward(obs: np.ndarray, exp: np.ndarray, min_exp: float = 5.0):
    o2, e2, co, ce = [], [], 0.0, 0.0
    for o, e in zip(obs, exp):
        co += o
        ce += e
        if ce >= min_exp:
            o2.append(co)
            e2.append(ce)
            co = ce = 0.0
    if ce > 0:
        if e2:
            o2[-1] += co
            e2[-1] += ce
        else:
            o2.append(co)
            e2.append(ce)
    return np.array(o2, float), np.array(e2, float)

def binned_gof(data_raw: np.ndarray, sname: str, params, lower: float,
               offset: float, bin_width: float, n_params: int) -> dict:
    """Resolution-matched chi-square + G-test. Edges anchored at `lower`,
    spacing `bin_width`; the top edge absorbs the entire upper tail
    (exp_cdf[-1] := 1). Adjacent cells pooled forward to expected >= 5."""
    dist = getattr(stats, sname)
    n = data_raw.size
    hi = float(data_raw.max())
    nb = int(np.ceil((hi - lower) / bin_width))
    nb = max(nb, 1)
    edges = lower + bin_width * np.arange(nb + 1)
    if edges[-1] <= hi:
        edges = np.append(edges, edges[-1] + bin_width)
    obs, _ = np.histogram(data_raw, bins=edges)
    exp_cdf = dist.cdf(edges + offset, *params)
    exp_cdf = np.clip(exp_cdf, 0.0, 1.0)
    exp_cdf[-1] = 1.0          # pool all upper-tail mass into the last bin
    exp_cdf[0] = min(exp_cdf[0], float(dist.cdf(lower + offset, *params)))
    expected = n * np.diff(exp_cdf)
    o2, e2 = _pool_forward(obs.astype(float), expected, 5.0)
    chi2 = float(np.sum((o2 - e2) ** 2 / e2))
    nz = o2 > 0
    g = float(2.0 * np.sum(o2[nz] * np.log(o2[nz] / e2[nz])))
    dof = int(len(e2) - 1 - n_params)
    p_chi2 = float(stats.chi2.sf(chi2, dof)) if dof > 0 else None
    p_g = float(stats.chi2.sf(g, dof)) if dof > 0 else None
    return {"bin_width": float(bin_width), "n_bins_pooled": int(len(e2)),
            "chi2": chi2, "g_stat": g, "dof": dof,
            "chi2_p": p_chi2, "g_p": p_g}

def fit_candidate(sname: str, data: np.ndarray, floc: float, nfree: int,
                  data_raw: np.ndarray, lower: float, offset: float,
                  bin_width: float) -> dict:
    """Fit one Track-B candidate. Returns a record with fitted=False + error
    on failure (caller excludes it loudly; never a silent swap)."""
    dist = getattr(stats, sname)
    try:
        params = dist.fit(data, floc=floc)
        if not np.all(np.isfinite(params)):
            raise RuntimeError(f"non-finite params {params}")
        logpdf = dist.logpdf(data, *params)
        if not np.all(np.isfinite(logpdf)):
            raise RuntimeError("non-finite log-density on the sample")
        ll = float(np.sum(logpdf))
        n = data.size
        aic = 2 * nfree - 2 * ll
        bic = nfree * np.log(n) - 2 * ll
        ks = stats.kstest(data, sname, args=params)
        ad = anderson_darling_stat(dist.cdf(data, *params))
        binned = binned_gof(data_raw, sname, params, lower, offset,
                            bin_width, nfree)
        return {"fitted": True, "scipy": sname, "params": [float(p) for p in params],
                "n_free": int(nfree), "loglik": ll, "aic": float(aic),
                "bic": float(bic), "ks_stat": float(ks.statistic),
                "ks_p": float(ks.pvalue), "ad_stat": float(ad),
                "binned_gof": binned}
    except Exception as exc:  # noqa: BLE001 -- recorded explicitly, not silent
        return {"fitted": False, "scipy": sname, "n_free": int(nfree),
                "error": repr(exc)}

def bootstrap_ci(sname: str, data: np.ndarray, floc: float,
                 rng: np.random.Generator) -> dict:
    n = data.size
    dist = getattr(stats, sname)
    draws, n_failed = [], 0
    for _ in range(N_BOOT):
        sample = data[rng.integers(0, n, n)]
        try:
            p = dist.fit(sample, floc=floc)
            if not np.all(np.isfinite(p)):
                raise RuntimeError("non-finite")
            draws.append(p)
        except Exception:  # noqa: BLE001
            n_failed += 1
    frac = n_failed / N_BOOT
    if frac > 0.05:
        raise RuntimeError(
            f"bootstrap of winner '{sname}' failed on {n_failed}/{N_BOOT} "
            f"({frac:.1%} > 5%); refusing an unreliable CI.")
    arr = np.array(draws)
    return {"ci_lo": [float(x) for x in np.percentile(arr, 2.5, axis=0)],
            "ci_hi": [float(x) for x in np.percentile(arr, 97.5, axis=0)],
            "n_boot": N_BOOT, "n_failed": int(n_failed)}

def select_winner(results: dict, interp_rank: list) -> dict:
    ok = {k: v for k, v in results.items() if v.get("fitted")}
    if not ok:
        raise RuntimeError("every Track-B candidate failed to fit; aborting.")
    best = min(ok, key=lambda k: ok[k]["aic"])
    best_aic = ok[best]["aic"]
    contenders = [k for k in ok if ok[k]["aic"] - best_aic < DELTA_AIC_TIE]
    if len(contenders) == 1:
        chosen, rule = best, f"unique minimum AIC (next dAIC >= {DELTA_AIC_TIE})"
    else:
        chosen = min(contenders, key=lambda k: interp_rank.index(k)
                     if k in interp_rank else 99)
        rule = (f"{len(contenders)} within dAIC<{DELTA_AIC_TIE} "
                f"({', '.join(sorted(contenders))}); interpretability "
                f"tie-break -> '{chosen}'")
    aics = sorted(v["aic"] for v in ok.values())
    return {"chosen": chosen, "best_aic_name": best,
            "delta_aic_runner_up": float(aics[1] - best_aic)
            if len(aics) > 1 else float("nan"),
            "selection_rule": rule, "n_failed_candidates":
            int(sum(1 for v in results.values() if not v.get("fitted")))}

def model_quantiles(sname: str, params, offset: float) -> dict:
    d = getattr(stats, sname)
    return {"mean": float(d.mean(*params) - offset),
            "median": float(d.ppf(0.5, *params) - offset),
            "p95": float(d.ppf(0.95, *params) - offset),
            "p99": float(d.ppf(0.99, *params) - offset)}


def fit_kde(data_raw: np.ndarray, lower: float, emp: dict, modal_center,
            param_lognorm, offset: float, rng: np.random.Generator) -> dict:
    kde = BoundedKDE(data_raw, lower=lower)
    bmass = kde.boundary_mass_below()
    if abs(bmass) > 1e-9:
        raise RuntimeError(f"KDE assigns mass {bmass:.2e} below the bound "
                           f"{lower}; reflection failed.")
    rt = kde.roundtrip_error()
    if rt > 1e-3:
        raise RuntimeError(f"KDE inverse-CDF round-trip error {rt:.2e} > 1e-3.")

    # descriptive (NOT a selection criterion): KS sup-distance of the KDE CDF
    # from the empirical CDF, lets us quantify how much better the KDE tracks
    # the (multimodal) bulk than the smooth parametric reference.
    srt = np.sort(data_raw)
    nn = srt.size
    fk = kde.cdf(srt)
    kde_ks = float(np.max(np.maximum(np.abs(fk - np.arange(1, nn + 1) / nn),
                                     np.abs(fk - np.arange(0, nn) / nn))))

    big = kde.sample(KDE_MOMENT_N, rng)
    sims_max = np.array([kde.sample(data_raw.size, rng).max()
                         for _ in range(KDE_MAX_SIM_B)])
    # peak capture
    kde_mode = kde.mode()
    ln_mode = None
    if param_lognorm is not None:
        s, loc, scale = param_lognorm
        ln_mode = float(loc + scale * np.exp(-s * s) - offset)
    return {
        "method": "reflection_gaussian_kde",
        "lower_bound": float(lower), "upper_bound": None,
        "bandwidth": kde.bandwidth, "bandwidth_rule": "silverman",
        "grid": kde.grid_spec(),
        "boundary_mass_below": float(bmass),
        "roundtrip_max_err": float(rt),
        "kde_ks_distance_vs_ecdf": kde_ks,  # descriptive only, NOT selection
        "peak_capture": {"empirical_modal_bin_center": (float(modal_center)
                         if modal_center is not None else None),
                         "kde_mode": float(kde_mode),
                         "reference_lognormal_mode": ln_mode},
        "sim_moments": {
            "mean": float(np.mean(big)), "median": float(np.median(big)),
            "p95": float(np.percentile(big, 95)),
            "p99": float(np.percentile(big, 99)),
            "sim_max_median": float(np.median(sims_max)),
            "sim_max_ci_5_95": [float(np.percentile(sims_max, 5)),
                                float(np.percentile(sims_max, 95))],
            "emp_max_pct_of_sim": float((sims_max <= emp["max"]).mean() * 100)},
        "empirical": emp,
        "_kde": kde,
    }

def empirical_summary(x: np.ndarray) -> dict:
    return {"mean": float(np.mean(x)), "median": float(np.median(x)),
            "p95": float(np.percentile(x, 95)),
            "p99": float(np.percentile(x, 99)), "max": float(np.max(x))}

def modal_bin_center(data_raw: np.ndarray, lower: float, width: float) -> float:
    hi = float(data_raw.max())
    nb = max(int(np.ceil((hi - lower) / width)), 1)
    edges = lower + width * np.arange(nb + 1)
    if edges[-1] <= hi:
        edges = np.append(edges, edges[-1] + width)
    obs, _ = np.histogram(data_raw, bins=edges)
    i = int(np.argmax(obs))
    return float(0.5 * (edges[i] + edges[i + 1]))

def process_variable(data_raw, specs, interp_rank, lower, offset, fit_scale,
                     bin_width, rng) -> dict:
    emp = empirical_summary(data_raw)
    # Track B -- fit all candidates
    cands = {}
    for label, (sname, floc, nfree) in specs.items():
        cands[label] = fit_candidate(sname, fit_scale, floc, nfree,
                                      data_raw, lower, offset, bin_width)
        cands[label]["label"] = label
    sel = select_winner(cands, interp_rank)
    w = cands[sel["chosen"]]
    boot = bootstrap_ci(w["scipy"], fit_scale, specs[sel["chosen"]][1], rng)
    w_quant = model_quantiles(w["scipy"], w["params"], offset)

    # Track A -- KDE (peak compared to the reference lognormal if present)
    ln = cands.get("shifted_lognormal") or cands.get("lognormal")
    ln_params = ln["params"] if (ln and ln.get("fitted")) else None
    mbc = modal_bin_center(data_raw, lower, bin_width)
    kde = fit_kde(data_raw, lower, emp, mbc, ln_params, offset, rng)

    return {"empirical": emp, "track_b": {"candidates": cands, "selection": sel,
            "winner_bootstrap": boot, "winner_model_quantiles": w_quant},
            "track_a_kde": kde, "bin_width": float(bin_width)}

def run_phase1(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    per_tau = {}

    for tau in available_taus():
        df = load_catalogue(tau)
        dur_raw = df["duration_h"].to_numpy(float)
        defi = df["energy_deficit"].to_numpy(float)
        theta = float(df["theta_value"].iloc[0])

        dur = process_variable(
            dur_raw, DUR_SPECS, DUR_INTERP_RANK, DURATION_FLOOR,
            DURATION_CONT_OFFSET, dur_raw + DURATION_CONT_OFFSET,
            DUR_BIN_WIDTH, rng)
        def_bw = float(defi.max()) / DEF_N_BINS
        dfit = process_variable(
            defi, DEF_SPECS, DEF_INTERP_RANK, DEFICIT_FLOOR, 0.0,
            defi, def_bw, rng)

        per_tau[tau] = {"tau": float(tau), "theta_value": theta,
                        "n_events": int(len(df)),
                        "duration": dur, "deficit": dfit,
                        "_dur": dur_raw, "_def": defi}

        tag = f"{int(round(tau * 100)):02d}"
        _write_json_p1(outdir, tag, tau, theta, int(len(df)), dur, dfit)

    console_summary_p1(per_tau)

def _winner_block(vr: dict, offset: float, lower: float) -> dict:
    tb = vr["track_b"]
    sel = tb["selection"]
    w = tb["candidates"][sel["chosen"]]
    table = {}
    for lbl, c in tb["candidates"].items():
        if c.get("fitted"):
            table[lbl] = {"aic": c["aic"], "bic": c["bic"], "ks_p": c["ks_p"],
                          "ad_stat": c["ad_stat"],
                          "chi2_p": c["binned_gof"]["chi2_p"],
                          "g_p": c["binned_gof"]["g_p"], "params": c["params"]}
        else:
            table[lbl] = {"fitted": False, "error": c["error"]}
    return {"family": sel["chosen"], "scipy": w["scipy"], "params": w["params"],
            "floc": lower, "continuity_offset": offset,
            "selection_rule": sel["selection_rule"],
            "aic": w["aic"], "bic": w["bic"], "ks_stat": w["ks_stat"],
            "ks_p": w["ks_p"], "ad_stat": w["ad_stat"],
            "binned_gof_24h": w["binned_gof"],
            "bootstrap_ci_lo": tb["winner_bootstrap"]["ci_lo"],
            "bootstrap_ci_hi": tb["winner_bootstrap"]["ci_hi"],
            "model_quantiles": tb["winner_model_quantiles"],
            "candidate_table": table}

def _kde_block(vr: dict) -> dict:
    k = {kk: vv for kk, vv in vr["track_a_kde"].items() if kk != "_kde"}
    return k

def _write_json_p1(outdir, tag, tau, theta, n, dur, dfit) -> None:
    params_blob = {
        "tau": tau, "theta_value": theta, "n_events": n,
        "duration": {"operative_kde": _kde_block(dur),
                     "reference_parametric":
                     _winner_block(dur, DURATION_CONT_OFFSET, DURATION_FLOOR)},
        "deficit": {"operative_kde": _kde_block(dfit),
                    "reference_parametric":
                    _winner_block(dfit, 0.0, DEFICIT_FLOOR)},
        "provenance": {"seed": SEED, "n_boot": N_BOOT,
                       "loader": "catalogue_io.load_catalogue",
                       "kde_module": "bounded_kde.BoundedKDE",
                       "operative_marginal": "track_a_kde (feeds Phase 3 PIT)",
                       "stats_file": f"marginals_stats_tau{tag}.json"}}
    with open(outdir / f"marginals_params_tau{tag}.json", "w") as fh:
        json.dump(params_blob, fh, indent=2)

    stats_blob = {
        "tau": tau, "theta_value": theta, "n_events": n, "seed": SEED,
        "duration": {"empirical": dur["empirical"],
                     "operative_kde": _kde_block(dur),
                     "reference_parametric": _winner_block(
                         dur, DURATION_CONT_OFFSET, DURATION_FLOOR)},
        "deficit": {"empirical": dfit["empirical"],
                    "operative_kde": _kde_block(dfit),
                    "reference_parametric": _winner_block(
                        dfit, 0.0, DEFICIT_FLOOR)}}
    with open(outdir / f"marginals_stats_tau{tag}.json", "w") as fh:
        json.dump(stats_blob, fh, indent=2)

def console_summary_p1(per_tau) -> None:
    print("=" * 92)
    print("PHASE 1: operative bounded-KDE + reference best-parametric")
    print("=" * 92)
    for tau in sorted(per_tau, reverse=True):
        e = per_tau[tau]
        print(f"--- tau={tau:.2f}  n={e['n_events']} ---")
        for vk, vlabel, unit in (("duration", "duration", "h"),
                                 ("deficit", "energy_deficit", "CF-h")):
            vr = e[vk]
            kde = vr["track_a_kde"]
            pk = kde["peak_capture"]
            tb = vr["track_b"]
            w = tb["candidates"][tb["selection"]["chosen"]]
            bg = w["binned_gof"]
            cap = ("CAPTURES" if abs(pk["kde_mode"] -
                   pk["empirical_modal_bin_center"]) <= vr["bin_width"]
                   else "MISSES")
            print(f"  {vlabel:14s} KDE bw={kde['bandwidth']:.3g}{unit} "
                  f"mode={pk['kde_mode']:.1f} (emp modal-bin "
                  f"{pk['empirical_modal_bin_center']:.1f} -> {cap} peak)")
            print(f"  {'':14s} best-param={tb['selection']['chosen']} "
                  f"KS-p={w['ks_p']:.2g}  {vr['bin_width']:g}{unit}-bin "
                  f"chi2-p={bg['chi2_p']}  (G-p={bg['g_p']})")
    print("-" * 92)



# ===== PHASE 2: SEASONAL NHPP ARRIVALS (Fourier intensity, H selected) =====

def read_exposure_window() -> dict:
    with open(META_PATH) as fh:
        meta = json.load(fh)
    era = meta["per_dataset"]["ERA5_cal"]
    start = pd.Timestamp(era["start"])
    end = pd.Timestamp(era["end"])
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    if end.tzinfo is None:
        end = end.tz_localize("UTC")
    span_years = (end - start).total_seconds() / (_YEAR_DAYS * 86400.0)
    return {"start": start, "end": end, "n_hours": int(era["n"]),
            "span_years": float(span_years),
            "source": str(META_PATH), "generator": meta.get("this_script")}

def _fourier_basis(tau: np.ndarray, H: int) -> np.ndarray:
    a = 2.0 * np.pi * np.asarray(tau, dtype=float)
    cols = [np.ones_like(a)]
    for k in range(1, H + 1):
        cols += [np.cos(k * a), np.sin(k * a)]
    return np.column_stack(cols)

def fit_fourier(H: int, tau: np.ndarray, exposure_years: float) -> dict:
    """Log-linear H-harmonic NHPP MLE. Integral term uses the (uniform) full
    exposure in years. Raises on optimiser failure (no silent fallback)."""
    B = _fourier_basis(tau, H)
    Bg = _fourier_basis(GRID, H)

    def neg_ll(p):
        lin = B @ p
        integ = exposure_years * np.trapezoid(np.exp(Bg @ p), GRID)
        val = -(np.sum(lin) - integ)
        return val if np.isfinite(val) else 1e18

    x0 = np.zeros(1 + 2 * H)
    x0[0] = np.log(max(tau.size / exposure_years, 1e-3))
    res = optimize.minimize(neg_ll, x0, method="L-BFGS-B")
    if not res.success or not np.all(np.isfinite(res.x)):
        raise RuntimeError(f"fourier(H={H}) NHPP MLE failed: "
                           f"{res.message!r}. No silent fallback.")
    return {"harmonics": int(H), "coef": [float(v) for v in res.x]}

def candidate_process(tau_frac, mean_rate, form, params) -> ArrivalProcess:
    return ArrivalProcess({"tau_frac": tau_frac, "annual_mean_rate": mean_rate,
                           "intensity": {"form": form, "params": params},
                           "overdispersion": {"model": "poisson"}})

def nhpp_loglik(ap, tau, exposure_years) -> float:
    integ = exposure_years * np.trapezoid(ap.intensity(GRID), GRID)
    return float(np.sum(np.log(ap.intensity(tau))) - integ)

def time_rescaling_ks(ap, tau) -> dict:
    """Binning-free GoF: under the true NHPP the rescaled event times are
    Uniform(0,1). KS of the cumulative-intensity transform vs uniform."""
    lam = ap.intensity(GRID)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (lam[1:] + lam[:-1]) * np.diff(GRID))])
    cum /= cum[-1]
    u = np.interp(np.sort(tau), GRID, cum)
    ks = stats.kstest(u, "uniform")
    return {"ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue)}

def monthly_chi_square(ap, obs_month, exposure_years, k_shape) -> dict:
    """Pooled monthly Pearson chi2 (adjacent months merged to expected>=5).
    The raw 12-cell statistic is INVALID for Greece (structurally-zero summer
    months) and is reported only, flagged invalid."""
    exp = np.empty(12)
    for m in range(12):
        sub = np.linspace(_MONTH_EDGE[m], _MONTH_EDGE[m + 1], 200)
        exp[m] = exposure_years * np.trapezoid(ap.intensity(sub), sub)
    pos = exp > 1e-9
    n_lt5 = int((exp < 5.0).sum())
    chi2_raw = float(np.sum((obs_month[pos] - exp[pos]) ** 2 / exp[pos]))
    dof_raw = max(int(pos.sum()) - 1 - k_shape, 0)
    p_raw = float(stats.chi2.sf(chi2_raw, dof_raw)) if dof_raw > 0 else None

    o2, e2, co, ce = [], [], 0.0, 0.0
    for m in range(12):
        co += obs_month[m]
        ce += exp[m]
        if ce >= 5.0:
            o2.append(co)
            e2.append(ce)
            co = ce = 0.0
    if ce > 0:
        if e2:
            o2[-1] += co
            e2[-1] += ce
        else:
            o2.append(co)
            e2.append(ce)
    o2, e2 = np.array(o2, float), np.array(e2, float)
    chi2p = float(np.sum((o2 - e2) ** 2 / e2))
    dofp = int(len(e2) - 1 - k_shape)
    pp = float(stats.chi2.sf(chi2p, dofp)) if dofp > 0 else None
    return {"expected_monthly": exp.tolist(),
            "n_expected_lt5": n_lt5, "raw_chi2_invalid": bool(n_lt5 > 0),
            "raw_chi2": chi2_raw, "raw_dof": dof_raw, "raw_p": p_raw,
            "pooled": {"n_cells": int(len(e2)), "chi2": chi2p,
                       "dof": dofp, "p": pp},
            "summer_intensity_min": float(np.min(ap.intensity(
                np.linspace(_MONTH_EDGE[5], _MONTH_EDGE[8], 200))))}


# ===========================================================================
# circular von Mises KDE (reference)
# ===========================================================================

def circular_kde(tau: np.ndarray) -> dict:
    """von Mises KDE of arrival angle. Data-driven smoothing concentration via
    a Silverman-type circular rule: h = sigma_circ * n^{-1/5}, kappa = 1/h^2,
    where sigma_circ = sqrt(-2 ln Rbar) is the circular standard deviation."""
    theta = 2.0 * np.pi * np.asarray(tau, dtype=float)
    n = theta.size
    C, S = np.mean(np.cos(theta)), np.mean(np.sin(theta))
    Rbar = float(np.hypot(C, S))
    Rbar = min(max(Rbar, 1e-6), 1 - 1e-9)
    sigma_circ = float(np.sqrt(-2.0 * np.log(Rbar)))
    h = sigma_circ * n ** (-1.0 / 5.0)
    kappa = float(1.0 / (h * h))
    return {"kappa": kappa, "bandwidth_rad": float(h),
            "bandwidth_days": float(h / (2.0 * np.pi) * 365.0),
            "Rbar": Rbar, "sigma_circ_rad": sigma_circ,
            "mean_doy": float((np.arctan2(S, C) % (2 * np.pi))
                              / (2 * np.pi) * 365.0)}

def circular_kde_density_doy(doy_grid: np.ndarray, tau_data: np.ndarray,
                             kappa: float) -> np.ndarray:
    """Density per day-of-year (integrates to 1 over [0,365))."""
    theta_g = 2.0 * np.pi * (np.asarray(doy_grid) / 365.0)
    theta_i = 2.0 * np.pi * np.asarray(tau_data)
    norm = 2.0 * np.pi * special.i0(kappa)
    dens_ang = (np.exp(kappa * np.cos(theta_g[:, None] - theta_i[None, :]))
                ).sum(axis=1) / (theta_i.size * norm)
    return dens_ang * (2.0 * np.pi / 365.0)


def run_phase2(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    expo = read_exposure_window()
    rng = np.random.default_rng(SEED)
    per_tau = {}

    for tau_frac in available_taus():
        df = load_catalogue(tau_frac)
        starts = pd.DatetimeIndex(df["start_time"])
        tau = year_fraction(starts)
        if np.any((tau < 0) | (tau >= 1)):
            raise ValueError("year_fraction outside [0,1).")
        n = starts.size
        mean_rate = n / expo["span_years"]
        theta_val = float(df["theta_value"].iloc[0])

        obs_month = np.array([(starts.month == m).sum()
                              for m in range(1, 13)], float)

        # ---- fit candidates ------------------------------------------
        candidates = {}
        for H in HARMONICS:
            candidates[f"fourier{H}"] = {
                "form": "fourier", "k": 1 + 2 * H, "k_shape": 2 * H,
                "params": fit_fourier(H, tau, expo["span_years"])}
        w = np.diff(_MONTH_EDGE)
        candidates["monthly"] = {
            "form": "monthly", "k": 12, "k_shape": 11,
            "params": {"month_rates": (obs_month /
                       (expo["span_years"] * w)).tolist()}}
        for name, c in candidates.items():
            ap = candidate_process(tau_frac, mean_rate, c["form"], c["params"])
            c["ap"] = ap
            c["ks"] = time_rescaling_ks(ap, tau)
            c["chi2"] = monthly_chi_square(ap, obs_month, expo["span_years"],
                                           c["k_shape"])
            c["loglik"] = nhpp_loglik(ap, tau, expo["span_years"])
            c["aic"] = 2 * c["k"] - 2 * c["loglik"]
            c["annual_integral"] = ap.annual_integral()

        # ---- selection: simplest Fourier passing KS + pooled chi2 -----
        def ks_ok(c):
            return c["ks"]["ks_p"] > 0.05

        def pooled_ok(c):
            pp = c["chi2"]["pooled"]["p"]
            return (pp is None) or (pp > 0.05)

        chosen, rule = None, ""
        for H in HARMONICS:
            c = candidates[f"fourier{H}"]
            if ks_ok(c) and pooled_ok(c):
                chosen = f"fourier{H}"
                rule = (f"fourier{H}: fewest-harmonic form passing the "
                        f"time-rescaling KS (p={c['ks']['ks_p']:.3f}) and "
                        f"pooled monthly chi2 (p={c['chi2']['pooled']['p']}). "
                        f"Raw 12-cell chi2 INVALID "
                        f"({c['chi2']['n_expected_lt5']} months expected<5).")
                break
        if chosen is None:
            chosen = "monthly"
            c = candidates["monthly"]
            rule = ("no Fourier H<=4 passed the time-rescaling KS; fell back "
                    "to the saturated piecewise-monthly intensity "
                    "(exact monthly counts; assigns zero to never-observed "
                    "summer months).")

        # ---- overdispersion: complete calendar years only -------------
        y_lo, y_hi = 1940, 2025  # complete years within the record span
        yrs = starts.year.to_numpy()
        n_2026_plus = int((yrs > y_hi).sum())
        yr_counts = np.array([(yrs == y).sum()
                              for y in range(y_lo, y_hi + 1)], float)
        m_, v_ = float(yr_counts.mean()), float(yr_counts.var(ddof=1))
        index = v_ / m_ if m_ > 0 else float("nan")
        ny = yr_counts.size
        disp_stat = (ny - 1.0) * v_ / m_ if m_ > 0 else float("nan")
        disp_p = float(2.0 * min(stats.chi2.cdf(disp_stat, ny - 1),
                                 stats.chi2.sf(disp_stat, ny - 1)))
        if index > OVERDISP_ESCALATE and v_ > m_:
            od_model, nb_shape = "negbin", float(m_ * m_ / (v_ - m_))
        else:
            od_model, nb_shape = "poisson", None
        overdisp = {"complete_years": [y_lo, y_hi], "n_years": int(ny),
                    "events_2026_plus_excluded": n_2026_plus,
                    "annual_mean": m_, "annual_var": v_,
                    "dispersion_index": index, "dispersion_test_p": disp_p,
                    "escalate_threshold": OVERDISP_ESCALATE,
                    "model": od_model, "nb_shape": nb_shape}

    #     # ---- Track B circular KDE ------------------------------------
        ckde = circular_kde(tau)

        per_tau[tau_frac] = {
            "tau_frac": tau_frac, "theta_value": theta_val, "n_events": n,
            "mean_rate": mean_rate, "exposure": expo,
            "candidates": candidates, "chosen": chosen, "rule": rule,
            "overdispersion": overdisp, "obs_month": obs_month,
            "circular_kde": ckde, "_tau": tau, "_starts": starts}

        _write_json_p2(outdir, tau_frac, per_tau[tau_frac])

    console_summary_p2(per_tau, expo)

def _cand_table(cands, chosen):
    out = {}
    for name, c in cands.items():
        out[name] = {"form": c["form"], "k_params": c["k"],
                     "loglik": c["loglik"], "aic": c["aic"],
                     "time_rescaling_ks_p": c["ks"]["ks_p"],
                     "pooled_monthly_chi2_p": c["chi2"]["pooled"]["p"],
                     "raw_chi2_invalid": c["chi2"]["raw_chi2_invalid"],
                     "annual_integral": c["annual_integral"],
                     "params": c["params"], "chosen": bool(name == chosen)}
    return out

def _write_json_p2(outdir, tau_frac, e) -> None:
    tag = f"{int(round(tau_frac * 100)):02d}"
    cw = e["candidates"][e["chosen"]]
    expo = e["exposure"]
    operative = {
        "tau_frac": tau_frac, "theta_value": e["theta_value"],
        "annual_mean_rate": e["mean_rate"],
        "intensity": {"form": cw["form"], "candidate": e["chosen"],
                      "params": cw["params"]},
        "overdispersion": {"model": e["overdispersion"]["model"],
                           "nb_shape": e["overdispersion"]["nb_shape"]},
        "exposure_window": {"start": str(expo["start"]), "end": str(expo["end"]),
                            "span_years": expo["span_years"],
                            "n_hours": expo["n_hours"], "source": expo["source"]},
        "selection_rule": e["rule"]}
    params_blob = {
        "tau_frac": tau_frac, "theta_value": e["theta_value"],
        "n_events": e["n_events"],
        "operative_nhpp": operative,
        "reference_circular_kde": e["circular_kde"],
        "candidate_table": _cand_table(e["candidates"], e["chosen"]),
        "provenance": {"seed": SEED, "loader": "catalogue_io.load_catalogue",
                       "nhpp_module": "seasonal_nhpp.ArrivalProcess",
                       "exposure_source": expo["source"],
                       "stats_file": f"arrivals_stats_tau{tag}.json"}}
    with open(outdir / f"arrivals_params_tau{tag}.json", "w") as fh:
        json.dump(params_blob, fh, indent=2)

    stats_blob = {
        "tau_frac": tau_frac, "theta_value": e["theta_value"],
        "n_events": e["n_events"], "mean_rate": e["mean_rate"],
        "exposure_span_years": expo["span_years"], "seed": SEED,
        "chosen": e["chosen"], "selection_rule": e["rule"],
        "observed_monthly": e["obs_month"].tolist(),
        "time_rescaling_ks": {k: c["ks"] for k, c in e["candidates"].items()},
        "monthly_chi2": {k: c["chi2"] for k, c in e["candidates"].items()},
        "overdispersion": e["overdispersion"],
        "reference_circular_kde": e["circular_kde"]}
    with open(outdir / f"arrivals_stats_tau{tag}.json", "w") as fh:
        json.dump(stats_blob, fh, indent=2)

def console_summary_p2(per_tau, expo) -> None:
    print("=" * 90)
    print("PHASE 2: seasonal arrival NHPP (operative) + circular-KDE (reference)")
    print("=" * 90)
    print(f"EXPOSURE WINDOW (rate denominator, from {Path(expo['source']).name}):")
    print(f"  {expo['start']}  ->  {expo['end']}")
    print(f"  span = {expo['span_years']:.4f} yr ({expo['n_hours']} h); "
          f"same window for all taus (post-record years = genuine zeros)")
    print("-" * 90)
    print(f"{'tau':>5}{'n':>5}{'rate/yr':>9}  {'chosen':>9}{'KSp':>8}"
          f"{'pooledX2p':>11}{'Var/Mean':>9}{'overdisp':>9}")
    for tau in sorted(per_tau, reverse=True):
        e = per_tau[tau]
        cw = e["candidates"][e["chosen"]]
        od = e["overdispersion"]
        pp = cw["chi2"]["pooled"]["p"]
        print(f"{tau:>5.2f}{e['n_events']:>5d}{e['mean_rate']:>9.3f}  "
              f"{e['chosen']:>9}{cw['ks']['ks_p']:>8.3f}"
              f"{('NA' if pp is None else round(pp,3)):>11}"
              f"{od['dispersion_index']:>9.3f}{od['model']:>9}")
    print("-" * 90)


# ===== PHASE 3: (duration, energy_deficit) COPULA (gate default-ON) =====

def load_kde_marginals(tau: float, df: pd.DataFrame):
    """Rebuild the duration & deficit bounded-KDEs with the EXACT Phase-1
    Silverman bandwidths (read from phase1 params), on this tau's catalogue."""
    tag = f"{int(round(tau * 100)):02d}"
    p1 = PHASE1_DIR / f"marginals_params_tau{tag}.json"
    if not p1.exists():
        raise FileNotFoundError(
            f"Phase-1 marginals params missing: {p1}. Run Phase 1 first.")
    with open(p1) as fh:
        blob = json.load(fh)
    bw_dur = float(blob["duration"]["operative_kde"]["bandwidth"])
    bw_def = float(blob["deficit"]["operative_kde"]["bandwidth"])
    lb_dur = float(blob["duration"]["operative_kde"]["lower_bound"])
    lb_def = float(blob["deficit"]["operative_kde"]["lower_bound"])
    if abs(lb_dur - DURATION_FLOOR) > 1e-9 or abs(lb_def - DEFICIT_FLOOR) > 1e-9:
        raise ValueError(f"unexpected KDE bounds in {p1.name}: "
                         f"dur={lb_dur}, def={lb_def}")
    kde_dur = BoundedKDE(df["duration_h"].to_numpy(float), lb_dur, bw_dur)
    kde_def = BoundedKDE(df["energy_deficit"].to_numpy(float), lb_def, bw_def)
    return kde_dur, kde_def, {"bw_dur": bw_dur, "bw_def": bw_def,
                              "source": str(p1)}


# ===========================================================================
# Tail-dependence tests
# ===========================================================================

def bootstrap_lambda_u(u, v, q, n_boot, rng) -> dict:
    n = u.size
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[i] = empirical_lambda_upper(u[idx], v[idx], q)
    vals = vals[np.isfinite(vals)]
    return {"point": float(empirical_lambda_upper(u, v, q)),
            "ci_lo": float(np.percentile(vals, 2.5)),
            "ci_hi": float(np.percentile(vals, 97.5)), "q": q,
            "n_boot": n_boot}

def gaussian_null_tail_test(u, v, B, rng) -> dict:
    """Fit the no-tail Gaussian copula, parametric-bootstrap B catalogues of
    the same n, recompute the SAME lambda_U estimators. Genuine upper-tail
    dependence iff observed q=0.90 estimators (conditional AND log-copula)
    BOTH exceed the Gaussian-null 97.5th pct (one-sided)."""
    g = Gaussian.fit(u, v)
    n = u.size
    qs = (0.90, 0.95)
    obs = {f"cond_{q}": float(empirical_lambda_upper(u, v, q)) for q in qs}
    obs.update({f"log_{q}": float(empirical_lambda_upper_log(u, v, q))
                for q in qs})
    acc = {k: np.empty(B) for k in obs}
    for b in range(B):
        s = g.sample(n, rng)
        for q in qs:
            acc[f"cond_{q}"][b] = empirical_lambda_upper(s[:, 0], s[:, 1], q)
            acc[f"log_{q}"][b] = empirical_lambda_upper_log(s[:, 0], s[:, 1], q)
    bands = {}
    for k, arr in acc.items():
        a = arr[np.isfinite(arr)]
        lo, med, hi = np.nanpercentile(a, [2.5, 50, 97.5])
        bands[k] = {"lo": float(lo), "med": float(med), "hi": float(hi),
                    "obs": obs[k], "obs_exceeds_hi": bool(obs[k] > hi)}
    present = (bands["cond_0.9"]["obs_exceeds_hi"]
               and bands["log_0.9"]["obs_exceeds_hi"])
    return {"gaussian_rho": float(g.param), "B": B, "bands": bands,
            "tail_dependence_present": bool(present),
            "_null_cond_0.9": acc["cond_0.9"]}



def run_phase3(outdir: Path) -> None:

    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    per_tau = {}

    for tau in available_taus():
        df = load_catalogue(tau)
        dur = df["duration_h"].to_numpy(float)
        defi = df["energy_deficit"].to_numpy(float)
        kde_dur, kde_def, mspec = load_kde_marginals(tau, df)

        # duration_h is INTEGER-hour discrete with heavy ties (e.g. ~49 events
        # at 66 h), so F_KDE(duration) is clumpy, not uniform. Apply the
        # distributional transform: jitter by U(-0.5, 0.5) (kept >= the 48 h
        # floor) so the pseudo-obs are continuous & uniform, consistent with
        # treating duration as a continuous quantity the catalogue rounds to
        # whole hours. Deficit is already continuous -> no jitter.
        jit = rng.uniform(-0.5, 0.5, dur.size)
        dur_pit = np.maximum(dur + jit, DURATION_FLOOR + 1e-6)
        u = np.clip(kde_dur.cdf(dur_pit), EPS, 1 - EPS)
        v = np.clip(kde_def.cdf(defi), EPS, 1 - EPS)
        ks_u = stats.kstest(u, "uniform")
        ks_v = stats.kstest(v, "uniform")
        # PIT through the operative KDE: deficit (continuous) is uniform; the
        # duration u is only approximately uniform -- its KS distance equals the
        # Phase-1 KDE-vs-ECDF gap (~0.13), because the Silverman-bandwidth KDE
        # smooths the multimodal duration and so differs from the true
        # CDF. This residual is the semiparametric cost of using the operative
        # KDE as the marginal. Abort only on an egregious mismatch (KS>0.30)
        # that would signal a genuine bug, not this expected smoothing bias.

        for nm, ks in (("duration_u", ks_u), ("deficit_v", ks_v)):
            if ks.statistic > 0.30:
                raise RuntimeError(
                    f"tau={tau}: PIT {nm} KS stat {ks.statistic:.3f} > 0.30 "
                    f"-> genuine marginal mismatch / bug. Aborting.")

        sp = stats.spearmanr(dur, defi)
        kt = stats.kendalltau(dur, defi)
        n = len(df)

        # fit all seven
        results = {}
        for fam, Cls in FAMILIES.items():
            cop = Cls.fit(u, v)
            ll = cop.loglik(u, v)
            k = cop.n_param
            pl = [float(p) for p in cop.params_list()]
            results[fam] = {"family": fam, "params": pl, "param": pl[0],
                            "n_param": int(k), "loglik": float(ll),
                            "aic": float(2.0 * k - 2.0 * ll),
                            "bic": float(k * np.log(n) - 2.0 * ll),
                            "model_tau": float(cop.kendall_tau()),
                            "model_lambda_U": float(cop.lambda_upper()),
                            "model_lambda_L": float(cop.lambda_lower())}

        best_overall = min(results, key=lambda k: results[k]["aic"])
        best_aic = results[best_overall]["aic"]
        ties = sorted(k for k in results
                      if results[k]["aic"] - best_aic < DELTA_AIC_TIE)

        lam = {q: bootstrap_lambda_u(u, v, q, N_BOOT, rng) for q in (0.90, 0.95)}
        null_test = gaussian_null_tail_test(u, v, NULL_BOOT, rng)
        tail_present = null_test["tail_dependence_present"]
        bc = null_test["bands"]["cond_0.9"]
        bl = null_test["bands"]["log_0.9"]
        underpowered = n < 100

        if tail_present:
            cand = {k: results[k] for k in UPPER_TAIL_FAMILIES}
            chosen = min(cand, key=lambda k: cand[k]["aic"])
            rule = (f"GENUINE upper-tail dependence: observed lambda_U(0.90) "
                    f"cond={bc['obs']:.3f}, logcop={bl['obs']:.3f} BOTH exceed "
                    f"Gaussian-null 97.5% ({bc['hi']:.3f}/{bl['hi']:.3f}, "
                    f"B={NULL_BOOT}); chose best-AIC tail family "
                    f"{UPPER_TAIL_FAMILIES} -> '{chosen}'. Best overall AIC was "
                    f"'{best_overall}'.")
        else:
            chosen = best_overall
            rule = (f"NO genuine upper-tail dependence: observed lambda_U(0.90) "
                    f"cond={bc['obs']:.3f} within Gaussian-null 95% "
                    f"[{bc['lo']:.3f},{bc['hi']:.3f}] (median {bc['med']:.3f}, "
                    f"B={NULL_BOOT}); finite-sample artefact of the biased "
                    f"estimator. Chose best-AIC overall -> '{chosen}'.")
        if underpowered:
            rule += (f" NOTE: n={n} (<100) -> the tail-test is UNDERPOWERED; "
                     f"tail verdict reported but not over-claimed.")

        per_tau[tau] = {
            "tau": float(tau), "theta_value": float(df["theta_value"].iloc[0]),
            "n_events": n, "u": u, "v": v,
            "marginal_spec": mspec, "pit_ks": {"u": ks_u, "v": ks_v},
            "spearman": sp, "kendall": kt, "results": results,
            "best_overall": best_overall, "ties": ties, "lam": lam,
            "null_test": null_test, "tail_present": tail_present,
            "underpowered": underpowered, "chosen": chosen, "rule": rule}
        _write_json_p3(outdir, per_tau[tau])

    console_summary_p3(per_tau)

def _write_json_p3(outdir, e) -> None:
    tag = f"{int(round(e['tau'] * 100)):02d}"
    nt = {k: v for k, v in e["null_test"].items() if not k.startswith("_")}
    table = {f: {"aic": r["aic"], "bic": r["bic"], "params": r["params"],
                 "model_tau": r["model_tau"],
                 "model_lambda_U": r["model_lambda_U"],
                 "model_lambda_L": r["model_lambda_L"]}
             for f, r in e["results"].items()}
    ch = e["results"][e["chosen"]]
    params_blob = {
        "tau": e["tau"], "theta_value": e["theta_value"],
        "n_events": e["n_events"],
        "family": e["chosen"], "params": ch["params"], "param": ch["param"],
        "model_tau": ch["model_tau"], "model_lambda_U": ch["model_lambda_U"],
        "model_lambda_L": ch["model_lambda_L"],
        "selection_rule": e["rule"],
        "tail_dependence_present": e["tail_present"],
        "tail_test_underpowered": e["underpowered"],
        "marginal_pit": {
            "method": "phase1 operative bounded-KDE (F = KDE CDF)",
            "duration_bandwidth": e["marginal_spec"]["bw_dur"],
            "deficit_bandwidth": e["marginal_spec"]["bw_def"],
            "source": e["marginal_spec"]["source"],
            "note": ("copula fit on KDE-PIT pseudo-obs; the SAME KDE F^-1 maps "
                     "copula draws back in Phase 4/5 (internally consistent).")},
        "empirical_dependence": {
            "spearman_rho": float(e["spearman"].statistic),
            "kendall_tau": float(e["kendall"].statistic)},
        "candidate_aic_table": table,
        "gaussian_null_tail_test": nt,
        "provenance": {"seed": SEED, "null_boot": NULL_BOOT,
                       "loader": "catalogue_io.load_catalogue",
                       "copula_module": "event_copula",
                       "stats_file": f"copula_stats_tau{tag}.json"}}
    with open(outdir / f"copula_params_tau{tag}.json", "w") as fh:
        json.dump(params_blob, fh, indent=2)

    stats_blob = {
        "tau": e["tau"], "theta_value": e["theta_value"], "n_events": e["n_events"],
        "seed": SEED,
        "pit_uniform_ks": {
            "duration_u": {"stat": float(e["pit_ks"]["u"].statistic),
                           "p": float(e["pit_ks"]["u"].pvalue)},
            "deficit_v": {"stat": float(e["pit_ks"]["v"].statistic),
                          "p": float(e["pit_ks"]["v"].pvalue)}},
        "empirical_dependence": {
            "spearman_rho": float(e["spearman"].statistic),
            "spearman_p": float(e["spearman"].pvalue),
            "kendall_tau": float(e["kendall"].statistic),
            "kendall_p": float(e["kendall"].pvalue),
            "lambda_U_conditional": {str(q): e["lam"][q] for q in e["lam"]}},
        "copulas": e["results"],
        "selection": {"chosen": e["chosen"], "best_aic_overall": e["best_overall"],
                      "tie_within_2": e["ties"], "rule": e["rule"]},
        "gaussian_null_tail_test": nt}
    with open(outdir / f"copula_stats_tau{tag}.json", "w") as fh:
        json.dump(stats_blob, fh, indent=2)

def console_summary_p3(per_tau) -> None:
    print("=" * 92)
    print("PHASE 3 -- (duration, energy_deficit) copula  [PIT via Phase-1 KDE marginals]")
    print("=" * 92)
    print(f"{'tau':>5}{'n':>5}  {'chosen':<16}{'param':>9}{'tau_K':>7}"
          f"{'lU':>6}{'lL':>6}  tail-verdict")
    for tau in sorted(per_tau, reverse=True):
        e = per_tau[tau]
        r = e["results"][e["chosen"]]
        ps = ",".join(f"{p:.3f}" for p in r["params"])
        verdict = ("TAILdep" if e["tail_present"] else "no-tail")
        if e["underpowered"]:
            verdict += "(underpwr)"
        print(f"{tau:>5.2f}{e['n_events']:>5d}  {e['chosen']:<16}"
              f"{ps:>9}{r['model_tau']:>7.3f}{r['model_lambda_U']:>6.2f}"
              f"{r['model_lambda_L']:>6.2f}  {verdict}")
    print("-" * 92)


# ===========================================================================
# ENTRY POINT
# ===========================================================================
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Characterization fits: phase1 marginals -> phase2 arrivals "
                    "-> phase3 copula (in order).")
    ap.add_argument("--phase", choices=["all", "1", "2", "3"], default="all",
                    help="run all phases in order (default), or a single phase. "
                         "Phase 3 requires Phase-1 outputs already on disk.")

    args = ap.parse_args()
    if args.phase in ("all", "1"):
        run_phase1(CHAR_DIR / "phase1")
    if args.phase in ("all", "2"):
        run_phase2(CHAR_DIR / "phase2")
    if args.phase in ("all", "3"):
        run_phase3(CHAR_DIR / "phase3")


if __name__ == "__main__":
    main()
