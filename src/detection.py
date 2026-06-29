"""
Dunkelflaute event-catalogue stage (entry point 1): VMBT detection -> SPA deficit.

Runs the full detection->deficit catalogue stage in order:

  STAGE 1  VMBT (Variable Mean Below Threshold) detection with the 48 h floor:
           greedy longest-first below-threshold-mean windows on combined CF
           (0.32 wind + 0.68 solar), per dataset, over the tau-fraction grid.
  STAGE 2  Sequent Peak Algorithm maximum cumulative energy deficit per event.


The public pipeline begins from calibrated capacity-factor data; the upstream
DIEM calibration is proprietary and excluded (see DATA_PROVENANCE.md).


CITATION
--------
TODO: add the paper reference here once published.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from config import (DATASETS, FRACS, REPO_ROOT, RESULTS, W_MAX_DEFAULT, W_MIN,
                    W_SOLAR, W_WIND)

# Stage-1 (detection) and Stage-2 (SPA) output directories. Stage 2 reads the
# Stage-1 outputs from DET_DIR on disk (handoff preserved, not in-memory).
DET_DIR = RESULTS / "vmbt_detection"
DET_CSV_DIR = DET_DIR / "events_csv"
SPA_DIR = RESULTS / "vmbt_spa_deficit"
SPA_CSV_DIR = SPA_DIR / "events_csv"


# ===== STAGE 1: VMBT DETECTION (also defines now_iso/sha256_mtime, shared) =====

def now_iso() -> str:
    """Return the current UTC time as an ISO-8601 ``...Z`` string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_mtime(path):
    """Return ``(sha256_hexdigest, mtime_iso_utc)`` for a file.

    Parameters
    ----------
    path : pathlib.Path
        File to hash.

    Returns
    -------
    tuple of (str, str)
        Hex SHA-256 of the file contents and its UTC modification time.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    mt = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
    return h.hexdigest(), mt


def load_series(path, kind, col):
    """Load a single hourly CF series from a parquet file.

    Parameters
    ----------
    path : pathlib.Path
        Parquet file path.
    kind : {"indexed", "column"}
        ``"indexed"``: DatetimeIndex named ``timestamp_utc`` with a single CF
        column. ``"column"``: a ``timestamp_utc`` column plus a named CF column.
    col : str or None
        CF column name. For ``"indexed"`` with ``col=None`` the first (only)
        column is used.

    Returns
    -------
    tuple of (pandas.Series, str)
        The float64 CF series indexed by UTC timestamp (sorted), and the
        resolved column name.
    """
    df = pd.read_parquet(path)
    if kind == "indexed":
        if df.index.name != "timestamp_utc":
            raise SystemExit(f"[STOP] {path.name}: expected index 'timestamp_utc'")
        c = df.columns[0] if col is None else col
        s = df[c].astype("float64")
        s.index = pd.DatetimeIndex(df.index)
    else:
        c = col
        s = df.set_index("timestamp_utc")[c].astype("float64")
        s.index = pd.DatetimeIndex(s.index)
    return s.sort_index(), c


# ===========================================================================
# VMBT detection
# ===========================================================================
def longest_neg_window_len(P, theta, n):
    """Length of the longest contiguous window whose mean is below ``theta``.

    Used to cap the window sweep: no detected event can be longer than this, so
    the sweep starts here rather than at an arbitrary maximum.

    The test ``mean(a[s..e]) < theta`` is ``sum(a - theta) < 0`` over ``[s, e]``,
    i.e. ``B[e+1] < B[s]`` with ``B[i] = P[i] - theta*i``. On ``C = -B`` this is
    the classic "longest interval with ``C[e+1] > C[s]``": keep a stack of
    indices with strictly decreasing ``C`` (candidate left ends), then scan
    right-to-left popping while ``C[j] > C[stack[-1]]``.

    Parameters
    ----------
    P : numpy.ndarray
        Prefix sums of ``a`` with ``P[0] = 0`` (length ``n+1``).
    theta : float
        Absolute CF threshold.
    n : int
        Number of hours in the series.

    Returns
    -------
    int
        Length (in hours) of the longest below-threshold-mean window.
    """
    C = theta * np.arange(n + 1) - P
    stack = []
    for i in range(n + 1):
        if not stack or C[i] < C[stack[-1]]:
            stack.append(i)
    best = 0
    for j in range(n, -1, -1):
        cj = C[j]
        while stack and cj > C[stack[-1]]:
            i = stack.pop()
            if j - i > best:
                best = j - i
    return best


def detect_vmbt_fast(a, theta, w_min=W_MIN, w_max=W_MAX_DEFAULT):
    """Greedy longest-first VMBT detection with claimed-hour dropping.

    For ``w`` from the effective maximum down to ``w_min``, find every length-``w``
    window with mean below ``theta`` that overlaps no already-claimed hour, and
    peel them right-to-left (largest end index first), claiming their hours.

    Parameters
    ----------
    a : array_like
        Combined hourly CF series.
    theta : float
        Absolute threshold (``frac`` * dataset mean).
    w_min, w_max : int
        Minimum (48 h floor) and maximum window length in hours.

    Returns
    -------
    tuple of (list, int)
        List of ``(w, start_idx, end_idx)`` events and the start window length.
    """
    a = np.asarray(a, dtype="float64")
    n = len(a)
    P = np.empty(n + 1)
    P[0] = 0.0
    np.cumsum(a, out=P[1:])
    start_w = min(w_max, longest_neg_window_len(P, theta, n))
    events = []
    if start_w < w_min:
        return events, start_w
    claimed = np.zeros(n, dtype=bool)
    for w in range(start_w, w_min - 1, -1):
        thr = w * theta
        sums = P[w:] - P[:n - w + 1]          # window sums, aligned to t = idx + (w-1)
        below = sums < thr
        if not below.any():
            continue
        # number of already-claimed hours inside each candidate window
        Cc = np.empty(n + 1)
        Cc[0] = 0.0
        np.cumsum(claimed, out=Cc[1:])
        cw = Cc[w:] - Cc[:n - w + 1]
        elig = below & (cw == 0.0)            # below threshold AND overlap-free
        if not elig.any():
            continue
        idx = np.nonzero(elig)[0]
        tvals = idx + (w - 1)                  # strictly increasing end indices
        limit = n
        while True:
            k = int(np.searchsorted(tvals, limit) - 1)   # largest end index < limit
            if k < 0:
                break
            t = int(tvals[k])
            s = t - w + 1
            events.append((w, s, t))
            claimed[s:t + 1] = True            # drop these hours from future windows
            limit = s
    return events, start_w


def detect_vmbt_bruteforce(a, theta, w_min=W_MIN, w_max=W_MAX_DEFAULT):
    """Literal O(n^2) transcription of the spec algorithm (verification only).

    Parameters mirror :func:`detect_vmbt_fast`. Returns the list of
    ``(w, start_idx, end_idx)`` events. Slow; used by :func:`_selftest`.
    """
    a = np.asarray(a, dtype="float64")
    n = len(a)
    claimed = np.zeros(n, dtype=bool)
    events = []
    for w in range(w_max, w_min - 1, -1):
        while True:
            best_t = -1
            for t in range(n - 1, w - 2, -1):
                s = t - w + 1
                if claimed[s:t + 1].any():
                    continue
                if a[s:t + 1].mean() < theta:
                    best_t = t
                    break          # largest t (scanning descending)
            if best_t < 0:
                break
            t = best_t
            s = t - w + 1
            events.append((w, s, t))
            claimed[s:t + 1] = True
    return events


def _selftest():
    """Assert the fast detector matches brute force on 40 random cases.

    A correctness guard for the vectorised :func:`detect_vmbt_fast`; uses a
    fixed RNG seed so it is fully deterministic and has no effect on outputs.
    """
    rng = np.random.default_rng(7)
    for trial in range(40):
        n = rng.integers(120, 400)
        a = rng.random(n)
        theta = float(rng.uniform(0.3, 0.7))
        wmax = int(rng.integers(60, 130))
        wmin = 48
        fast, _ = detect_vmbt_fast(a, theta, wmin, wmax)
        slow = detect_vmbt_bruteforce(a, theta, wmin, wmax)
        fs = sorted((s, e) for (w, s, e) in fast)
        ss = sorted((s, e) for (w, s, e) in slow)
        if fs != ss:
            print(f"[SELFTEST FAIL] trial {trial} n={n} theta={theta:.3f} wmax={wmax}")
            print(" fast:", fs)
            print(" slow:", ss)
            raise SystemExit("selftest mismatch")
    print("[SELFTEST] fast detector == brute-force on 40 random cases (incl. tie cases). OK")


# ===========================================================================
# MAIN
# ===========================================================================
def build_combined():
    """Build the combined CF series for every configured dataset.

    Combined CF = ``W_WIND * wind + W_SOLAR * solar`` on the inner-join of the
    two technologies' hourly UTC indices.

    Returns
    -------
    tuple of (dict, dict, dict)
        ``combined[ds]`` (pandas.Series), ``info[ds]`` (summary stats), and
        ``src_meta`` (per-file SHA-256 + mtime for provenance).
    """
    combined = {}
    info = {}
    src_meta = {}
    for ds, spec in DATASETS.items():
        w, wc = load_series(spec["wind"], spec["kind"], spec["wind_col"])
        s, sc = load_series(spec["solar"], spec["kind"], spec["solar_col"])
        idx = w.index.intersection(s.index)
        idx = idx.sort_values()
        comb = (W_WIND * w.reindex(idx).values + W_SOLAR * s.reindex(idx).values)
        combined[ds] = pd.Series(comb, index=idx, name="cf_comb")
        info[ds] = {
            "n": int(len(idx)), "mean": float(np.mean(comb)),
            "start": str(idx.min()), "end": str(idx.max()),
            "wind_col": wc, "solar_col": sc,
            "n_wind": int(len(w)), "n_solar": int(len(s)),
        }
        for tech, p in (("wind", spec["wind"]), ("solar", spec["solar"])):
            sha, mt = sha256_mtime(p)
            src_meta[f"{ds}_{tech}"] = {
                "path": str(p.relative_to(REPO_ROOT)).replace("\\", "/"),
                "sha256": sha, "mtime_utc": mt}
    return combined, info, src_meta


def run_detection():
    """Run the full detection pipeline and write all outputs."""
    print("=" * 72)
    print("SELF-TEST")
    print("=" * 72)
    _selftest()

    DET_DIR.mkdir(parents=True, exist_ok=True)
    DET_CSV_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 72)
    print("STEP 1 - COMBINED CF PER DATASET (w_wind=0.32, w_solar=0.68)")
    print("=" * 72)
    combined, info, src_meta = build_combined()
    for ds in DATASETS:
        i = info[ds]
        print(f"  {ds:9s} n={i['n']:>8,}  mean={i['mean']:.5f}  "
              f"{i['start']} -> {i['end']}")

    # ---- STEP 2: thresholds (per-dataset fractions of own mean) -----------
    print("\n" + "=" * 72)
    print("STEP 2 - THRESHOLDS (frac * own combined mean)")
    print("=" * 72)
    thetas = {ds: {f: f * info[ds]["mean"] for f in FRACS} for ds in DATASETS}
    for ds in DATASETS:
        line = "  ".join(f"{f:.2f}:{thetas[ds][f]:.4f}" for f in FRACS)
        print(f"  {ds:9s} {line}")

    # ---- STEP 3: detection (two-pass W_MAX cap handling) ------------------
    print("\n" + "=" * 72)
    print("STEP 3 - VMBT DETECTION")
    print("=" * 72)

    # First, find the longest qualifying window over all datasets/thresholds so
    # the W_MAX cap never artificially truncates an event.
    cap_binding = {}            # (ds, frac) -> did an event hit the DEFAULT cap?
    longest_possible = {}
    for ds in DATASETS:
        a = combined[ds].values
        n = len(a)
        P = np.empty(n + 1); P[0] = 0.0; np.cumsum(a, out=P[1:])
        for f in FRACS:
            lp = longest_neg_window_len(P, thetas[ds][f], n)
            longest_possible[(ds, f)] = int(min(lp, n))

    max_possible = max(longest_possible.values())
    cap_would_bind_default = max_possible >= W_MAX_DEFAULT
    if cap_would_bind_default:
        w_max_used = int(max_possible)         # >= longest qualifying window
        print(f"  [W_MAX] default {W_MAX_DEFAULT} h would bind "
              f"(longest qualifying window = {max_possible} h). "
              f"Raising W_MAX to {w_max_used} h and (re)running so no event is cap-limited.")
    else:
        w_max_used = W_MAX_DEFAULT
        print(f"  [W_MAX] default {W_MAX_DEFAULT} h does NOT bind "
              f"(longest qualifying window over all datasets/thresholds = {max_possible} h).")

    rows = []
    per_ds_frac_stats = {}
    for ds in DATASETS:
        a = combined[ds].values
        idx = combined[ds].index
        P = np.empty(len(a) + 1); P[0] = 0.0; np.cumsum(a, out=P[1:])
        for f in FRACS:
            theta = thetas[ds][f]
            evs, start_w = detect_vmbt_fast(a, theta, W_MIN, w_max_used)
            # cap-binding measured against the DEFAULT cap (for the report)
            durs = np.array([w for (w, s, e) in evs], dtype=int) if evs else np.array([], int)
            cap_binding[(ds, f)] = bool((durs == W_MAX_DEFAULT).any())
            # event_id assigned by ascending start index (deterministic)
            evs_sorted = sorted(evs, key=lambda x: x[1])
            for eid, (w, s, e) in enumerate(evs_sorted, start=1):
                st = idx[s]; en = idx[e]
                wmean = float((P[e + 1] - P[s]) / w)   # mean CF over the event
                rows.append({
                    "dataset": ds, "tau_frac": f, "theta_value": theta,
                    "event_id": eid,
                    "start_time": st, "end_time": en,
                    "start_date": st.date().isoformat(), "start_hour": int(st.hour),
                    "end_date": en.date().isoformat(), "end_hour": int(en.hour),
                    "duration_h": int(w), "window_mean": wmean,
                })
            n_ev = len(evs_sorted)
            tot = int(durs.sum()) if n_ev else 0
            per_ds_frac_stats[(ds, f)] = {
                "theta_value": theta, "n_events": n_ev,
                "total_drought_hours": tot,
                "mean_duration": float(durs.mean()) if n_ev else 0.0,
                "median_duration": float(np.median(durs)) if n_ev else 0.0,
                "max_duration": int(durs.max()) if n_ev else 0,
                "start_w": int(start_w),
            }
            print(f"  {ds:9s} frac={f:.2f} theta={theta:.4f}  n_events={n_ev:>5}  "
                  f"tot_hrs={tot:>7}  max_dur={per_ds_frac_stats[(ds,f)]['max_duration']:>5}"
                  f"{'  [CAP@DEFAULT]' if cap_binding[(ds,f)] else ''}")

    events_df = pd.DataFrame(rows)

    # ---- STEP 4: store events --------------------------------------------
    print("\n" + "=" * 72)
    print("STEP 4 - STORE EVENTS")
    print("=" * 72)
    ev_path = DET_DIR / "vmbt_events.parquet"
    events_df.to_parquet(ev_path, engine="pyarrow", compression="snappy", index=False)
    print(f"  wrote {ev_path.relative_to(REPO_ROOT)}  ({len(events_df):,} events)")
    for ds in DATASETS:
        for f in FRACS:
            sub = events_df[(events_df.dataset == ds) & (events_df.tau_frac == f)]
            cpath = DET_CSV_DIR / f"vmbt_{ds}_frac{int(round(f*100)):02d}.csv"
            sub.to_csv(cpath, index=False)
    print(f"  wrote {len(DATASETS)*len(FRACS)} per-(dataset,tau) CSVs -> {DET_CSV_DIR.relative_to(REPO_ROOT)}/")

    # ---- meta.json --------------------------------------------------------
    meta = {
        "method": "VMBT_multithreshold_greedy_longestfirst_drop",
        "window_convention": "trailing w-term: S_w(t)=mean(a[t-w+1..t]); test sum<w*theta (paper Eq.1)",
        "fleet_weights": {"wind": W_WIND, "solar": W_SOLAR},
        "fracs": FRACS,
        "w_min": W_MIN,
        "w_max_default": W_MAX_DEFAULT,
        "w_max_used": w_max_used,
        "cap_default_would_bind": cap_would_bind_default,
        "longest_qualifying_window_overall_h": int(max_possible),
        "tie_break": "largest end-index t (rightmost); event_id assigned by ascending start_time",
        "claimed_policy": "claimed hours dropped; windows overlapping any claimed hour excluded entirely (no trimming)",
        "datasets": list(DATASETS.keys()),
        "per_dataset": {ds: info[ds] for ds in DATASETS},
        "thetas": {ds: {f"{f:.2f}": thetas[ds][f] for f in FRACS} for ds in DATASETS},
        "cap_binding_default_per_case": {f"{ds}|{f:.2f}": cap_binding[(ds, f)]
                                         for ds in DATASETS for f in FRACS},
        "sources": src_meta,
        "generated_utc": now_iso(),
        "this_script": "vmbt_detect.py",
    }
    (DET_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  wrote {(DET_DIR/'meta.json').relative_to(REPO_ROOT)}")

    # ---- STEP 5: summary report ------------------------------------------
    print("\n" + "=" * 72)
    print("STEP 5 - SUMMARY REPORT")
    print("=" * 72)
    write_detection_summary(events_df, per_ds_frac_stats, info, thetas, cap_binding,
                  cap_would_bind_default, w_max_used, max_possible)
    print("\nDONE.")


def write_detection_summary(events_df, stats, info, thetas, cap_binding,
                  cap_would_bind_default, w_max_used, max_possible):
    """
    Write the Markdown + CSV detection summary.
    """
    csv_rows = []

    for ds in DATASETS:
        i = info[ds]
        csv_rows.append({"section": "combined", "dataset": ds, "tau_frac": "",
                         "metric": "mean", "value": i["mean"]})
        csv_rows.append({"section": "combined", "dataset": ds, "tau_frac": "",
                         "metric": "n_hours", "value": i["n"]})

    pd.DataFrame(csv_rows).to_csv(DET_DIR / "vmbt_summary.csv", index=False)
    print(f"  wrote {(DET_DIR/'vmbt_summary.csv').relative_to(REPO_ROOT)}")




# ===== STAGE 2: SPA ENERGY DEFICIT (consumes Stage-1 outputs from disk) =====

def load_cf(path, kind, col=None):
    """Load a single hourly CF series from a parquet file.

    Parameters
    ----------
    path : pathlib.Path
        Parquet file path.
    kind : {"indexed", "column"}
        Storage layout (see :mod:`config`). ``"indexed"`` uses the DatetimeIndex
        and the first column when ``col`` is None.
    col : str, optional
        CF column name (required for ``"column"`` layout).

    Returns
    -------
    pandas.Series
        Float64 CF series indexed by UTC timestamp, sorted.
    """
    df = pd.read_parquet(path)
    if kind == "indexed":
        c = df.columns[0] if col is None else col
        s = df[c].astype("float64"); s.index = pd.DatetimeIndex(df.index)
    else:
        c = col
        s = df.set_index("timestamp_utc")[c].astype("float64")
        s.index = pd.DatetimeIndex(s.index)
    return s.sort_index()

def build_combined_one(spec):
    """Rebuild a dataset's combined CF series from its config entry.

    Identical construction to the detection step: inner-join wind & solar on
    their common hourly UTC index, then ``W_WIND * wind + W_SOLAR * solar``.

    Parameters
    ----------
    spec : dict
        A ``config.DATASETS`` entry.

    Returns
    -------
    pandas.Series
        Combined CF series named ``cf_comb``.
    """
    w = load_cf(spec["wind"], spec["kind"], spec["wind_col"])
    s = load_cf(spec["solar"], spec["kind"], spec["solar_col"])
    idx = w.index.intersection(s.index).sort_values()
    comb = W_WIND * w.reindex(idx).values + W_SOLAR * s.reindex(idx).values
    return pd.Series(comb, index=idx, name="cf_comb")

def spa_max_deficit(a, theta):
    """Maximum SPA cumulative deficit over an event slice.

    Implements ``ED_t = max(0, ED_{t-1} + (theta - a_t))`` and returns
    ``max_t ED_t``. The running sum accumulates shortfall below ``theta`` and is
    floored at zero (surpluses cannot create "credit"); the maximum it reaches
    is the event's energy deficit.

    Parameters
    ----------
    a : iterable of float
        Combined CF values over the event's inclusive ``[start, end]`` interval.
    theta : float
        The event's absolute VMBT threshold.

    Returns
    -------
    float
        Maximum cumulative deficit in CF-hours (strictly positive for a VMBT
        event, whose interval mean lies below ``theta`` by construction).
    """
    ed = 0.0
    mx = 0.0
    for x in a:
        ed = ed + (theta - x)
        if ed < 0.0:
            ed = 0.0
        elif ed > mx:
            mx = ed
    return mx

def run_spa():
    """Attach SPA energy deficits to the VMBT catalogue and write outputs."""
    SPA_DIR.mkdir(parents=True, exist_ok=True)
    SPA_CSV_DIR.mkdir(parents=True, exist_ok=True)

    events = pd.read_parquet(DET_DIR / "vmbt_events.parquet")
    events["start_time"] = pd.to_datetime(events["start_time"], utc=True)
    events["end_time"] = pd.to_datetime(events["end_time"], utc=True)

    # combined means recorded by the detection run (for the mean-match guard)
    summ = pd.read_csv(DET_DIR / "vmbt_summary.csv")
    cm = summ[(summ.section == "combined") & (summ.metric == "mean")]
    stored_mean = {r.dataset: float(r.value) for r in cm.itertuples()}

    print("=" * 72)
    print("REBUILD COMBINED SERIES (0.32 wind + 0.68 solar) + mean-match assert")
    print("=" * 72)
    combined = {}
    pos = {}       # ds -> {timestamp_ns: position}
    vals = {}      # ds -> float64 array
    mean_match = {}
    # Correctness guard: the combined series rebuilt here must reproduce the
    # mean stored by the detection step, for every CONFIGURED dataset. This is
    # exactly the check the DIEM-free run already exercised.
    for ds, spec in DATASETS.items():
        c = build_combined_one(spec)
        combined[ds] = c
        vals[ds] = c.values.astype("float64")
        pos[ds] = {t: i for i, t in enumerate(c.index.asi8)}
        rebuilt = float(c.mean())
        st = stored_mean[ds]
        ok = bool(np.isclose(rebuilt, st, atol=1e-8, rtol=0))
        mean_match[ds] = {"rebuilt_mean": rebuilt, "stored_mean": st, "match": ok}
        print(f"  {ds:9s} n={len(c):,}  rebuilt_mean={rebuilt:.10f}  stored={st:.10f}  "
              f"match={ok}")
        assert ok, f"[STOP] {ds}: rebuilt combined mean {rebuilt} != vmbt_summary {st}"
    print("  [ASSERT OK] all rebuilt combined means match vmbt_summary.")

    print("\n" + "=" * 72)
    print("SPA MAX ENERGY DEFICIT PER EVENT")
    print("=" * 72)
    deficits = np.empty(len(events), dtype="float64")
    slice_complete = np.empty(len(events), dtype=bool)
    nonpos = []
    incomplete = []
    for k, r in enumerate(events.itertuples()):
        ds = r.dataset
        p = pos[ds]
        sNS = r.start_time.value
        eNS = r.end_time.value
        ps = p.get(sNS); pe = p.get(eNS)
        if ps is None or pe is None:
            raise SystemExit(f"[STOP] event {ds} f={r.tau_frac} id={r.event_id}: "
                             f"start/end not on {ds} index")
        a = vals[ds][ps:pe + 1]                       # the event's CF slice
        n_slice = len(a)
        complete = (n_slice == int(r.duration_h))     # slice length should equal duration
        slice_complete[k] = complete
        if not complete:
            incomplete.append((ds, r.tau_frac, r.event_id, n_slice, int(r.duration_h)))
        ed = spa_max_deficit(a, float(r.theta_value))
        deficits[k] = ed
        if not (ed > 0.0):
            nonpos.append((ds, r.tau_frac, r.event_id, ed))

    out = events.copy()
    out["energy_deficit"] = deficits             # CF-hours
    out["slice_complete"] = slice_complete

    # sanity checks
    if incomplete:
        print(f"  [WARN] {len(incomplete)} events had slice length != duration_h "
              f"(slice_complete=False); first few: {incomplete[:5]}")
    else:
        print("  [OK] every event slice length == duration_h (slice_complete=True for all).")
    if nonpos:
        print(f"  [FLAG] {len(nonpos)} events with energy_deficit <= 0: {nonpos[:5]}")
        raise SystemExit("[STOP] non-positive energy_deficit found - investigate before writing.")
    print(f"  [ASSERT OK] energy_deficit > 0 for all {len(out):,} events.")
    print(f"  deficit range: min={deficits.min():.4f}  max={deficits.max():.4f} CF-hours")

    # ---- write outputs ----------------------------------------------------
    ev_path = SPA_DIR / "vmbt_events_with_deficit.parquet"
    out.to_parquet(ev_path, engine="pyarrow", compression="snappy", index=False)
    print(f"\n  wrote {ev_path.relative_to(REPO_ROOT)} ({len(out):,} rows, "
          f"{out.shape[1]} cols)")
    n_csv = 0
    for ds in DATASETS:
        for f in FRACS:
            sub = out[(out.dataset == ds) & (np.isclose(out.tau_frac, f))]
            sub.to_csv(SPA_CSV_DIR / f"vmbt_{ds}_frac{int(round(f*100)):02d}.csv", index=False)
            n_csv += 1
    print(f"  wrote {n_csv} per-(dataset,tau) CSVs -> {SPA_CSV_DIR.relative_to(REPO_ROOT)}/")

    write_spa_summary(out, mean_match)

    # meta
    src_meta = {}
    for ds, spec in DATASETS.items():
        for tech in ("wind", "solar"):
            p = spec[tech]
            sha, mt = sha256_mtime(p)
            src_meta[f"{ds}_{tech}"] = {"path": str(p.relative_to(REPO_ROOT)).replace("\\", "/"),
                                        "sha256": sha, "mtime_utc": mt}
    sha, mt = sha256_mtime(DET_DIR / "vmbt_events.parquet")
    src_meta["detection_events"] = {"path": str((DET_DIR / "vmbt_events.parquet").relative_to(REPO_ROOT)).replace("\\", "/"),
                                    "sha256": sha, "mtime_utc": mt}
    meta = {
        "method": "Sequent Peak Algorithm max cumulative deficit per VMBT event",
        "spa_recursion": "ED_t = max(0, ED_{t-1} + (theta - a_t)); energy_deficit = max_t ED_t",
        "baseline": "zero-initialised at event's first hour (strictly within event; no carry-in)",
        "theta_source": "per-event VMBT theta_value (tau_frac * dataset mean); NOT re-derived from sub-interval",
        "units": "CF-hours (dimensionless CF x hours; fraction of fleet rated power x hours; NOT MWh)",
        "energy_deficit_definition": "running MAXIMUM of ED_t over inclusive [start,end] (independent of SPA peak/duration convention)",
        "combined_construction": {"weights": {"wind": W_WIND, "solar": W_SOLAR},
                                  "join": "inner-join wind&solar on common hourly UTC index; PECD native no-leap as-is",
                                  "mean_match_vs_vmbt_summary": mean_match},
        "datasets": list(DATASETS.keys()),
        "all_events_positive_deficit": True,
        "sources": src_meta,
        "generated_utc": now_iso(),
        "this_script": "vmbt_spa_deficit.py",
    }
    (SPA_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  wrote meta.json")
    print("\nDONE.")

def write_spa_summary(out, mean_match):
    """Write the CSV SPA deficit summary.

    Dataset iteration is driven by ``config.DATASETS``; this is a report-layer
    concern only and does not affect any numeric column.
    """
    csv_rows = []


    worst_overall = None
    for ds in DATASETS:
        for f in FRACS:
            sub = out[(out.dataset == ds) & (np.isclose(out.tau_frac, f))]
            if len(sub):
                theta = float(sub.theta_value.iloc[0])
                ed = sub.energy_deficit.values
                big = sub.loc[sub.energy_deficit.idxmax()]
                row = (f"| {f:.2f} | {theta:.4f} | {len(sub)} | {ed.mean():.3f} | "
                       f"{np.median(ed):.3f} | {ed.max():.3f} | {big.start_time} | {big.end_time} |")
                if worst_overall is None or float(ed.max()) > worst_overall[0]:
                    worst_overall = (float(ed.max()), ds, f, str(big.start_time),
                                     str(big.end_time), int(big.duration_h))
                csv_rows.append({"dataset": ds, "tau_frac": f, "theta_value": theta,
                                 "n_events": len(sub), "mean_deficit": float(ed.mean()),
                                 "median_deficit": float(np.median(ed)),
                                 "max_deficit": float(ed.max()),
                                 "largest_start": str(big.start_time),
                                 "largest_end": str(big.end_time)})
            else:
                row = (f"| {f:.2f} | - | 0 | - | - | - | - | - |")
                csv_rows.append({"dataset": ds, "tau_frac": f, "theta_value": np.nan,
                                 "n_events": 0, "mean_deficit": np.nan,
                                 "median_deficit": np.nan, "max_deficit": np.nan,
                                 "largest_start": "", "largest_end": ""})

    pd.DataFrame(csv_rows).to_csv(SPA_DIR / "spa_deficit_summary.csv", index=False)
    print("  wrote spa_deficit_summary.csv")


# ===========================================================================
# ENTRY POINT
# ===========================================================================
def main() -> None:
    ap = argparse.ArgumentParser(
        description="VMBT detection -> SPA energy-deficit catalogue stage.")
    ap.add_argument("--stage", choices=["all", "detection", "spa"], default="all",
                    help="run both stages in order (default), or just one. "
                         "'spa' requires Stage-1 outputs already on disk.")
    args = ap.parse_args()
    if args.stage in ("all", "detection"):
        run_detection()
    if args.stage in ("all", "spa"):
        run_spa()


if __name__ == "__main__":
    main()
