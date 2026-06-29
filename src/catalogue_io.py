"""
catalogue_io.py : shared, reusable loader for the ERA5_cal VMBT event
catalogue characterization project.

This is the single I/O surface the whole characterization effort sits on.
ERA5_cal ONLY (DIEM / PECD are intentionally out of scope). The
catalogue files under results/vmbt_spa_deficit/events_csv/vmbt_ERA5_cal_frac<NN>.csv
(produced by the detection + SPA stage) are READ-ONLY inputs.

Conventions (locked spec, Session 2):
  * dataset            = ERA5_cal only
  * thresholds         = tau in {0.50, 0.40, 0.30}  (a separate file each)
  * duration_h         = integer hours, left-truncated at 48 h (VMBT floor)
  * energy_deficit     = SPA max integrated severity in CF-hours, on (0, inf)
  * start_time/end_time= tz-aware UTC timestamps

No silent fallbacks: a missing file, a schema mismatch, a wrong dataset, or a
tau that disagrees with the requested threshold all RAISE. Data-quality
issues (NaNs, duplicates, slice_complete == False) are NOT dropped silently,
they are reported via `schema_report` so the caller decides.

Python 3.9 compatible.

The fits in this stage begin from the calibrated-CF catalogue produced by
the detection + SPA pipeline; the upstream DIEM calibration is proprietary and
excluded (see DATA_PROVENANCE.md).

CITATION
--------
TODO: add the paper reference here once published.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd

# Default catalogue location, taken from src/config.py. The public catalogue at
# results/vmbt_spa_deficit/events_csv/ has the identical 14-column schema and
# vmbt_ERA5_cal_frac<NN>.csv filenames as the study's events_final_csv, so only
# the directory changes, the loader's schema gate is unchanged.
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))                   # src/ (this dir) -> import config
from config import CATALOGUE_DIR  # noqa: E402
DEFAULT_EVENTS_DIR = CATALOGUE_DIR

DATASET = "ERA5_cal"

# tau threshold -> catalogue file (ERA5_cal). Only the populated, in-spec
# thresholds are exposed; asking for anything else raises.
TAU_TO_FILE: Dict[float, str] = {
    0.50: "vmbt_ERA5_cal_frac50.csv",
    0.40: "vmbt_ERA5_cal_frac40.csv",
    0.30: "vmbt_ERA5_cal_frac30.csv",
}

# The exact 14-column schema every ERA5_cal file must present, in order.
EXPECTED_COLUMNS: Tuple[str, ...] = (
    "dataset", "tau_frac", "theta_value", "event_id",
    "start_time", "end_time", "start_date", "start_hour",
    "end_date", "end_hour", "duration_h", "window_mean",
    "energy_deficit", "slice_complete",
)

DURATION_FLOOR_H = 48  # VMBT detection floor; duration_h must be >= this


def _resolve_tau(tau: float) -> float:
    """Map a requested tau to the canonical key, tolerating float noise."""
    for k in TAU_TO_FILE:
        if abs(float(tau) - k) < 1e-9:
            return k
    raise KeyError(
        f"tau={tau!r} is not an in-spec ERA5_cal threshold. "
        f"Available: {sorted(TAU_TO_FILE)}."
    )


def load_catalogue(tau: float,
                   events_dir: Optional[Union[str, Path]] = None
                   ) -> pd.DataFrame:
    """Load the ERA5_cal event catalogue for one threshold tau.

    Returns a DataFrame with the full 14-column schema, plus
    UTC `start_time` / `end_time` (datetime64[ns, UTC]) and integer-typed
    `duration_h`. Guarantees the columns the rest of the project relies on
    (`start_time`, `duration_h`, `energy_deficit`, `theta_value`) are present
    and well-typed.

    RAISES on: missing file, schema mismatch, wrong dataset, tau/tau_frac
    disagreement, non-finite duration/deficit, or duration below the 48 h
    floor. Data-quality: (NaNs, duplicates, incomplete slices)
    are left intact for `schema_report` to surface.
    """
    key = _resolve_tau(tau)
    edir = Path(events_dir) if events_dir is not None else DEFAULT_EVENTS_DIR
    csv_path = edir / TAU_TO_FILE[key]
    if not csv_path.exists():
        raise FileNotFoundError(f"Catalogue not found: {csv_path}")

    df = pd.read_csv(csv_path)

    # ---- schema gate --------------------------------------------------
    cols = tuple(df.columns)
    if cols != EXPECTED_COLUMNS:
        raise ValueError(
            f"{csv_path.name} schema mismatch.\n"
            f"  expected ({len(EXPECTED_COLUMNS)}): {EXPECTED_COLUMNS}\n"
            f"  found    ({len(cols)}): {cols}\n"
            f"Refusing to improvise."
        )

    # ---- dataset / threshold consistency ------------------------------
    bad_ds = set(df["dataset"].unique()) - {DATASET}
    if bad_ds:
        raise ValueError(
            f"{csv_path.name} contains non-{DATASET} rows: {sorted(bad_ds)}.")
    uniq_tau = np.unique(np.round(df["tau_frac"].to_numpy(float), 6))
    if uniq_tau.size != 1 or abs(float(uniq_tau[0]) - key) > 1e-6:
        raise ValueError(
            f"{csv_path.name} tau_frac {uniq_tau} disagrees with requested "
            f"tau={key}.")
    uniq_theta = np.unique(np.round(df["theta_value"].to_numpy(float), 9))
    if uniq_theta.size != 1:
        raise ValueError(
            f"{csv_path.name} has multiple theta_value: {uniq_theta}; "
            f"expected one absolute threshold per file.")

    # ---- typing -------------------------------------------------------
    df = df.copy()
    df["start_time"] = pd.to_datetime(df["start_time"], utc=True)
    df["end_time"] = pd.to_datetime(df["end_time"], utc=True)
    df["duration_h"] = df["duration_h"].astype("int64")
    df["window_mean"] = df["window_mean"].astype(float)
    df["energy_deficit"] = df["energy_deficit"].astype(float)
    df["theta_value"] = df["theta_value"].astype(float)

    # ---- hard invariants (raise, never coerce) ------------------------
    if not np.isfinite(df["duration_h"].to_numpy(float)).all():
        raise ValueError(f"{csv_path.name}: non-finite duration_h present.")
    if not np.isfinite(df["energy_deficit"].to_numpy()).all():
        raise ValueError(f"{csv_path.name}: non-finite energy_deficit present.")
    below = df[df["duration_h"] < DURATION_FLOOR_H]
    if len(below):
        raise ValueError(
            f"{csv_path.name}: {len(below)} event(s) with duration_h < "
            f"{DURATION_FLOOR_H} h (VMBT floor). Refusing.")
    if (df["energy_deficit"] <= 0).any():
        raise ValueError(
            f"{csv_path.name}: non-positive energy_deficit present; "
            f"severity must be on (0, inf).")

    return df


def schema_report(df: pd.DataFrame, tau: float) -> dict:
    """Non-destructive data-quality summary for a loaded catalogue.

    Reports counts of NaNs (per column), duplicate event_ids, fully-duplicated
    rows, duplicate start_time stamps, and slice_complete == False rows.
    Nothing is dropped; the caller decides what (if anything) to do.
    """
    key = _resolve_tau(tau)
    nan_by_col = {c: int(df[c].isna().sum())
                  for c in df.columns if int(df[c].isna().sum()) > 0}
    dup_event_id = int(df["event_id"].duplicated().sum())
    dup_full_rows = int(df.duplicated().sum())
    dup_start = int(df["start_time"].duplicated().sum())
    n_incomplete = int((~df["slice_complete"].astype(bool)).sum())
    return {
        "tau": key,
        "n_rows": int(len(df)),
        "theta_value": float(df["theta_value"].iloc[0]),
        "nan_by_column": nan_by_col,
        "n_nan_total": int(sum(nan_by_col.values())),
        "dup_event_id": dup_event_id,
        "dup_full_rows": dup_full_rows,
        "dup_start_time": dup_start,
        "n_slice_incomplete": n_incomplete,
        "clean": bool(not nan_by_col and dup_event_id == 0
                      and dup_full_rows == 0 and n_incomplete == 0),
    }


def available_taus() -> Tuple[float, ...]:
    """In-spec ERA5_cal thresholds, descending (0.50, 0.40, 0.30)."""
    return tuple(sorted(TAU_TO_FILE, reverse=True))


if __name__ == "__main__":
    for t in available_taus():
        d = load_catalogue(t)
        q = schema_report(d, t)
        print(f"tau={t:.2f}  n={len(d):4d}  theta={q['theta_value']:.6f}  "
              f"clean={q['clean']}  span={d['start_time'].min().date()}.."
              f"{d['start_time'].max().date()}")
