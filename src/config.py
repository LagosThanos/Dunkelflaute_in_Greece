"""
Central configuration for the Dunkelflaute_in_Greece pipeline.

The publicly available pipeline begins from the calibrated capacity-factor (CF) series. The
upstream calibration against proprietary DIEM observations is NOT part of this
repository (see ``DATA_PROVENANCE.md``). Everything
downstream of the calibrated CF — VMBT event detection and SPA energy-deficit
quantification — is fully reproducible from the data shipped under ``data/``.

This module is the single source of truth for
* repo-relative paths (the pipeline runs on any machine, from the repo root);
* the public ``DATASETS`` config (ERA5_cal + PECD only — no DIEM); and
* the physical / algorithmic constants shared by detection and SPA
  (fleet mix, the 48 h VMBT floor, and the threshold grid).


CITATION
--------
TODO: add the paper reference here once published.
"""
from pathlib import Path

# Repo root resolved from this file's location (``src/config.py`` -> repo root)
# so the pipeline is independent of the current working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "data"
RESULTS = REPO_ROOT / "results"

# --- characterization stage I/O (deterministic distribution fits) -----------
# The fits begin from the PUBLIC ERA5_cal catalogue produced by the detection +
# SPA stage (results/vmbt_spa_deficit/events_csv/). All repo-relative.
CATALOGUE_DIR = RESULTS / "vmbt_spa_deficit" / "events_csv"   # ERA5_cal per-tau CSVs
DETECTION_META = RESULTS / "vmbt_detection" / "meta.json"     # NHPP exposure window
CHAR_DIR = RESULTS / "characterization"                       # fit outputs

# --- algorithmic constants (UNCHANGED from the published study) -------------
# Fleet mix: combined CF = 0.32 * wind + 0.68 * solar (fractions of rated power).
W_WIND, W_SOLAR = 0.32, 0.68
# Minimum event duration in hours: the VMBT 48 h floor. Every stored event is
# >= 48 h by construction.
W_MIN = 48
# Default maximum window length (hours) = 90 days. Auto-raised at run time only
# if some qualifying window would otherwise be truncated by the cap.
W_MAX_DEFAULT = 2160
# Threshold grid. For each dataset the absolute threshold is
# theta = frac * (that dataset's own combined-CF mean).
FRACS = [0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05]

# --- public datasets (NO DIEM) ----------------------------------------------
# kind="indexed": a parquet whose index is a DatetimeIndex named
# 'timestamp_utc' holding a single CF column (col=None -> take that column).
# ``year_hours`` is the events-per-decade denominator; PECD uses an exact
# 365-day no-leap calendar, ERA5_cal a 365.25-day Julian year.
DATASETS = {
    "ERA5_cal": {
        "kind": "indexed",
        "wind":  DATA / "era5_calibrated_cf" / "era5_wind_cf_calibrated.parquet",
        "solar": DATA / "era5_calibrated_cf" / "era5_solar_cf_calibrated.parquet",
        "wind_col": None,
        "solar_col": None,
        "year_hours": 365.25 * 24,
    },
    "PECD": {
        "kind": "indexed",
        "wind":  DATA / "entso-e_cf" / "entso-e_cf_wind.parquet",
        "solar": DATA / "entso-e_cf" / "entso-e_cf_solar.parquet",
        "wind_col": None,
        "solar_col": None,
        "year_hours": 365.0 * 24,
    },
}
