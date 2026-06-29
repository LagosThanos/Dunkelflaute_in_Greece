# Data provenance

## Where the public pipeline begins

This public release begins from **calibrated capacity-factor (CF) series**. It
does **not** include the upstream calibration step, because that step depends on
proprietary observational data that cannot be redistributed.

## Proprietary data excluded: DIEM

The upstream calibration of the ERA5-derived capacity factors was performed by
empirical quantile-mapping against **DIEM** observed
capacity factors. **DIEM data are proprietary and are excluded from this
release.**

As a direct consequence:

- The **calibration step is not reproducible from raw inputs** in this public
  repository. The fitted calibration operators are derived from DIEM and are
  therefore also withheld.
- The public pipeline instead **starts from the already-calibrated CF series**
  provided under `data/`.

## Provided datasets

| Path | Contents | Role |
|---|---|---|
| `data/era5_calibrated_cf/era5_wind_cf_calibrated.parquet`  | ERA5-derived, DIEM-calibrated hourly **wind** CF, Greece, 1940-01-01 07:00 → 2026-04-22 14:00 UTC | Primary input to detection |
| `data/era5_calibrated_cf/era5_solar_cf_calibrated.parquet` | ERA5-derived, DIEM-calibrated hourly **solar** CF, same span | Primary input to detection |
| `data/entso-e_cf/entso-e_cf_wind.parquet`  | ENTSO-E / PECD modelled hourly **wind** CF (365-day no-leap calendar) | Independent comparison dataset |
| `data/entso-e_cf/entso-e_cf_solar.parquet` | ENTSO-E / PECD modelled hourly **solar** CF (same calendar) | Independent comparison dataset |

The calibrated ERA5 CF series are the basis for the headline Greek Dunkelflaute
climatology. The ENTSO-E/PECD series are an independent, openly-derived dataset
retained for cross-comparison; they are normalised against their own
climatological mean and require no proprietary input.

## Reproducible from this release

Starting from the calibrated CF series above, the full downstream pipeline is
reproducible:

1. **Detection** — VMBT (Variable Mean Below Threshold) event detection with a
   48-hour minimum-duration floor.
2. **Energy deficit** — Sequent Peak Algorithm (SPA) maximum cumulative deficit
   per event.
3. **Characterization** — marginal, arrival, and copula fits to the final event
   catalogue.
