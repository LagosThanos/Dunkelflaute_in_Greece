# Dunkelflaute in Greece

*An 86-year climatology and statistical characterization of combined wind–solar energy-drought (Dunkelflaute) events in Greece, derived from a calibrated ERA5 capacity-factor record (1940–2026).*

<!-- Badges: fill in the Zenodo DOI once you cut the first GitHub release. -->
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21041511.svg)](https://doi.org/10.5281/zenodo.21041511)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.9](https://img.shields.io/badge/python-3.9-blue.svg)](https://www.python.org/)

This repository contains the code and data needed to **reproduce the event catalogue and the statistical
characterization** reported in:

> **Dunkelflaute in Greece: An 86-Year Multi-Dataset Characterization of Renewable Energy Droughts**
> *Lagos, Athanasios-Rafail; Hatziargyriou, Nikos D.* (in submission, 2026).
> Citation details will be updated on acceptance — see [`CITATION.cff`](./CITATION.cff).

---

## ⚠️ Read first: where this pipeline starts, and why

This public release begins **from calibrated capacity-factor (CF) data**, not from raw reanalysis.

The calibration step in the full study applies a quantile-mapping transformation on the ERA5 derived wind and solar capacity factor timeseries against **DIEM observational data,
which is proprietary and cannot be redistributed**. That single step is therefore **not reproducible from
this repository** — by design. Everything *downstream* of it is.

What this means in practice:

- The **already-calibrated** ERA5 CF series is provided here (`data/era5_calibrated_cf/`) and is the faithful input to the entire detection and characterization pipeline. You do **not** need DIEM to reproduce any result in the paper that follows from the calibrated series.
- The ENTSO-E PECD CF series (`data/entso-e_cf/`) is included as an independent cross-dataset.
- The calibration code itself, and the DIEM data it consumes, are **intentionally excluded**. See
  [`DATA_PROVENANCE.md`](./DATA_PROVENANCE.md) for the full statement.

If you are looking for "how do I reproduce the calibration?" — you can't from this repo, and that is expected.
The released pipeline is faithful **from the calibrated CF onward**, and every stage below has been verified
to reproduce the published numbers bit-for-bit (integer quantities) or to within ~1e-8 relative (fitted parameters).

---

## What's in here

```
Dunkelflaute_in_Greece/
├── data/
│   ├── era5_calibrated_cf/      # calibrated ERA5 wind & solar CF (the pipeline's starting point)
│   │   ├── era5_wind_cf_calibrated.parquet
│   │   └── era5_solar_cf_calibrated.parquet
│   └── entso-e_cf/              # ENTSO-E PECD wind & solar CF (independent cross-dataset)
│       ├── entso-e_cf_wind.parquet
│       └── entso-e_cf_solar.parquet
├── src/
│   ├── config.py               # single source of truth: constants, paths, dataset config
│   ├── detection.py            # ENTRY POINT 1 — VMBT detection → SPA energy deficit (the catalogue)
│   ├── fitting.py              # ENTRY POINT 2 — marginals → NHPP arrivals → copula (the fits)
│   ├── catalogue_io.py         # catalogue loader
│   ├── bounded_kde.py          # bounded kernel-density estimator (PIT support)
│   ├── event_copula.py         # copula family library (fit + diagnostics)
│   └── seasonal_nhpp.py        # seasonal non-homogeneous Poisson arrival model
├── results/                    # regenerated outputs (catalogue + fits); produced by the scripts
├── requirements.txt            # pinned environment (see below)
├── CITATION.cff                # how to cite this software
├── LICENSE                     # MIT (code)
├── DATA_PROVENANCE.md          # DIEM-proprietary boundary, data sources & licensing
└── README.md
```



## Installation

The published results were produced with **Python 3.9** and the exact package versions pinned in [`requirements.txt`](./requirements.txt). Matching them is what guarantees the optimizer outputs reproduce.

```bash
git clone PLACEHOLDER_REPO_URL
cd Dunkelflaute_in_Greece
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Pinned environment: `python 3.9`, `numpy 2.0.2`, `pandas 2.3.3`, `pyarrow 21.0.0`, `scipy 1.13.1`,
`matplotlib 3.9.4`, `statsmodels 0.14.6`.

---

## Reproducing the results

The pipeline runs in two stages, each a single entry-point script run from the repository root.

### Stage 1 — Event catalogue (`detection.py`)

Builds the combined CF (0.32·wind + 0.68·solar), runs **VMBT** (Variable Mean Below Threshold) detection with a **48-hour minimum-duration floor** across the threshold grid, then quantifies each event's energy deficit with the **SPA** (Sequent Peak Algorithm).

```bash
python src/detection.py
```

Expected ERA5 catalogue sizes (events per detection threshold τ, over the 86.31-year window):

| τ (frac) | 0.50 | 0.45 | 0.40 | 0.35 | 0.30 | 0.25 | 0.20 | ≤0.15 |
|---------:|-----:|-----:|-----:|-----:|-----:|-----:|-----:|------:|
| events   | **675** | 450 | **277** | 123 | **46** | 6 | 1 | 0 |

τ = 0.50 is the canonical threshold. Exposure window: 1940-01-01 → 2026-04-22 (≈ 86.31 years);
combined mean CF ≈ 0.1991.

### Stage 2 — Statistical characterization (`fitting.py`)

Fits, per threshold: **marginals** for event duration and energy deficit (Burr XII / Fisk, selected by
information criterion), the **seasonal NHPP** arrival intensity (truncated Fourier, order selected per τ),
and the **duration–deficit copula** (family selected by AIC, with an upper-tail dependence test).

```bash
python src/fitting.py                
```

Canonical (τ = 0.50) headline fits to expect:

- Duration & deficit marginals: **Burr XII**
- Arrival process: **second-order Fourier NHPP**, mean rate ≈ 7.82 events/yr
- Copula: **Gumbel**, θ ≈ **2.0955**, empirical upper-tail dependence **λ_U(0.90) ≈ 0.662**

A run that matches these numbers (and the per-τ model-selection winners) confirms a faithful reproduction.

---

## Data

Both datasets are hourly capacity factors on a common Greek-fleet basis, stored as Parquet.

- **`era5_calibrated_cf/`** — ERA5-derived wind and solar CF, **calibrated** (see the DIEM boundary above),
  spanning 1940–2026. This is the primary series behind the paper's catalogue.
- **`entso-e_cf/`** — ENTSO-E PECD wind and solar CF, used as an independent cross-dataset.

Fleet mix used to form the combined CF: **0.32 wind / 0.68 solar**. Full provenance, units, and source
attributions are in [`DATA_PROVENANCE.md`](./DATA_PROVENANCE.md).

---

## How to cite

If you use this software or data, please cite **both** the software (via its archived Zenodo record) and
the paper. Machine-readable metadata is in [`CITATION.cff`](./CITATION.cff); GitHub will render a "Cite this
repository" button from it.

Software (Zenodo): *update the DOI once the first release is archived.*
Paper: *in submission — citation will be updated on acceptance.*

---

## License

- **Code** (`src/`): [MIT](./LICENSE).
- **Data** (`data/`): released under **CC-BY-4.0** — please attribute the paper and respect the upstream
  ERA5 / ENTSO-E PECD source terms noted in [`DATA_PROVENANCE.md`](./DATA_PROVENANCE.md).

---

## Contact

Questions or issues: please open an issue on the repository, or contact the corresponding author (see [`CITATION.cff`](./CITATION.cff)).
