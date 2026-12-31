# afrisar-collocation-uq

**Real tropical forest plot geolocation error propagation and leave-one-plot-out (LOPO) conformal biomass uncertainty using NASA AfriSAR Gabon (2016) field-measured plots.**

## Real Data Sources (NASA ORNL DAAC)

1. **AfriSAR Gabon 4-Site Plot Summary (`AfriSAR_AGB_Maps_PlotDetails.csv`, public):**
   DOI: `https://doi.org/10.3334/ORNLDAAC/1681`
   - **40 real tropical forest plots**, **62.5 ha**, **23,215 field-measured stems** across **Mondah**, **Lopé**, **Rabi**, and **Mabounie** (Gabon).
2. **AfriSAR Mondah Individual-Tree & Original GPS Dataset (`AfriSAR_Mondah_Field_Data_1580`, Earthdata login):**
   DOI: `https://doi.org/10.3334/ORNLDAAC/1580`
   - Nearly 6,700 individual trees with `x, y` UTM stem coordinates, DBH, measured height, wood specific gravity, and Chave (2014) AGB across 15 1-ha plots.
   - `Mondah_Field_Data_OrigCoords.csv` preserves the original uncorrected sub-canopy field GPS coordinates and receiver precision values.

## Gabon 4-Site Field Plot Summary (Verified Public Data)

| Site | Plots | Total Area [ha] | Total Stems | Mean AGB [Mg/ha] | Range [Mg/ha] |
|---|---:|---:|---:|---:|---:|
| **Mondah** | 15 | 15.0 | 4,050 | 97.3 | 2.0 to 264.5 |
| **Lope** | 12 | 10.5 | 3,140 | 201.9 | 0.0 to 369.6 |
| **Rabi** | 1 | 25.0 | 11,601 | 314.3 | 314.3 |
| **Mabounie** | 12 | 12.0 | 4,424 | 350.0 | 175.1 to 526.1 |

## Method

Instead of smoothing coarse rasters, `src/afrisar_uq/core.py` shifts real square plot windows (`25 x 25 m` / `0.0625 ha` and `50 x 50 m` / `0.25 ha`) directly over **real mapped tropical tree stems** (`x, y, m_agb`), strictly inside each 1-ha plot's interior margin to prevent edge-truncation bias. Uncertainty bounds are calibrated via **leave-one-plot-out (LOPO) split conformal prediction** (`90%` target coverage).

## Quickstart

```bash
PYTHONPATH=src pytest -q
PYTHONPATH=src python3 scripts/run_analysis.py
PYTHONPATH=src python3 scripts/make_figures.py
```

Raw downloads in `data/raw/` are excluded via `.gitignore` and never redistributed.

## Status

- Public 40-plot summary table and `fig1_gabon_4site_biomass.png`: **Complete**
- Individual-tree stem-shift & original-GPS-precision run (`Mondah_Field_Data_1580`): **Waiting on Earthdata Login 10-minute temporary lock cooldown** (`eminent337`) so `AfriSAR_Mondah_Field_Data_1580.zip` and `AfriSAR_AGB_Maps_1681.zip` can be downloaded cleanly in one browser step.
