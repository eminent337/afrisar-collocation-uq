# afrisar-collocation-uq

**Real tropical forest plot geolocation error propagation and leave-one-plot-out (LOPO) conformal biomass uncertainty using NASA AfriSAR Gabon (2016) field-measured plots and individual tree stem maps.**

## Real Data Sources (NASA ORNL DAAC)

1. **AfriSAR Mondah Individual-Tree & Original GPS Dataset (`ORNL DAAC 1580`):**
   `https://doi.org/10.3334/ORNLDAAC/1580`
   - **6,632 valid live tropical trees** with exact UTM `x, y` stem coordinates, DBH, measured height, wood specific gravity, and Chave (2014) AGB across **15 1-ha plots** in Mondah Forest, Gabon.
   - **375 original under-canopy field GPS fixes** (`Mondah_Field_Data_OrigCoords.csv`) with receiver precision estimates.
2. **AfriSAR Gabon 4-Site Plot Summary & AGB Maps (`ORNL DAAC 1681`):**
   `https://doi.org/10.3334/ORNLDAAC/1681`
   - **40 real tropical forest plots**, **62.5 ha**, **23,215 field-measured stems** across **Mondah**, **Lope**, **Rabi**, and **Mabounie** (Gabon).

## Key Verified Results

### 1. Real Under-Canopy Field GPS Precision (Mondah, `n = 375` fixes)

| Median Precision [m] | Mean Precision [m] | 90th Percentile [m] | Max [m] |
|---:|---:|---:|---:|
| **4.0 m** | **4.41 m** | **8.0 m** | **9.0 m** |

### 2. Multi-Scale Plot-Shift Error on Real Stem Maps (`6,632` Live Trees, `3,000` Draws/Bin)

| Plot Size | Geolocation `1-sigma` [m] | Mean True AGB [Mg/ha] | AGB RMSE [Mg/ha] | AGB MAE [Mg/ha] | Relative RMSE [%] | 90% Conformal HW [+/- Mg/ha] | Actual LOPO Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| **25 x 25 m (0.0625 ha)** | 2.0 | 106.99 | 76.63 | 20.04 | **71.6%** | +/-38.51 | 89.3% |
| **25 x 25 m (0.0625 ha)** | **4.0** *(median GPS)* | 106.99 | **102.51** | **32.31** | **95.8%** | **+/-67.97** | **89.2%** |
| **25 x 25 m (0.0625 ha)** | 6.0 | 106.99 | 113.27 | 41.46 | 105.9% | +/-92.64 | 89.4% |
| **25 x 25 m (0.0625 ha)** | 8.0 | 106.99 | 123.11 | 48.73 | 115.1% | +/-116.07 | 89.7% |
| **25 x 25 m (0.0625 ha)** | 10.0 | 106.99 | 135.00 | 54.83 | **126.2%** | +/-128.56 | 89.7% |
| **50 x 50 m (0.25 ha)** | 2.0 | 112.81 | 23.59 | 7.83 | **20.9%** | +/-19.81 | 89.4% |
| **50 x 50 m (0.25 ha)** | **4.0** *(median GPS)* | 112.81 | **39.00** | **14.32** | **34.6%** | **+/-32.39** | **89.2%** |
| **50 x 50 m (0.25 ha)** | 6.0 | 112.81 | 48.38 | 19.43 | 42.9% | +/-42.81 | 89.4% |
| **50 x 50 m (0.25 ha)** | 8.0 | 112.81 | 54.96 | 23.49 | 48.7% | +/-57.59 | 89.6% |
| **50 x 50 m (0.25 ha)** | 10.0 | 112.81 | 62.38 | 28.22 | **55.3%** | +/-74.35 | 89.5% |

### 3. Main Takeaway

At the **actual median under-canopy field GPS precision measured in Mondah Forest (`4.0 m`)**, plot-center geolocation error causes **`95.8%` relative AGB RMSE (`102.5 Mg/ha`) on small `0.0625 ha` plots** versus **`34.6%` (`39.0 Mg/ha`) on `0.25 ha` plots** — a **`2.8x` reduction in relative error** from plot-size averaging alone. Leave-one-plot-out split conformal bounds hit **`89.2%` to `89.7%` actual coverage** across every scale and error level (`90%` target).

## Gabon 4-Site Context (`n = 40` Real Plots, `62.5 ha`, `23,215` Stems)

| Site | Plots | Area [ha] | Stems | Mean AGB [Mg/ha] | Range [Mg/ha] |
|---|---:|---:|---:|---:|---:|
| **Mondah** | 15 | 15.0 | 4,050 | 97.3 | 2.0 to 264.5 |
| **Lope** | 12 | 10.5 | 3,140 | 201.9 | 0.0 to 369.6 |
| **Rabi** | 1 | 25.0 | 11,601 | 314.3 | 314.3 |
| **Mabounie** | 12 | 12.0 | 4,424 | 350.0 | 175.1 to 526.1 |

## Figures (300 dpi)

- `outputs/figures/fig1_gabon_4site_biomass.png`
- `outputs/figures/fig2_mondah_multiscale_shift_error.png`
- `outputs/figures/fig3_conformal_lopo_bounds.png`

## Quickstart

```bash
PYTHONPATH=src pytest -q
PYTHONPATH=src python3 scripts/run_analysis.py
PYTHONPATH=src python3 scripts/make_figures.py
```

Raw downloads in `data/raw/` are excluded via `.gitignore` and never redistributed.
