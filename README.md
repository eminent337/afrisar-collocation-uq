# afrisar-collocation-uq

**Real tropical forest plot geolocation error propagation, field-to-map validation, airborne LVIS LiDAR + L-band PolInSAR ablation, and leave-one-plot-out (LOPO) split conformal uncertainty using NASA AfriSAR Gabon (2016) data.**

## Real Data Sources (NASA ORNL DAAC)

1. **AfriSAR Mondah Individual-Tree & Original GPS Dataset (`ORNL DAAC 1580`):**
   `https://doi.org/10.3334/ORNLDAAC/1580`
   - **6,632 valid live stems** with UTM `x, y` coordinates, DBH, height, wood specific gravity, and Chave (2014) AGB across **15 1-ha plots** in Mondah Forest, Gabon.
   - **375 original under-canopy field GPS fixes** (`Mondah_Field_Data_OrigCoords.csv`).
   - *Note:* `ORNL DAAC 1580` contains all live measured stems (`6,632`), whereas the `ORNL DAAC 1681` synthesis table (`AfriSAR_AGB_Maps_PlotDetails.csv`) reports `4,050` Mondah stems using its harmonized plot-synthesis cutoff.
2. **AfriSAR Gabon 4-Site Plot Summary & `50 m` AGB Maps (`ORNL DAAC 1681`):**
   `https://doi.org/10.3334/ORNLDAAC/1681`
   - **40 real plots**, **62.5 ha**, **23,215 stems** across **Mondah**, **Lope**, **Rabi**, and **Mabounie** (`159,006` valid `50 m` map pixels).
3. **Airborne LVIS LiDAR (`ORNL DAAC 1775`, `25 m`):** `RH98`, `RH50`, `canopy_cover`, `total_PAI`.
4. **L-Band PolInSAR / NISAR-Precursor Radar (`ORNL DAAC 1601`):** cross-pol HV backscatter, PolInSAR canopy height, and canopy height uncertainty.

## Key Verified Results

### 1. Measured Under-Canopy Field GPS Precision (Mondah, `n = 375` fixes)

| Median [m] | Mean [m] | 90th Percentile [m] | Max [m] |
|---:|---:|---:|---:|
| **4.0** | **4.41** | **8.0** | **9.0** |

### 2. Multi-Scale Plot-Shift Error on Real Stem Maps (`6,632` Live Trees, `3,000` Draws/Bin)

| Plot Size | `sigma` [m] | RMSE [Mg/ha] | MAE [Mg/ha] | Rel. RMSE [%] | 90% Conformal HW | Marginal LOPO Cov | Clip [%] |
|---|---:|---:|---:|---:|---:|---:|---:|
| **25 x 25 m (0.0625 ha)** | 2.0 | 76.63 | 20.04 | 71.6% | +/-38.51 | 89.3% | 0.00% |
| **25 x 25 m (0.0625 ha)** | **4.0** | **102.51** | **32.31** | **95.8%** | **+/-67.97** | **89.2%** | **0.10%** |
| **25 x 25 m (0.0625 ha)** | 6.0 | 113.27 | 41.46 | 105.9% | +/-92.64 | 89.4% | 2.23% |
| **25 x 25 m (0.0625 ha)** | 8.0 | 123.11 | 48.73 | 115.1% | +/-116.07 | 89.7% | 12.20% |
| **25 x 25 m (0.0625 ha)** | 10.0 | 135.00 | 54.83 | 126.2% | +/-128.56 | 89.7% | 25.53% |
| **50 x 50 m (0.25 ha)** | 2.0 | 23.59 | 7.83 | 20.9% | +/-19.81 | 89.4% | 0.00% |
| **50 x 50 m (0.25 ha)** | **4.0** | **39.00** | **14.32** | **34.6%** | **+/-32.39** | **89.2%** | **0.10%** |
| **50 x 50 m (0.25 ha)** | 6.0 | 48.38 | 19.43 | 42.9% | +/-42.81 | 89.4% | 2.23% |
| **50 x 50 m (0.25 ha)** | 8.0 | 54.96 | 23.49 | 48.7% | +/-57.59 | 89.6% | 12.20% |
| **50 x 50 m (0.25 ha)** | 10.0 | 62.38 | 28.22 | 55.3% | +/-74.35 | 89.5% | 25.53% |

*Caveats:*
- Draws are clamped to `+/-15 m` (`1.5 x max(sigma)`) to remain inside each 1-ha plot boundary. The headline `4.0 m` finding is virtually unclipped (`0.10%`); values at `8.0 m` (`12.2%`) and `10.0 m` (`25.5%`) underestimate unclipped Gaussian tails.
- LOPO split conformal coverage is **marginal** (pooled across heterogeneous plots, `2-264 Mg/ha`), not guaranteed conditionally for every individual plot.

### 3. Mondah Field Plots vs. `Mondah_AGB_50m.tif`

| Scale | Matched | RMSE [Mg/ha] | MAE [Mg/ha] | Bias [Mg/ha] | R^2 |
|---|---:|---:|---:|---:|---:|
| **1.0 ha** | 14/15 plots | 64.53 | 48.67 | +32.19 | **0.461** |
| **0.25 ha** | 56/60 subplots | 95.79 | 70.47 | +30.72 | **0.372** |

*(1 plot and 4 subplots fall on raster nodata edges and are excluded.)*

### 4. Multi-Sensor Ablation (Strict LOPO, `0.25 ha`)

| Sensor Set | Model | Plots | Subplots | R^2 | RMSE | MAE | 90% Conformal HW | Marginal Cov |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **PolInSAR Radar Only** | Ridge | 14 | 56 | 0.196 | 108.40 | 79.93 | +/-143.76 | 91.1% |
| **LVIS LiDAR Only** | RF | 13 | 52 | 0.747 | 63.72 | 37.56 | +/-120.46 | 90.4% |
| **LVIS + PolInSAR Fusion** | RF | 12 | 48 | 0.749 | 64.20 | 39.97 | +/-111.06 | 89.6% |

*Honest note:* On `n = 12-13` Mondah plots, adding PolInSAR to LVIS LiDAR does **not** yield a meaningful accuracy gain (`R^2 0.749 vs. 0.747`, `RMSE 64.20 vs. 63.72`). No significance test supports claiming fusion superiority on this small sample; the smaller conformal width (`+/-111.1 vs. +/-120.5`) is observed on the overlapping `n = 12` subset.

### 5. Clean-Train / Shifted-Test LOPO Stress Test (`0.25 ha`, Ridge)

Models are fitted strictly on unshifted (`0 m`) training plots and evaluated only on GPS-shifted held-out test plots:

| Test `sigma` [m] | LVIS LiDAR Only `R^2` (RMSE) | LVIS + PolInSAR `R^2` (RMSE) | PolInSAR Only `R^2` (RMSE) |
|---:|---:|---:|---:|
| **0.0** | **0.742** (64.42) | 0.706 (69.40) | 0.196 (108.40) |
| **4.0** | **0.739** (64.74) | 0.703 (69.75) | 0.206 (107.71) |
| **8.0** | **0.720** (67.05) | 0.681 (72.32) | 0.212 (107.32) |
| **15.0** | **0.667** (73.02) | 0.618 (78.95) | 0.167 (110.34) |
| **25.0** | **0.584** (81.65) | 0.526 (88.04) | 0.128 (112.89) |

## Quickstart

```bash
PYTHONPATH=src pytest -q
PYTHONPATH=src python3 scripts/run_analysis.py
PYTHONPATH=src python3 scripts/validate_agb_maps.py
PYTHONPATH=src python3 scripts/run_multimodal_fusion.py
PYTHONPATH=src:scripts python3 scripts/run_shift_stress_fast.py
```

Raw NASA downloads (`data/raw/`) are excluded via `.gitignore` and never redistributed.
