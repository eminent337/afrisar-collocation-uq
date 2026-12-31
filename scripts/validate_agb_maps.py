"""Validate real Mondah 1-ha and 0.25-ha field plots against Mondah_AGB_50m.tif,
test map-extraction geolocation shift sensitivity, and compare all 4 Gabon
50 m AGB GeoTIFF distributions against the 40 real field plots.
"""

from __future__ import annotations

import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from afrisar_uq.core import split_conformal_quantile

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TABLES = ROOT / "outputs" / "tables"
FIGS = ROOT / "outputs" / "figures"


def wkt_polygon_centroid(wkt: str) -> tuple[float, float] | None:
    if not isinstance(wkt, str):
        return None
    nums = re.findall(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", wkt)
    if len(nums) < 3:
        return None
    xs = [float(a) for a, _ in nums]
    ys = [float(b) for _, b in nums]
    # Drop closing duplicate vertex if present
    if xs[0] == xs[-1] and ys[0] == ys[-1]:
        xs, ys = xs[:-1], ys[:-1]
    return float(np.mean(xs)), float(np.mean(ys))


def sample_raster_box(src: rasterio.DatasetReader, x: float, y: float, half_m: float) -> float:
    row_min, col_min = src.index(x - half_m, y + half_m)
    row_max, col_max = src.index(x + half_m, y - half_m)
    r0 = max(0, min(row_min, row_max))
    r1 = min(src.height, max(row_min, row_max) + 1)
    c0 = max(0, min(col_min, col_max))
    c1 = min(src.width, max(col_min, col_max) + 1)
    if r1 <= r0 or c1 <= c0:
        return float("nan")
    arr = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(float)
    valid = arr[np.isfinite(arr) & (arr != src.nodata) & (arr >= 0) & (arr < 2000)]
    return float(np.mean(valid)) if valid.size else float("nan")


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"rmse": rmse, "mae": mae, "bias": bias, "r2": r2}


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)

    mondah_tif = RAW / "agb_maps" / "Mondah_AGB_50m.tif"
    p1_df = pd.read_csv(RAW / "mondah_field" / "Mondah_Field_Data_Plot-1ha.csv", na_values=["-9999", -9999, "NA", ""])
    p025_df = pd.read_csv(RAW / "mondah_field" / "Mondah_Field_Data_Plot-0_25ha.csv", na_values=["-9999", -9999, "NA", ""])

    records_1ha = []
    records_025ha = []
    shift_rows = []
    rng = np.random.default_rng(42)

    with rasterio.open(mondah_tif) as src:
        # 1-ha plots (100x100 m -> half_m = 50 m)
        for _, r in p1_df.iterrows():
            c = wkt_polygon_centroid(r.get("p_geom", ""))
            if c is None or pd.isna(r.get("agbd_ha")):
                continue
            cx, cy = c
            pred = sample_raster_box(src, cx, cy, half_m=50.0)
            if np.isfinite(pred):
                records_1ha.append(
                    {"plot": str(r["plot"]), "cx": cx, "cy": cy, "field_agb_ha": float(r["agbd_ha"]), "map_agb_ha": pred}
                )

        # 0.25-ha subplots (50x50 m -> half_m = 25 m)
        for _, r in p025_df.iterrows():
            c = wkt_polygon_centroid(r.get("p_geom", ""))
            if c is None or pd.isna(r.get("agbd_ha")):
                continue
            cx, cy = c
            pred = sample_raster_box(src, cx, cy, half_m=25.0)
            if np.isfinite(pred):
                records_025ha.append(
                    {
                        "plot": str(r["plot"]),
                        "subplot": str(r.get("subplot", "")),
                        "cx": cx,
                        "cy": cy,
                        "field_agb_ha": float(r["agbd_ha"]),
                        "map_agb_ha": pred,
                    }
                )

        # Map-extraction geolocation shift sensitivity on 0.25-ha subplots (exact 50m match)
        sub_df = pd.DataFrame(records_025ha)
        for sigma in [0.0, 10.0, 25.0, 50.0]:
            errs = []
            for _, row in sub_df.iterrows():
                draws = 1 if sigma == 0.0 else 20
                dxs = np.zeros(1) if sigma == 0.0 else rng.normal(0.0, sigma, size=draws)
                dys = np.zeros(1) if sigma == 0.0 else rng.normal(0.0, sigma, size=draws)
                for dx, dy in zip(dxs, dys):
                    p = sample_raster_box(src, row["cx"] + float(dx), row["cy"] + float(dy), half_m=25.0)
                    if np.isfinite(p):
                        errs.append((row["plot"], row["field_agb_ha"], p))
            edf = pd.DataFrame(errs, columns=["plot", "y", "yhat"])
            m = metrics(edf["y"].to_numpy(), edf["yhat"].to_numpy())
            # LOPO conformal 90% coverage
            abs_e = np.abs(edf["yhat"].to_numpy() - edf["y"].to_numpy())
            cov = []
            hws = []
            for hp in edf["plot"].unique():
                mask = edf["plot"] == hp
                q90 = split_conformal_quantile(abs_e[~mask], alpha=0.10)
                hws.append(q90)
                cov.extend((abs_e[mask] <= q90).tolist())
            shift_rows.append(
                {
                    "map_shift_sigma_m": sigma,
                    "n_evals": len(edf),
                    "rmse_ha": round(m["rmse"], 2),
                    "mae_ha": round(m["mae"], 2),
                    "bias_ha": round(m["bias"], 2),
                    "r2": round(m["r2"], 4),
                    "conformal_90_hw_ha": round(float(np.mean(hws)), 2),
                    "conformal_90_lopo_cov": round(float(np.mean(cov)), 4),
                }
            )

    df1 = pd.DataFrame(records_1ha)
    df025 = pd.DataFrame(records_025ha)
    m1 = metrics(df1["field_agb_ha"].to_numpy(), df1["map_agb_ha"].to_numpy())
    m025 = metrics(df025["field_agb_ha"].to_numpy(), df025["map_agb_ha"].to_numpy())

    val_summary = pd.DataFrame(
        [
            {"scale": f"1.0 ha (n={len(df1)}/{len(p1_df)} plots)", "n": len(df1), **{k: round(v, 3) for k, v in m1.items()}},
            {"scale": f"0.25 ha (n={len(df025)}/{len(p025_df)} subplots)", "n": len(df025), **{k: round(v, 3) for k, v in m025.items()}},
        ]
    )
    val_summary.to_csv(TABLES / "mondah_field_vs_50m_map_validation.csv", index=False)
    shift_df = pd.DataFrame(shift_rows)
    shift_df.to_csv(TABLES / "mondah_map_extraction_shift.csv", index=False)

    print("=== Mondah Field Plots vs. Mondah_AGB_50m.tif ===")
    print(val_summary.to_string(index=False))
    print("\n=== Mondah 0.25-ha Map-Extraction Shift Sensitivity ===")
    print(shift_df.to_string(index=False))

    # 4-Site wall-to-wall Gabon AGB map distribution vs 40 real field plots
    plots40 = pd.read_csv(RAW / "AfriSAR_AGB_Maps_PlotDetails.csv", encoding="utf-8-sig")
    site_map_rows = []
    for site, tif_name in [
        ("Mondah", "Mondah_AGB_50m.tif"),
        ("Lope", "Lope_AGB_50m.tif"),
        ("Rabi", "Rabi_AGB_50m.tif"),
        ("Mabounie", "Mabounie_AGB_50m.tif"),
    ]:
        with rasterio.open(RAW / "agb_maps" / tif_name) as src:
            arr = src.read(1).astype(float)
            valid = arr[np.isfinite(arr) & (arr != src.nodata) & (arr >= 0) & (arr < 2000)]
        fsub = plots40[plots40["site"] == site]
        site_map_rows.append(
            {
                "site": site,
                "field_n_plots": int(len(fsub)),
                "field_mean_agb_ha": round(float(fsub["agb"].mean()), 2),
                "field_median_agb_ha": round(float(fsub["agb"].median()), 2),
                "map_valid_px_50m": int(valid.size),
                "map_mean_agb_ha": round(float(np.mean(valid)), 2),
                "map_median_agb_ha": round(float(np.median(valid)), 2),
                "map_p90_agb_ha": round(float(np.quantile(valid, 0.90)), 2),
            }
        )
    smap_df = pd.DataFrame(site_map_rows)
    smap_df.to_csv(TABLES / "gabon_4site_field_vs_map_dist.csv", index=False)
    print("\n=== Gabon 4-Site Field Plot Mean vs. Wall-to-Wall 50 m Map Distribution ===")
    print(smap_df.to_string(index=False))

    # Figure 4: 2-panel validation plot
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.3), dpi=300)

    # Panel A: Field vs Map scatter (0.25 ha and 1.0 ha)
    ax1.scatter(df025["field_agb_ha"], df025["map_agb_ha"], alpha=0.65, s=34, color="#2a9d8f", label=f"0.25 ha (n={len(df025)}, R²={m025['r2']:.2f})")
    ax1.scatter(df1["field_agb_ha"], df1["map_agb_ha"], s=68, marker="s", edgecolor="white", lw=0.7, color="#d95f02", label=f"1.0 ha (n={len(df1)}, R²={m1['r2']:.2f})")
    lim = max(df025["field_agb_ha"].max(), df025["map_agb_ha"].max(), 320) * 1.06
    ax1.plot([0, lim], [0, lim], "k--", lw=1.2, alpha=0.65)
    ax1.set_xlim(0, lim)
    ax1.set_ylim(0, lim)
    ax1.set_xlabel("Field-Measured AGB [Mg/ha]")
    ax1.set_ylabel("AfriSAR 50 m Map AGB [Mg/ha]")
    ax1.set_title("Mondah: Field vs. 50 m AGB Map", fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.8, loc="upper left")

    # Panel B: 4-site mean comparison
    x = np.arange(len(smap_df))
    w = 0.36
    ax2.bar(x - w / 2, smap_df["field_mean_agb_ha"], width=w, color="#0e5a6d", label="Field Plots (n=40)")
    ax2.bar(x + w / 2, smap_df["map_mean_agb_ha"], width=w, color="#d95f02", label="50 m Map Mean")
    ax2.set_xticks(x)
    ax2.set_xticklabels(smap_df["site"].tolist())
    ax2.set_ylabel("Mean AGB [Mg/ha]")
    ax2.set_title("4 Gabon Sites: Field vs. Map Mean", fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.8)

    fig.suptitle("AfriSAR Gabon Field-to-Map Biomass Validation", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGS / "fig4_field_vs_agb_map.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
