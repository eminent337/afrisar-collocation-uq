"""Run real AfriSAR Mondah stem-level plot-shift and multi-scale AGB UQ analysis.

Requires downloaded files in data/raw/mondah_field/ from NASA ORNL DAAC 1580:
  - Mondah_Field_Data_Trees.csv
  - Mondah_Field_Data_Plot-0_0625ha.csv
  - Mondah_Field_Data_Plot-0_25ha.csv
  - Mondah_Field_Data_Plot-1ha.csv
  - Mondah_Field_Data_OrigCoords.csv
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

from afrisar_uq.core import (
    parse_afri_dms,
    propagate_stem_shift_errors,
    split_conformal_quantile,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT_TABLES = ROOT / "outputs" / "tables"


def load_real_trees(path: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(path, na_values=["-9999", -9999, "NA", ""])
    req = {"plot", "x", "y", "m_agb"}
    missing = req - set(df.columns)
    if missing:
        raise RuntimeError(f"Unexpected schema in {path}: missing {sorted(missing)}")
    df = df.dropna(subset=["plot", "x", "y", "m_agb"]).copy()
    if "status" in df.columns:
        df = df[df["status"] == 1].copy()
    df["x"] = pd.to_numeric(df["x"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df["m_agb"] = pd.to_numeric(df["m_agb"], errors="coerce")
    df = df.dropna(subset=["x", "y", "m_agb"])
    df = df[df["m_agb"] >= 0].copy()
    if len(df) < 500:
        raise RuntimeError(f"[DATA CONTRACT BLOCK] Expected ~6,700 real stems, got {len(df)}")
    return df


def summarize_orig_gps_precision(path: pathlib.Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size < 200:
        return pd.DataFrame()
    df = pd.read_csv(path, encoding="latin-1", na_values=["-9999", -9999, "NA", ""])
    if "Precision" in df.columns:
        df["precision_m"] = pd.to_numeric(df["Precision"], errors="coerce")
    else:
        df["precision_m"] = np.nan
    if "Latitude" in df.columns:
        df["lat_dd"] = df["Latitude"].map(parse_afri_dms)
    if "Longitude" in df.columns:
        df["lon_dd"] = df["Longitude"].map(parse_afri_dms)
    return df


def main() -> int:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)

    # 1. Always summarize the 40-plot public Gabon table across all 4 sites
    pd_path = RAW / "AfriSAR_AGB_Maps_PlotDetails.csv"
    if pd_path.exists() and pd_path.stat().st_size > 200:
        plots40 = pd.read_csv(pd_path, encoding="utf-8-sig")
        site_summary = (
            plots40.groupby("site", as_index=False)
            .agg(
                n_plots=("plot", "count"),
                total_area_ha=("size", "sum"),
                total_stems=("stem_number", "sum"),
                mean_agb_ha=("agb", "mean"),
                median_agb_ha=("agb", "median"),
                min_agb_ha=("agb", "min"),
                max_agb_ha=("agb", "max"),
            )
            .sort_values("mean_agb_ha")
        )
        site_summary.to_csv(OUT_TABLES / "gabon_4site_plot_summary.csv", index=False)
        print("=== Gabon 4-Site Real Plot Summary (n=40 plots) ===")
        print(site_summary.to_string(index=False))

    trees_path = RAW / "mondah_field" / "Mondah_Field_Data_Trees.csv"
    if not trees_path.exists() or trees_path.stat().st_size < 10_000:
        print("\n[WAITING] Mondah_Field_Data_Trees.csv not yet downloaded (needs Earthdata auth).")
        return 2

    trees = load_real_trees(trees_path)
    print(f"\nLoaded {len(trees):,} valid live trees across {trees['plot'].nunique()} Mondah 1-ha plots.")

    # 2. Original field GPS precision summary (real under-canopy receiver precision)
    orig = summarize_orig_gps_precision(RAW / "mondah_field" / "Mondah_Field_Data_OrigCoords.csv")
    if not orig.empty and orig["precision_m"].notna().any():
        p = orig["precision_m"].dropna()
        gps_tbl = pd.DataFrame(
            [
                {
                    "n_gps_fixes": int(len(p)),
                    "median_precision_m": float(p.median()),
                    "mean_precision_m": float(p.mean()),
                    "p90_precision_m": float(p.quantile(0.90)),
                    "max_precision_m": float(p.max()),
                }
            ]
        )
        gps_tbl.to_csv(OUT_TABLES / "mondah_orig_gps_precision.csv", index=False)
        print("\n=== Real Under-Canopy Field GPS Precision (Mondah OrigCoords) ===")
        print(gps_tbl.to_string(index=False))

    # 3. Multi-scale plot geolocation error propagation directly on real stem maps
    # Calibrated to measured Mondah under-canopy GPS precision (median 4.0 m, p90 8.0 m, max 9.0 m)
    sigmas = [2.0, 4.0, 6.0, 8.0, 10.0]
    scales = [25.0, 50.0]  # 0.0625 ha vs 0.25 ha subplots fit inside 1-ha plots with margin
    all_rows = []
    for side in scales:
        sim = propagate_stem_shift_errors(
            trees,
            side_m=side,
            sigmas_m=sigmas,
            n_per_plot=10,
            n_draws=20,
            seed=42,
        )
        all_rows.append(sim)

    sim_all = pd.concat(all_rows, ignore_index=True)

    # Compute honest Leave-One-Plot-Out (LOPO) split-conformal 90% UQ bounds
    summary_rows = []
    for (side, sigma), grp in sim_all.groupby(["side_m", "sigma_m"]):
        true_mean = float(grp["true_agb_ha"].mean())
        rmse = float(np.sqrt(np.mean(grp["err_agb_ha"] ** 2)))
        mae = float(np.mean(grp["abs_err_ha"]))
        rel_rmse_pct = 100.0 * rmse / max(true_mean, 1e-6)

        # Leave-one-plot-out conformal coverage
        covered = []
        halfwidths = []
        for hold_plot, hold_grp in grp.groupby("plot"):
            cal = grp[grp["plot"] != hold_plot]["abs_err_ha"].to_numpy()
            q90 = split_conformal_quantile(cal, alpha=0.10)
            halfwidths.append(q90)
            covered.extend((hold_grp["abs_err_ha"].to_numpy() <= q90).tolist())

        summary_rows.append(
            {
                "subplot_side_m": int(side),
                "subplot_area_ha": float((side * side) / 10_000.0),
                "sigma_m": float(sigma),
                "n_draws": int(len(grp)),
                "mean_true_agb_ha": round(true_mean, 2),
                "rmse_agb_ha": round(rmse, 2),
                "mae_agb_ha": round(mae, 2),
                "rel_rmse_pct": round(rel_rmse_pct, 2),
                "conformal_90_hw_ha": round(float(np.mean(halfwidths)), 2),
                "conformal_90_lopo_cov": round(float(np.mean(covered)), 4),
                "clip_pct": round(100.0 * float(grp["clipped"].mean()), 2) if "clipped" in grp.columns else 0.0,
            }
        )

    out_tbl = pd.DataFrame(summary_rows).sort_values(["subplot_side_m", "sigma_m"])
    out_tbl.to_csv(OUT_TABLES / "mondah_stem_shift_multiscale.csv", index=False)
    print("\n=== Real Stem-Mapped Plot Shift Error Propagation (LOPO Conformal 90% UQ) ===")
    print(out_tbl.to_string(index=False))

    # 4. Per-plot biomass heterogeneity at 10 m error (0.0625 ha)
    p10 = sim_all[(sim_all["side_m"] == 25.0) & (sim_all["sigma_m"] == 10.0)]
    per_plot = (
        p10.groupby("plot", as_index=False)
        .agg(
            mean_true_agb_ha=("true_agb_ha", "mean"),
            rmse_agb_ha=("err_agb_ha", lambda s: float(np.sqrt(np.mean(np.square(s))))),
            mae_agb_ha=("abs_err_ha", "mean"),
        )
    )
    per_plot["rel_rmse_pct"] = 100.0 * per_plot["rmse_agb_ha"] / np.maximum(per_plot["mean_true_agb_ha"], 1.0)
    per_plot.sort_values("rel_rmse_pct", ascending=False).to_csv(
        OUT_TABLES / "mondah_per_plot_error_10m.csv", index=False
    )
    print("\nSaved tables to", OUT_TABLES)
    return 0


if __name__ == "__main__":
    sys.exit(main())
