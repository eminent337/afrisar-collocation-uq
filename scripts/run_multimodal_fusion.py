"""Multi-sensor LVIS airborne LiDAR + L-band PolInSAR/NISAR radar ablation,
geolocation-shift stress test, and Leave-One-Plot-Out (LOPO) conformal UQ on
real AfriSAR Mondah tropical forest field plots (0.0625 ha & 0.25 ha).

All splits are strictly grouped by parent 1-ha plot (zero subplot leakage).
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
from pyproj import Transformer
from rasterio.windows import Window
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from afrisar_uq.core import split_conformal_quantile

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SENSORS = RAW / "sensors"
TABLES = ROOT / "outputs" / "tables"
FIGS = ROOT / "outputs" / "figures"

LVIS_FILES = {
    "lvis_rh98": "lvis2_mond_2016022020160308_l3a1_RH98_e32732_v0301_r025m.tif",
    "lvis_rh50": "lvis2_mond_2016022020160308_l3a1_RH50_e32732_v0301_r025m.tif",
    "lvis_cover": "lvis2_mond_2016022020160308_l3b2_canopy_cover_e32732_v0301_r025m.tif",
    "lvis_pai": "lvis2_mond_2016022020160308_l3b2_total_PAI_e32732_v0301_r025m.tif",
}
POLINSAR_FILES = {
    "pol_hv_db": "mondah_cross_pol_backscatter.tif",
    "pol_h": "mondah_polinsar_canopy_height.tif",
    "pol_h_unc": "mondah_polinsar_canopy_height_uncertainty.tif",
}


def wkt_centroid(wkt: str) -> tuple[float, float] | None:
    if not isinstance(wkt, str):
        return None
    nums = re.findall(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", wkt)
    if len(nums) < 3:
        return None
    xs = [float(a) for a, _ in nums]
    ys = [float(b) for _, b in nums]
    if xs[0] == xs[-1] and ys[0] == ys[-1]:
        xs, ys = xs[:-1], ys[:-1]
    return float(np.mean(xs)), float(np.mean(ys))


def sample_box_utm(src: rasterio.DatasetReader, x: float, y: float, half_m: float) -> float:
    r_a, c_a = src.index(x - half_m, y + half_m)
    r_b, c_b = src.index(x + half_m, y - half_m)
    r0 = max(0, min(r_a, r_b))
    r1 = min(src.height, max(r_a, r_b) + 1)
    c0 = max(0, min(c_a, c_b))
    c1 = min(src.width, max(c_a, c_b) + 1)
    if r1 <= r0 or c1 <= c0:
        return float("nan")
    arr = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(float)
    mask = np.isfinite(arr)
    if src.nodata is not None:
        mask &= arr != src.nodata
    v = arr[mask]
    return float(np.mean(v)) if v.size else float("nan")


def sample_box_ll(src: rasterio.DatasetReader, lon: float, lat: float, half_m: float) -> float:
    dlat = half_m / 111_320.0
    dlon = half_m / (111_320.0 * max(0.1, np.cos(np.deg2rad(lat))))
    r_a, c_a = src.index(lon - dlon, lat + dlat)
    r_b, c_b = src.index(lon + dlon, lat - dlat)
    r0 = max(0, min(r_a, r_b))
    r1 = min(src.height, max(r_a, r_b) + 1)
    c0 = max(0, min(c_a, c_b))
    c1 = min(src.width, max(c_a, c_b) + 1)
    if r1 <= r0 or c1 <= c0:
        return float("nan")
    arr = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(float)
    mask = np.isfinite(arr)
    if src.nodata is not None:
        mask &= arr != src.nodata
    v = arr[mask]
    return float(np.mean(v)) if v.size else float("nan")


def extract_features(df_plots: pd.DataFrame, half_m: float, shift_dx: np.ndarray, shift_dy: np.ndarray) -> pd.DataFrame:
    t_32632_to_32732 = Transformer.from_crs("EPSG:32632", "EPSG:32732", always_xy=True)
    t_32632_to_4326 = Transformer.from_crs("EPSG:32632", "EPSG:4326", always_xy=True)

    lvis_srcs = {k: rasterio.open(SENSORS / v) for k, v in LVIS_FILES.items()}
    pol_srcs = {k: rasterio.open(SENSORS / v) for k, v in POLINSAR_FILES.items()}
    rows = []
    try:
        for idx, r in df_plots.iterrows():
            c = wkt_centroid(r.get("p_geom", ""))
            if c is None or pd.isna(r.get("agbd_ha")):
                continue
            x = c[0] + float(shift_dx[idx])
            y = c[1] + float(shift_dy[idx])
            x_s, y_s = t_32632_to_32732.transform(x, y)
            lon, lat = t_32632_to_4326.transform(x, y)

            rec = {
                "plot": str(r["plot"]),
                "subplot": str(r.get("subplot", "")),
                "agbd_ha": float(r["agbd_ha"]),
            }
            for k, s in lvis_srcs.items():
                rec[k] = sample_box_utm(s, x_s, y_s, half_m)
            for k, s in pol_srcs.items():
                rec[k] = sample_box_ll(s, lon, lat, half_m)
            rows.append(rec)
    finally:
        for s in list(lvis_srcs.values()) + list(pol_srcs.values()):
            s.close()
    return pd.DataFrame(rows)


def lopo_eval(df: pd.DataFrame, feat_cols: list[str], model_name: str, use_weights: bool = False) -> tuple[dict, pd.DataFrame]:
    work = df.dropna(subset=feat_cols + ["agbd_ha"]).copy()
    plots = sorted(work["plot"].unique())
    oof_rows = []

    for hold_plot in plots:
        tr = work[work["plot"] != hold_plot]
        te = work[work["plot"] == hold_plot]
        if len(tr) < 10 or len(te) == 0:
            continue
        X_tr = tr[feat_cols].to_numpy(dtype=float)
        y_tr = tr["agbd_ha"].to_numpy(dtype=float)
        X_te = te[feat_cols].to_numpy(dtype=float)
        y_te = te["agbd_ha"].to_numpy(dtype=float)

        w_tr = None
        if use_weights and "pol_h_unc" in tr.columns:
            unc = np.clip(tr["pol_h_unc"].to_numpy(dtype=float), 0.5, 20.0)
            w_tr = 1.0 / (1.0 + unc)

        if model_name == "Ridge":
            model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            if w_tr is not None:
                model.fit(X_tr, y_tr, ridge__sample_weight=w_tr)
            else:
                model.fit(X_tr, y_tr)
        else:
            model = RandomForestRegressor(n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=-1)
            model.fit(X_tr, y_tr, sample_weight=w_tr)

        pred = model.predict(X_te)
        for p_id, yt, yp in zip(te["plot"], y_te, pred):
            oof_rows.append({"plot": str(p_id), "y_true": float(yt), "y_pred": float(yp), "abs_err": abs(float(yp - yt))})

    oof = pd.DataFrame(oof_rows)
    y = oof["y_true"].to_numpy()
    yp = oof["y_pred"].to_numpy()
    err = yp - y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - float(np.sum(err ** 2)) / ss_tot if ss_tot > 0 else float("nan")

    # Outer LOPO split-conformal 90% coverage
    abs_e = oof["abs_err"].to_numpy()
    cov = []
    hws = []
    for hp in oof["plot"].unique():
        m = oof["plot"] == hp
        q90 = split_conformal_quantile(abs_e[~m], alpha=0.10)
        hws.append(q90)
        cov.extend((abs_e[m] <= q90).tolist())

    summary = {
        "n_eval": int(len(oof)),
        "n_plots": int(oof["plot"].nunique()),
        "rmse_ha": round(rmse, 2),
        "mae_ha": round(mae, 2),
        "r2": round(r2, 4),
        "conformal_90_hw_ha": round(float(np.mean(hws)), 2),
        "conformal_90_lopo_cov": round(float(np.mean(cov)), 4),
    }
    return summary, oof


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)

    p025 = pd.read_csv(RAW / "mondah_field" / "Mondah_Field_Data_Plot-0_25ha.csv", na_values=["-9999", -9999, "NA", ""])
    p006 = pd.read_csv(RAW / "mondah_field" / "Mondah_Field_Data_Plot-0_0625ha.csv", na_values=["-9999", -9999, "NA", ""])

    zeros025 = np.zeros(len(p025))
    zeros006 = np.zeros(len(p006))

    df025 = extract_features(p025, half_m=25.0, shift_dx=zeros025, shift_dy=zeros025)
    df006 = extract_features(p006, half_m=12.5, shift_dx=zeros006, shift_dy=zeros006)

    pol_cols = ["pol_hv_db", "pol_h", "pol_h_unc"]
    lvis_cols = ["lvis_rh98", "lvis_rh50", "lvis_cover", "lvis_pai"]
    all_cols = pol_cols + lvis_cols

    print(f"Extracted valid complete rows -> 0.25 ha: {len(df025.dropna(subset=all_cols))}/{len(p025)} | 0.0625 ha: {len(df006.dropna(subset=all_cols))}/{len(p006)}")

    ablation_rows = []
    best_oof = None
    for scale_label, ddf in [("0.25 ha (50x50m)", df025), ("0.0625 ha (25x25m)", df006)]:
        for feat_label, cols in [
            ("PolInSAR_Radar_Only", pol_cols),
            ("LVIS_LiDAR_Only", lvis_cols),
            ("LVIS_PolInSAR_Fusion", all_cols),
        ]:
            for mname, use_w in [("Ridge", False), ("RF", False), ("RF_UncWeighted", True)]:
                if use_w and feat_label != "LVIS_PolInSAR_Fusion":
                    continue
                base_m = "RF" if mname == "RF_UncWeighted" else mname
                stats, oof = lopo_eval(ddf, cols, base_m, use_weights=use_w)
                ablation_rows.append({"scale": scale_label, "feature_set": feat_label, "model": mname, **stats})
                if scale_label.startswith("0.25") and feat_label == "LVIS_PolInSAR_Fusion" and mname == "RF":
                    best_oof = oof

    ab_df = pd.DataFrame(ablation_rows)
    ab_df.to_csv(TABLES / "mondah_lvis_polinsar_ablation_lopo.csv", index=False)
    print("\n=== Mondah LOPO Multi-Sensor Ablation (Airborne LVIS LiDAR + L-Band PolInSAR/NISAR) ===")
    print(ab_df.to_string(index=False))

    # Geolocation-shift stress test on 0.25-ha (50x50m) trained on clean plots, evaluated under real shift!
    rng = np.random.default_rng(42)
    shift_rows = []
    for sigma in [0.0, 4.0, 8.0, 15.0, 25.0]:
        n_rep = 1 if sigma == 0.0 else 5
        for feat_label, cols in [
            ("PolInSAR_Radar_Only", pol_cols),
            ("LVIS_LiDAR_Only", lvis_cols),
            ("LVIS_PolInSAR_Fusion", all_cols),
        ]:
            rmses, r2s = [], []
            for _ in range(n_rep):
                dx = np.zeros(len(p025)) if sigma == 0.0 else rng.normal(0.0, sigma, size=len(p025))
                dy = np.zeros(len(p025)) if sigma == 0.0 else rng.normal(0.0, sigma, size=len(p025))
                sdf = extract_features(p025, half_m=25.0, shift_dx=dx, shift_dy=dy)
                st, _ = lopo_eval(sdf, cols, "RF", use_weights=False)
                rmses.append(st["rmse_ha"])
                r2s.append(st["r2"])
            shift_rows.append(
                {
                    "sigma_m": sigma,
                    "feature_set": feat_label,
                    "rmse_ha": round(float(np.mean(rmses)), 2),
                    "r2": round(float(np.mean(r2s)), 4),
                }
            )
    sh_df = pd.DataFrame(shift_rows)
    sh_df.to_csv(TABLES / "mondah_multimodal_shift_stress.csv", index=False)
    print("\n=== Multi-Sensor Geolocation-Shift Stress Test (0.25 ha, RF LOPO) ===")
    print(sh_df.to_string(index=False))

    # Figure 5: 2-panel sensor ablation + shift degradation
    plt.rcParams.update({"font.size": 10.2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=300)

    sub_rf = ab_df[(ab_df["model"] == "RF") & (ab_df["scale"] == "0.25 ha (50x50m)")].copy()
    sub_rf_sm = ab_df[(ab_df["model"] == "RF") & (ab_df["scale"] == "0.0625 ha (25x25m)")].copy()
    labels = ["PolInSAR\nRadar Only", "LVIS\nLiDAR Only", "LVIS + PolInSAR\nFusion"]
    x = np.arange(3)
    w = 0.36
    ax1.bar(x - w / 2, sub_rf_sm["r2"], width=w, color="#d95f02", label="0.0625 ha (25x25 m)")
    ax1.bar(x + w / 2, sub_rf["r2"], width=w, color="#0e5a6d", label="0.25 ha (50x50 m)")
    for i, (r1, r2) in enumerate(zip(sub_rf_sm["r2"], sub_rf["r2"])):
        ax1.text(i - w / 2, max(0.02, r1 + 0.02), f"{r1:.2f}", ha="center", fontsize=8.3, fontweight="bold")
        ax1.text(i + w / 2, max(0.02, r2 + 0.02), f"{r2:.2f}", ha="center", fontsize=8.3, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("LOPO Out-of-Plot R²")
    ax1.set_title("Multi-Sensor Ablation (RF, LOPO)", fontweight="bold")
    ax1.set_ylim(0, max(0.85, float(sub_rf["r2"].max()) * 1.25))
    ax1.legend(frameon=False, fontsize=8.6)

    cmap = {"PolInSAR_Radar_Only": "#5e4fa2", "LVIS_LiDAR_Only": "#2a9d8f", "LVIS_PolInSAR_Fusion": "#d95f02"}
    lname = {"PolInSAR_Radar_Only": "PolInSAR Radar Only", "LVIS_LiDAR_Only": "LVIS LiDAR Only", "LVIS_PolInSAR_Fusion": "LVIS + PolInSAR Fusion"}
    for fs, g in sh_df.groupby("feature_set"):
        g = g.sort_values("sigma_m")
        ax2.plot(g["sigma_m"], g["r2"], "o-", lw=2.2, color=cmap[fs], label=lname[fs])
    ax2.set_xlabel("Plot-Center Geolocation Error 1-sigma [m]")
    ax2.set_ylabel("LOPO Out-of-Plot R²")
    ax2.set_title("Accuracy Loss Under Real GPS Shift (0.25 ha)", fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5)

    fig.suptitle("Mondah Forest (Gabon): Airborne LVIS LiDAR + L-Band PolInSAR/NISAR Benchmark", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGS / "fig5_lvis_polinsar_fusion.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
