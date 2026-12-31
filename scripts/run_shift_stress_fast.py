"""Clean-train / Shifted-test LOPO geolocation-shift stress test + fig5.

Fixes the earlier issue where shifting all rows before splitting corrupted
training plots too. Models are now fitted strictly on unshifted (0 m) training
plots and evaluated ONLY on GPS-shifted held-out test plots.
"""

from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from run_multimodal_fusion import (
    LVIS_FILES,
    POLINSAR_FILES,
    RAW,
    SENSORS,
    TABLES,
    FIGS,
    sample_box_ll,
    sample_box_utm,
    wkt_centroid,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]


def extract_all(base, lvis_srcs, pol_srcs, t_utm, t_ll, dxs, dys) -> pd.DataFrame:
    recs = []
    for (plot_id, agb, cx, cy), dx, dy in zip(base, dxs, dys):
        xs, ys = t_utm.transform(cx + float(dx), cy + float(dy))
        lon, lat = t_ll.transform(cx + float(dx), cy + float(dy))
        rec = {"plot": plot_id, "agbd_ha": agb}
        for k, s in lvis_srcs.items():
            rec[k] = sample_box_utm(s, xs, ys, 25.0)
        for k, s in pol_srcs.items():
            rec[k] = sample_box_ll(s, lon, lat, 25.0)
        recs.append(rec)
    return pd.DataFrame(recs)


def main() -> None:
    p025 = pd.read_csv(RAW / "mondah_field" / "Mondah_Field_Data_Plot-0_25ha.csv", na_values=["-9999", -9999, "NA", ""])
    ab_df = pd.read_csv(TABLES / "mondah_lvis_polinsar_ablation_lopo.csv")

    t_utm = Transformer.from_crs("EPSG:32632", "EPSG:32732", always_xy=True)
    t_ll = Transformer.from_crs("EPSG:32632", "EPSG:4326", always_xy=True)

    pol_cols = ["pol_hv_db", "pol_h", "pol_h_unc"]
    lvis_cols = ["lvis_rh98", "lvis_rh50", "lvis_cover", "lvis_pai"]
    all_cols = pol_cols + lvis_cols

    base = []
    for _, r in p025.iterrows():
        c = wkt_centroid(r.get("p_geom", ""))
        if c is None or pd.isna(r.get("agbd_ha")):
            continue
        base.append((str(r["plot"]), float(r["agbd_ha"]), c[0], c[1]))

    lvis_srcs = {k: rasterio.open(SENSORS / v) for k, v in LVIS_FILES.items()}
    pol_srcs = {k: rasterio.open(SENSORS / v) for k, v in POLINSAR_FILES.items()}

    rng = np.random.default_rng(42)
    rows = []
    try:
        zeros = np.zeros(len(base))
        clean_df = extract_all(base, lvis_srcs, pol_srcs, t_utm, t_ll, zeros, zeros)

        # Pre-fit one clean LOPO Ridge model per (sensor_set, held_out_plot)
        sensor_sets = [
            ("PolInSAR_Radar_Only", pol_cols),
            ("LVIS_LiDAR_Only", lvis_cols),
            ("LVIS_PolInSAR_Fusion", all_cols),
        ]
        fitted: dict[tuple[str, str], object] = {}
        for label, cols in sensor_sets:
            cwork = clean_df.dropna(subset=cols + ["agbd_ha"])
            for hp in sorted(cwork["plot"].unique()):
                tr = cwork[cwork["plot"] != hp]
                if len(tr) < 10:
                    continue
                m = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
                m.fit(tr[cols].to_numpy(float), tr["agbd_ha"].to_numpy(float))
                fitted[(label, hp)] = m

        # Evaluate strictly on shifted held-out test plots
        for sigma in [0.0, 4.0, 8.0, 15.0, 25.0]:
            n_rep = 1 if sigma == 0.0 else 8
            bucket = {k: ([], []) for k, _ in sensor_sets}
            for _ in range(n_rep):
                dxs = zeros if sigma == 0.0 else rng.normal(0.0, sigma, size=len(base))
                dys = zeros if sigma == 0.0 else rng.normal(0.0, sigma, size=len(base))
                sdf = clean_df if sigma == 0.0 else extract_all(base, lvis_srcs, pol_srcs, t_utm, t_ll, dxs, dys)
                for label, cols in sensor_sets:
                    swork = sdf.dropna(subset=cols + ["agbd_ha"])
                    ys, yps = [], []
                    for hp in sorted(swork["plot"].unique()):
                        model = fitted.get((label, hp))
                        if model is None:
                            continue
                        te = swork[swork["plot"] == hp]
                        ys.extend(te["agbd_ha"].to_numpy(float).tolist())
                        yps.extend(model.predict(te[cols].to_numpy(float)).tolist())
                    y = np.asarray(ys)
                    yp = np.asarray(yps)
                    err = yp - y
                    rmse = float(np.sqrt(np.mean(err ** 2)))
                    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
                    r2 = 1.0 - float(np.sum(err ** 2)) / ss_tot if ss_tot > 0 else float("nan")
                    bucket[label][0].append(rmse)
                    bucket[label][1].append(r2)

            for label, (rms, r2s) in bucket.items():
                rows.append(
                    {
                        "sigma_m": sigma,
                        "feature_set": label,
                        "eval_mode": "train_clean_test_shifted",
                        "rmse_ha": round(float(np.mean(rms)), 2),
                        "r2": round(float(np.mean(r2s)), 4),
                    }
                )
    finally:
        for s in list(lvis_srcs.values()) + list(pol_srcs.values()):
            s.close()

    sh_df = pd.DataFrame(rows)
    sh_df.to_csv(TABLES / "mondah_multimodal_shift_stress.csv", index=False)
    print("=== Clean-Train / Shifted-Test LOPO Stress Test (0.25 ha, Ridge) ===")
    print(sh_df.to_string(index=False))

    # Figure 5
    plt.rcParams.update({"font.size": 10.2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=300)

    order = ["PolInSAR_Radar_Only", "LVIS_LiDAR_Only", "LVIS_PolInSAR_Fusion"]
    sub_25 = ab_df[(ab_df["model"] == "Ridge") & (ab_df["scale"] == "0.25 ha (50x50m)")].set_index("feature_set").loc[order]
    sub_06 = ab_df[(ab_df["model"] == "Ridge") & (ab_df["scale"] == "0.0625 ha (25x25m)")].set_index("feature_set").loc[order]

    x = np.arange(3)
    w = 0.36
    ax1.bar(x - w / 2, sub_06["r2"], width=w, color="#d95f02", label="0.0625 ha (25x25 m)")
    ax1.bar(x + w / 2, sub_25["r2"], width=w, color="#0e5a6d", label="0.25 ha (50x50 m)")
    for i, (r1, r2) in enumerate(zip(sub_06["r2"], sub_25["r2"])):
        ax1.text(i - w / 2, r1 + 0.02, f"{r1:.2f}", ha="center", fontsize=8.4, fontweight="bold")
        ax1.text(i + w / 2, r2 + 0.02, f"{r2:.2f}", ha="center", fontsize=8.4, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["PolInSAR\nRadar Only", "LVIS\nLiDAR Only", "LVIS + PolInSAR\nFusion"])
    ax1.set_ylabel("LOPO Out-of-Plot R²")
    ax1.set_title("Multi-Sensor Ablation (Ridge, LOPO)", fontweight="bold")
    ax1.set_ylim(0, 0.92)
    ax1.legend(frameon=False, fontsize=8.6)

    cmap = {"PolInSAR_Radar_Only": "#5e4fa2", "LVIS_LiDAR_Only": "#2a9d8f", "LVIS_PolInSAR_Fusion": "#d95f02"}
    lname = {"PolInSAR_Radar_Only": "PolInSAR Radar Only", "LVIS_LiDAR_Only": "LVIS LiDAR Only", "LVIS_PolInSAR_Fusion": "LVIS + PolInSAR Fusion"}
    for fs in order:
        g = sh_df[sh_df["feature_set"] == fs].sort_values("sigma_m")
        ax2.plot(g["sigma_m"], g["r2"], "o-", lw=2.2, color=cmap[fs], label=lname[fs])
    ax2.set_xlabel("Test-Plot Geolocation Error 1-sigma [m]")
    ax2.set_ylabel("LOPO Out-of-Plot R²")
    ax2.set_title("Clean-Train / Shifted-Test Loss (0.25 ha)", fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5, loc="center right")

    fig.suptitle("Mondah Forest (Gabon): Airborne LVIS LiDAR + L-Band PolInSAR/NISAR", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGS / "fig5_lvis_polinsar_fusion.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
