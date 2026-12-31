"""Generate a 3-panel spatial study-area map of Mondah Forest, Gabon:
  (A) AfriSAR 50 m AGB map (Mg/ha) + real 15 1-ha field plots
  (B) Airborne LVIS LiDAR RH98 canopy height (25 m, m) + real 15 1-ha plots
  (C) L-band PolInSAR cross-pol HV backscatter (dB) + real 15 1-ha plots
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
from rasterio.windows import from_bounds

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FIGS = ROOT / "outputs" / "figures"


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


def read_crop(path: pathlib.Path, bounds: tuple[float, float, float, float], vmax_clip: float | None = None):
    with rasterio.open(path) as src:
        win = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
        arr = src.read(1, window=win, boundless=True, fill_value=np.nan).astype(float)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        if vmax_clip is not None:
            arr[(arr < 0) | (arr > vmax_clip)] = np.nan
        wtransform = src.window_transform(win)
        left = wtransform.c
        top = wtransform.f
        right = left + wtransform.a * arr.shape[1]
        bottom = top + wtransform.e * arr.shape[0]
        return arr, (left, right, bottom, top)


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    p1 = pd.read_csv(RAW / "mondah_field" / "Mondah_Field_Data_Plot-1ha.csv", na_values=["-9999", -9999, "NA", ""])

    t_utm_n_to_s = Transformer.from_crs("EPSG:32632", "EPSG:32732", always_xy=True)
    t_utm_n_to_ll = Transformer.from_crs("EPSG:32632", "EPSG:4326", always_xy=True)

    xs_n, ys_n, xs_s, ys_s, lons, lats, agbs, names = [], [], [], [], [], [], [], []
    for _, r in p1.iterrows():
        c = wkt_centroid(r.get("p_geom", ""))
        if c is None:
            continue
        x, y = c
        xs, ys = t_utm_n_to_s.transform(x, y)
        lo, la = t_utm_n_to_ll.transform(x, y)
        xs_n.append(x)
        ys_n.append(y)
        xs_s.append(xs)
        ys_s.append(ys)
        lons.append(lo)
        lats.append(la)
        agbs.append(float(r["agbd_ha"]) if pd.notna(r.get("agbd_ha")) else np.nan)
        names.append(str(r["plot"]))

    pad_n = 1800.0
    b_32632 = (min(xs_n) - pad_n, min(ys_n) - pad_n, max(xs_n) + pad_n, max(ys_n) + pad_n)
    b_32732 = (min(xs_s) - pad_n, min(ys_s) - pad_n, max(xs_s) + pad_n, max(ys_s) + pad_n)
    pad_ll = 1800.0 / 111_320.0
    b_4326 = (min(lons) - pad_ll, min(lats) - pad_ll, max(lons) + pad_ll, max(lats) + pad_ll)

    agb_arr, agb_ext = read_crop(RAW / "agb_maps" / "Mondah_AGB_50m.tif", b_32632, vmax_clip=700.0)
    rh_arr, rh_ext = read_crop(
        RAW / "sensors" / "lvis2_mond_2016022020160308_l3a1_RH98_e32732_v0301_r025m.tif",
        b_32732,
        vmax_clip=65.0,
    )
    hv_arr, hv_ext = read_crop(RAW / "sensors" / "mondah_cross_pol_backscatter.tif", b_4326)
    hv_arr[(hv_arr < -35) | (hv_arr > 0)] = np.nan

    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.6), dpi=300)

    # Panel A: 50 m AGB
    ax = axes[0]
    im = ax.imshow(agb_arr, extent=[e / 1000 for e in agb_ext], cmap="YlGn", vmin=0, vmax=400, origin="upper")
    ax.scatter([x / 1000 for x in xs_n], [y / 1000 for y in ys_n], s=42, facecolor="none", edgecolor="#d95f02", lw=1.6, label="1-ha Field Plots (n=15)")
    ax.set_title("(A) AfriSAR 50 m AGB [Mg/ha]", fontweight="bold", fontsize=10.8)
    ax.set_xlabel("UTM 32N Easting [km]")
    ax.set_ylabel("UTM 32N Northing [km]")
    cb = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
    cb.set_label("Mg/ha", fontsize=8.8)
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.88)

    # Panel B: 25 m LVIS LiDAR RH98
    ax = axes[1]
    im = ax.imshow(rh_arr, extent=[e / 1000 for e in rh_ext], cmap="viridis", vmin=0, vmax=45, origin="upper")
    ax.scatter([x / 1000 for x in xs_s], [y / 1000 for y in ys_s], s=42, facecolor="none", edgecolor="#ff595e", lw=1.6)
    ax.set_title("(B) LVIS LiDAR RH98 Height [m]", fontweight="bold", fontsize=10.8)
    ax.set_xlabel("UTM 32S Easting [km]")
    ax.set_ylabel("UTM 32S Northing [km]")
    cb = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
    cb.set_label("meters", fontsize=8.8)

    # Panel C: L-band PolInSAR HV backscatter
    ax = axes[2]
    im = ax.imshow(hv_arr, extent=hv_ext, cmap="magma", vmin=-24, vmax=-8, origin="upper")
    ax.scatter(lons, lats, s=42, facecolor="none", edgecolor="#00f5d4", lw=1.6)
    ax.set_title("(C) L-Band PolInSAR HV [dB]", fontweight="bold", fontsize=10.8)
    ax.set_xlabel("Longitude [deg E]")
    ax.set_ylabel("Latitude [deg N]")
    cb = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
    cb.set_label("dB", fontsize=8.8)
    ax.tick_params(axis="x", labelrotation=20)

    fig.suptitle("Mondah Forest Study Area (Gabon): 15 Real 1-ha Field Plots Overlaid on Remote Sensing Layers", fontweight="bold", y=1.02, fontsize=12)
    fig.tight_layout()
    out = FIGS / "fig0_mondah_study_area_maps.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
