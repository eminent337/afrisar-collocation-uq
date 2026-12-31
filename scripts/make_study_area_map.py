"""Generate a publication-grade 3-panel spatial study-area map of Mondah Forest, Gabon.

All 3 rasters are reprojected onto one identical WGS84 (EPSG:4326) grid so every
field plot, river bend, and forest boundary aligns pixel-for-pixel across panels:
  (A) AfriSAR 50 m AGB map (Mg/ha)
  (B) Airborne LVIS LiDAR RH98 canopy height (25 m, m)
  (C) L-band PolInSAR cross-pol HV backscatter (dB)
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
from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.warp import Resampling, reproject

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


def reproject_to_wgs84(
    path: pathlib.Path,
    dst_bounds: tuple[float, float, float, float],
    width: int = 560,
    height: int = 480,
    valid_min: float | None = None,
    valid_max: float | None = None,
) -> np.ndarray:
    west, south, east, north = dst_bounds
    dst_transform = transform_from_bounds(west, south, east, north, width, height)
    dst = np.full((height, width), np.nan, dtype=np.float32)

    with rasterio.open(path) as src:
        src_arr = src.read(1).astype(np.float32)
        if src.nodata is not None:
            src_arr[src_arr == src.nodata] = np.nan
        if valid_min is not None:
            src_arr[src_arr < valid_min] = np.nan
        if valid_max is not None:
            src_arr[src_arr > valid_max] = np.nan
        reproject(
            source=src_arr,
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=np.nan,
            dst_transform=dst_transform,
            dst_crs="EPSG:4326",
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    return dst


def add_scale_bar_and_north_arrow(ax: plt.Axes, bounds: tuple[float, float, float, float]) -> None:
    west, south, east, north = bounds
    mid_lat = 0.5 * (south + north)
    deg_per_km_lon = 1.0 / (111.320 * np.cos(np.radians(mid_lat)))
    bar_km = 2.0
    bar_deg = bar_km * deg_per_km_lon

    x0 = west + 0.34 * (east - west)
    y0 = south + 0.06 * (north - south)
    ax.plot([x0, x0 + bar_deg], [y0, y0], color="#111111", lw=2.8, solid_capstyle="butt", zorder=6)
    ax.plot([x0, x0], [y0 - 0.0014, y0 + 0.0014], color="#111111", lw=1.6, zorder=6)
    ax.plot([x0 + bar_deg, x0 + bar_deg], [y0 - 0.0014, y0 + 0.0014], color="#111111", lw=1.6, zorder=6)
    ax.text(
        x0 + bar_deg / 2,
        y0 + 0.0026,
        "2 km",
        ha="center",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color="#111111",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.8),
        zorder=6,
    )

    nx = east - 0.07 * (east - west)
    ny_base = north - 0.14 * (north - south)
    ny_tip = north - 0.06 * (north - south)
    ax.annotate(
        "",
        xy=(nx, ny_tip),
        xytext=(nx, ny_base),
        arrowprops=dict(arrowstyle="-|>", color="#111111", lw=1.8, mutation_scale=13),
        zorder=6,
    )
    ax.text(
        nx,
        ny_tip + 0.0012,
        "N",
        ha="center",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color="#111111",
        zorder=6,
    )


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    p1 = pd.read_csv(
        RAW / "mondah_field" / "Mondah_Field_Data_Plot-1ha.csv",
        na_values=["-9999", -9999, "NA", ""],
    )
    t_to_ll = Transformer.from_crs("EPSG:32632", "EPSG:4326", always_xy=True)

    lons, lats = [], []
    for _, r in p1.iterrows():
        c = wkt_centroid(r.get("p_geom", ""))
        if c is None:
            continue
        lo, la = t_to_ll.transform(c[0], c[1])
        lons.append(lo)
        lats.append(la)

    pad_x = 0.014
    pad_y = 0.012
    bounds = (min(lons) - pad_x, min(lats) - pad_y, max(lons) + pad_x, max(lats) + pad_y)
    extent = [bounds[0], bounds[2], bounds[1], bounds[3]]

    agb = reproject_to_wgs84(RAW / "agb_maps" / "Mondah_AGB_50m.tif", bounds, valid_min=0.0, valid_max=700.0)
    rh98 = reproject_to_wgs84(
        RAW / "sensors" / "lvis2_mond_2016022020160308_l3a1_RH98_e32732_v0301_r025m.tif",
        bounds,
        valid_min=0.0,
        valid_max=65.0,
    )
    hv = reproject_to_wgs84(
        RAW / "sensors" / "mondah_cross_pol_backscatter.tif",
        bounds,
        valid_min=-35.0,
        valid_max=0.0,
    )

    plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.35), dpi=300, sharex=True, sharey=True)

    panels = [
        (axes[0], agb, "YlGn", 0, 400, "(A) AfriSAR 50 m AGB [Mg/ha]", "Mg/ha", "#d95f02", "n = 14/15 covered"),
        (axes[1], rh98, "viridis", 0, 45, "(B) LVIS LiDAR RH98 Height [m]", "meters", "#ff595e", "n = 13/15 covered"),
        (axes[2], hv, "magma", -24, -8, "(C) L-Band PolInSAR HV [dB]", "dB", "#00f5d4", "n = 14/15 covered"),
    ]

    for i, (ax, arr, cmap_name, vmin, vmax, title, cblabel, pcolor, note) in enumerate(panels):
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad(color="#f0f1f3")
        ax.set_facecolor("#f0f1f3")
        im = ax.imshow(arr, extent=extent, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper", aspect="equal")
        ax.scatter(
            lons,
            lats,
            s=44,
            facecolor="none",
            edgecolor=pcolor,
            lw=1.7,
            zorder=5,
            label="1-ha field plots (n = 15)",
        )
        ax.set_title(title, fontweight="bold", fontsize=10.5, pad=6)
        ax.set_xlabel("Longitude [deg E]", fontsize=9.2)
        if i == 0:
            ax.set_ylabel("Latitude [deg N]", fontsize=9.2)
            add_scale_bar_and_north_arrow(ax, bounds)
            ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")
        ax.text(
            0.97,
            0.03,
            note,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.6,
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cccccc", alpha=0.9),
            zorder=6,
        )
        ax.tick_params(axis="x", labelrotation=20, labelsize=8.3)
        ax.tick_params(axis="y", labelsize=8.3)
        cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.025, shrink=0.90)
        cb.set_label(cblabel, fontsize=8.4)
        cb.ax.tick_params(labelsize=8.0)

    fig.suptitle(
        "Mondah Forest, Gabon (WGS84 / EPSG:4326): 15 Real 1-ha Field Plots Across Three NASA Remote Sensing Layers",
        fontweight="bold",
        fontsize=11.6,
        y=0.975,
    )
    fig.text(
        0.5,
        0.008,
        "Gray = raster nodata / airborne flight-swath edges (source of n=14/15 and n=13/15 coverage counts). All panels share one identical WGS84 extent.",
        ha="center",
        va="bottom",
        fontsize=7.9,
        color="#555555",
    )
    fig.subplots_adjust(left=0.055, right=0.965, bottom=0.17, top=0.84, wspace=0.22)

    out = FIGS / "fig0_mondah_study_area_maps.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
