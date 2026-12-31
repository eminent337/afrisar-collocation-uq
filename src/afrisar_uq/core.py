"""Core geometry, stem-level plot-shift simulation, and conformal UQ helpers.

Operates on real stem-mapped AfriSAR Mondah field plots (x, y in UTM meters,
per-stem AGB in kg) so geolocation error is evaluated directly by shifting
square plot windows over real individual tropical trees rather than synthetic
raster smoothing.
"""

from __future__ import annotations

import math
import re
from typing import Iterable

import numpy as np
import pandas as pd


def parse_afri_dms(value: str) -> float | None:
    """Parse ORNL AfriSAR compact DMS strings like ``00,35076°`` or ``00° 35' 07.6``.

    Returns decimal degrees or ``None`` if unparseable.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    s = str(value).strip().replace("°", "").replace("'", " ").replace('"', " ")
    if not s or s.upper() == "NA":
        return None

    # Format 1: DD,MMSSd (e.g., 00,35076 -> 00 deg 35 min 07.6 sec)
    m = re.fullmatch(r"(-?\d+),(\d{4,})", s)
    if m:
        deg = float(m.group(1))
        rest = m.group(2)
        minutes = float(rest[:2])
        sec_str = rest[2:]
        seconds = float(sec_str[:2] + "." + sec_str[2:]) if len(sec_str) > 2 else float(sec_str)
        sign = -1.0 if deg < 0 or str(m.group(1)).startswith("-") else 1.0
        return sign * (abs(deg) + minutes / 60.0 + seconds / 3600.0)

    # Format 2: space-separated D M S
    parts = [p for p in re.split(r"[\s]+", s) if p]
    if len(parts) == 3:
        try:
            deg, minutes, seconds = map(float, parts)
            sign = -1.0 if deg < 0 else 1.0
            return sign * (abs(deg) + minutes / 60.0 + seconds / 3600.0)
        except ValueError:
            return None

    # Format 3: plain decimal degrees
    try:
        return float(s.replace(",", "."))
    except ValueError:
        return None


def window_agb_ha(
    x: np.ndarray,
    y: np.ndarray,
    agb_kg: np.ndarray,
    cx: float,
    cy: float,
    side_m: float,
) -> float:
    """Compute AGB density (Mg/ha) inside a square window centered at (cx, cy)."""
    half = side_m / 2.0
    mask = (np.abs(x - cx) <= half) & (np.abs(y - cy) <= half)
    area_ha = (side_m * side_m) / 10_000.0
    return float(np.sum(agb_kg[mask]) / 1_000.0 / area_ha)


def sample_interior_windows(
    trees_df: pd.DataFrame,
    side_m: float,
    max_shift_m: float,
    n_per_plot: int = 8,
    seed: int = 42,
) -> list[dict]:
    """Generate real interior square subplots per 1-ha plot with room to shift.

    Guarantees that shifted windows of half-width ``side_m / 2`` shifted by up
    to ``max_shift_m`` stay strictly inside each plot's stem-mapped extent so
    boundary truncation never biases error estimates upward.
    """
    rng = np.random.default_rng(seed)
    windows: list[dict] = []
    half = side_m / 2.0
    margin = half + max_shift_m

    for plot_id, grp in trees_df.groupby("plot"):
        x = grp["x"].to_numpy(dtype=float)
        y = grp["y"].to_numpy(dtype=float)
        agb = grp["m_agb"].to_numpy(dtype=float)
        xmin, xmax = float(np.min(x)), float(np.max(x))
        ymin, ymax = float(np.min(y)), float(np.max(y))
        if (xmax - xmin) <= 2.0 * margin or (ymax - ymin) <= 2.0 * margin:
            continue

        cxs = rng.uniform(xmin + margin, xmax - margin, size=n_per_plot)
        cys = rng.uniform(ymin + margin, ymax - margin, size=n_per_plot)
        for i, (cx, cy) in enumerate(zip(cxs, cys)):
            true_agb = window_agb_ha(x, y, agb, float(cx), float(cy), side_m)
            windows.append(
                {
                    "plot": str(plot_id),
                    "win_id": f"{plot_id}_{side_m:.0f}m_{i}",
                    "side_m": float(side_m),
                    "area_ha": (side_m * side_m) / 10_000.0,
                    "cx": float(cx),
                    "cy": float(cy),
                    "true_agb_ha": true_agb,
                }
            )
    return windows


def propagate_stem_shift_errors(
    trees_df: pd.DataFrame,
    side_m: float,
    sigmas_m: Iterable[float],
    n_per_plot: int = 8,
    n_draws: int = 12,
    seed: int = 42,
) -> pd.DataFrame:
    """Propagate isotropic Gaussian plot-center errors across real stem maps."""
    sigmas = list(sigmas_m)
    max_shift = max(sigmas) * 1.5
    windows = sample_interior_windows(
        trees_df,
        side_m=side_m,
        max_shift_m=max_shift,
        n_per_plot=n_per_plot,
        seed=seed,
    )
    grouped = {
        str(pid): (
            grp["x"].to_numpy(dtype=float),
            grp["y"].to_numpy(dtype=float),
            grp["m_agb"].to_numpy(dtype=float),
        )
        for pid, grp in trees_df.groupby("plot")
    }

    rng = np.random.default_rng(seed + 1)
    rows: list[dict] = []
    for w in windows:
        x, y, agb = grouped[w["plot"]]
        for sigma in sigmas:
            raw_dx = rng.normal(0.0, sigma, size=n_draws)
            raw_dy = rng.normal(0.0, sigma, size=n_draws)
            clipped = (np.abs(raw_dx) > max_shift) | (np.abs(raw_dy) > max_shift)
            dx = np.clip(raw_dx, -max_shift, max_shift)
            dy = np.clip(raw_dy, -max_shift, max_shift)
            for ex, ey, was_clip in zip(dx, dy, clipped):
                obs_agb = window_agb_ha(x, y, agb, w["cx"] + float(ex), w["cy"] + float(ey), side_m)
                rows.append(
                    {
                        "plot": w["plot"],
                        "win_id": w["win_id"],
                        "side_m": float(side_m),
                        "area_ha": w["area_ha"],
                        "sigma_m": float(sigma),
                        "clipped": bool(was_clip),
                        "true_agb_ha": w["true_agb_ha"],
                        "obs_agb_ha": obs_agb,
                        "err_agb_ha": obs_agb - w["true_agb_ha"],
                        "abs_err_ha": abs(obs_agb - w["true_agb_ha"]),
                    }
                )
    return pd.DataFrame(rows)


def split_conformal_quantile(abs_errors: np.ndarray, alpha: float = 0.10) -> float:
    """Finite-sample split conformal quantile at miscoverage level ``alpha``."""
    arr = np.asarray(abs_errors, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        return float("nan")
    q = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(arr, q))
