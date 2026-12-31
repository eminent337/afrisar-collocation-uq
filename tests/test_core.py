import numpy as np
import pandas as pd

from afrisar_uq.core import (
    parse_afri_dms,
    propagate_stem_shift_errors,
    split_conformal_quantile,
    window_agb_ha,
)


def test_parse_afri_dms_formats():
    lat = parse_afri_dms("00,35076°")
    assert lat is not None and abs(lat - (35 / 60 + 7.6 / 3600)) < 1e-6
    lon = parse_afri_dms("09° 20' 26.4")
    assert lon is not None and abs(lon - (9 + 20 / 60 + 26.4 / 3600)) < 1e-6
    assert parse_afri_dms("NA") is None


def test_window_agb_ha_exact():
    x = np.array([10.0, 20.0, 80.0])
    y = np.array([10.0, 20.0, 80.0])
    agb_kg = np.array([1000.0, 500.0, 9000.0])
    # 50x50 m = 0.25 ha centered at (25, 25) includes first two trees = 1.5 Mg / 0.25 ha = 6.0
    val = window_agb_ha(x, y, agb_kg, cx=25.0, cy=25.0, side_m=50.0)
    assert abs(val - 6.0) < 1e-9


def test_propagate_and_conformal_monotonic():
    rng = np.random.default_rng(7)
    n = 300
    df = pd.DataFrame(
        {
            "plot": ["P1"] * n,
            "x": rng.uniform(0, 100, size=n),
            "y": rng.uniform(0, 100, size=n),
            "m_agb": rng.exponential(400.0, size=n),
        }
    )
    res = propagate_stem_shift_errors(df, side_m=25.0, sigmas_m=[2.0, 10.0], n_per_plot=4, n_draws=10, seed=1)
    assert not res.empty
    rmse_2 = float(np.sqrt(np.mean(res[res["sigma_m"] == 2.0]["err_agb_ha"] ** 2)))
    rmse_10 = float(np.sqrt(np.mean(res[res["sigma_m"] == 10.0]["err_agb_ha"] ** 2)))
    assert rmse_10 > rmse_2
    q90 = split_conformal_quantile(res[res["sigma_m"] == 10.0]["abs_err_ha"].to_numpy(), alpha=0.10)
    assert q90 > 0
