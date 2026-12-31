"""Generate 300 dpi publication figures from afrisar-collocation-uq CSV outputs."""

from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
FIGS = ROOT / "outputs" / "figures"

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)

    # Figure 1: Multi-site Gabon field biomass distribution (40 real plots)
    p4 = TABLES / "gabon_4site_plot_summary.csv"
    if p4.exists():
        df = pd.read_csv(p4)
        fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=300)
        x = np.arange(len(df))
        bars = ax.bar(x, df["mean_agb_ha"], color=["#0e5a6d", "#2a9d8f", "#d95f02", "#5e4fa2"], width=0.58)
        for i, row in df.iterrows():
            ax.text(
                i,
                row["mean_agb_ha"] + 8,
                f"{row['mean_agb_ha']:.1f} Mg/ha\n(n={int(row['n_plots'])})",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(df["site"].tolist())
        ax.set_ylabel("Mean Plot Aboveground Biomass [Mg/ha]")
        ax.set_title("AfriSAR Gabon Field Plots: Four Tropical Sites (n = 40)", fontweight="bold", fontsize=11.5)
        ax.set_ylim(0, max(df["mean_agb_ha"]) * 1.24)
        fig.tight_layout()
        fig.savefig(FIGS / "fig1_gabon_4site_biomass.png")
        plt.close(fig)

    # Figure 2: Real Mondah stem-mapped plot-shift error by plot size (0.0625 ha vs 0.25 ha)
    pm = TABLES / "mondah_stem_shift_multiscale.csv"
    if pm.exists():
        df = pd.read_csv(pm)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2), dpi=300)
        colors = {25: "#d95f02", 50: "#0e5a6d"}
        labels = {25: "25 x 25 m (0.0625 ha)", 50: "50 x 50 m (0.25 ha)"}
        for side, g in df.groupby("subplot_side_m"):
            g = g.sort_values("sigma_m")
            ax1.plot(g["sigma_m"], g["rmse_agb_ha"], "o-", lw=2.2, color=colors.get(side, "#333"), label=labels.get(side, f"{side} m"))
            ax2.plot(g["sigma_m"], g["rel_rmse_pct"], "s-", lw=2.2, color=colors.get(side, "#333"), label=labels.get(side, f"{side} m"))

        ax1.set_xlabel("Plot-Center Geolocation Error 1-sigma [m]")
        ax1.set_ylabel("AGB RMSE [Mg/ha]")
        ax1.set_title("Absolute Biomass Error", fontweight="bold")
        ax1.legend(frameon=False)

        ax2.set_xlabel("Plot-Center Geolocation Error 1-sigma [m]")
        ax2.set_ylabel("Relative AGB RMSE [%]")
        ax2.set_title("Relative Biomass Error (Smaller Plots Amplify)", fontweight="bold")

        fig.suptitle("Real Tropical Stem-Map Geolocation Error Propagation (Mondah Forest, Gabon)", fontweight="bold", y=1.02)
        fig.tight_layout()
        fig.savefig(FIGS / "fig2_mondah_multiscale_shift_error.png", bbox_inches="tight")
        plt.close(fig)

    # Figure 3: LOPO 90% conformal uncertainty half-width vs error scale
    if pm.exists():
        df = pd.read_csv(pm)
        fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=300)
        colors = {25: "#d95f02", 50: "#0e5a6d"}
        labels = {25: "25 x 25 m (0.0625 ha)", 50: "50 x 50 m (0.25 ha)"}
        for side, g in df.groupby("subplot_side_m"):
            g = g.sort_values("sigma_m")
            ax.plot(g["sigma_m"], g["conformal_90_hw_ha"], "o-", lw=2.2, color=colors.get(side, "#333"), label=labels.get(side, f"{side} m"))
            for _, r in g.iterrows():
                ax.annotate(
                    f"{100*r['conformal_90_lopo_cov']:.0f}%",
                    (r["sigma_m"], r["conformal_90_hw_ha"]),
                    textcoords="offset points",
                    xytext=(0, 7),
                    ha="center",
                    fontsize=7.8,
                )
        ax.set_xlabel("Plot-Center Geolocation Error 1-sigma [m]")
        ax.set_ylabel("90% Conformal Half-Width [+/- Mg/ha]")
        ax.set_title("Leave-One-Plot-Out 90% Conformal Uncertainty Bounds (Labels = Actual Coverage)", fontweight="bold")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(FIGS / "fig3_conformal_lopo_bounds.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
