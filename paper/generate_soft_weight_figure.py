"""Generate publication-grade Matplotlib figure illustrating Eq. (soft_weight)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "figures"

PALETTE = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "amber": "#E69F00",
    "purple": "#CC79A7",
    "gray": "#6E6E6E",
}


def soft_bounded_update(
    w: np.ndarray, mu: np.ndarray, w_max: float = 1.0
) -> np.ndarray:
    """Apply Eq. (soft_weight) elementwise for arrays w and mu."""
    out = w.copy()
    pos = mu > 0
    neg = mu < 0
    gap_pos = np.maximum(w_max - w, 1e-12)
    gap_neg = np.maximum(w, 1e-12)
    out = np.where(pos, w_max - gap_pos * np.exp(-mu / gap_pos), out)
    out = np.where(neg, gap_neg * np.exp(mu / gap_neg), out)
    return out


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def build_figure(out_dir: Path) -> None:
    configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), constrained_layout=True)

    # Panel (a): Applied delta_w = w_new - w vs. requested step mu_ij across current weights
    mu = np.linspace(-0.4, 0.4, 401)
    w_levels = [
        (0.15, PALETTE["vermilion"], r"$w_{ij}=0.15$"),
        (0.50, PALETTE["blue"], r"$w_{ij}=0.50$"),
        (0.85, PALETTE["green"], r"$w_{ij}=0.85$"),
    ]
    ax1.axhline(0.0, color="#BBBBBB", lw=0.8, zorder=1)
    ax1.axvline(0.0, color="#BBBBBB", lw=0.8, zorder=1)
    ax1.plot(
        mu,
        mu,
        linestyle="--",
        color=PALETTE["gray"],
        lw=1.2,
        label=r"Linear ($\Delta w_{ij}=\mu_{ij}$)",
        zorder=2,
    )

    for w0, color, label in w_levels:
        w_arr = np.full_like(mu, w0)
        dw = soft_bounded_update(w_arr, mu) - w_arr
        ax1.plot(mu, dw, color=color, lw=2.0, label=label, zorder=3)

    ax1.set_xlim(-0.4, 0.4)
    ax1.set_ylim(-0.32, 0.32)
    ax1.set_xlabel(r"Requested weight step $\mu_{ij}[t]$")
    ax1.set_ylabel(r"Applied weight change $\Delta w_{ij}[t]$")
    ax1.set_title(r"a. Smooth saturation near $w_{\min}$ and $w_{\max}=1$")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#DDDDDD")

    # Panel (b): New weight w_new vs. current weight w across fixed step magnitudes
    w_grid = np.linspace(1e-4, 0.9999, 401)
    ax2.plot(
        w_grid,
        w_grid,
        linestyle="--",
        color=PALETTE["gray"],
        lw=1.2,
        label=r"No change ($\mu_{ij}=0$)",
        zorder=2,
    )

    step_specs = [
        (0.25, PALETTE["blue"], "-", r"$\mu_{ij}=+0.25$ (potentiation)"),
        (0.10, PALETTE["amber"], "-", r"$\mu_{ij}=+0.10$"),
        (-0.10, PALETTE["purple"], "-", r"$\mu_{ij}=-0.10$"),
        (-0.25, PALETTE["vermilion"], "-", r"$\mu_{ij}=-0.25$ (depression)"),
    ]
    for mu_val, color, ls, label in step_specs:
        w_new = soft_bounded_update(w_grid, np.full_like(w_grid, mu_val))
        ax2.plot(
            w_grid, w_new, color=color, linestyle=ls, lw=1.9, label=label, zorder=3
        )

    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_xlabel(r"Current weight $w_{ij}$")
    ax2.set_ylabel(r"Updated weight $w_{ij}^{\mathrm{new}}$")
    ax2.set_title(r"b. Updated weight remains strictly within $(0, 1)$")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#DDDDDD")

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "soft_weight_update.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "soft_weight_update.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    build_figure(args.out_dir)


if __name__ == "__main__":
    main()
