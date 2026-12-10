"""Generate publication-grade figure showcasing Eq. (22) lateral GABA_A shunting & sharpening."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "figures"

# Okabe-Ito colorblind-safe palette
C_ISO = "#4D4D4D"  # dark gray: isolated (nbr = 0)
C_LOW = "#56B4E9"  # sky blue: light competition
C_MID = "#0072B2"  # deep blue: moderate competition
C_HIGH = "#003F6B"  # navy: strong competition
C_SIG = "#D55E00"  # vermilion: centered sigmoid
C_RAW = "#999999"  # gray: broad pre-lateral bump


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.1,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.25,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def lateral_gaba_from_u0(
    u0: np.ndarray,
    nbr_mean: np.ndarray | float,
    *,
    gamma: float = 1.0,
    g_l: float = 1.0,
    e_e: float = 2.0,
    e_i: float = -2.0,
) -> np.ndarray:
    """Exact Eq. (22) post-lateral potential u_lat given pre-lateral u_0 and neighbor mean."""
    g_exc = g_l * u0 / np.maximum(e_e - u0, 1e-6)
    g_lat = gamma * np.asarray(nbr_mean, dtype=np.float64)
    return (e_e * g_exc + e_i * g_lat) / (g_l + g_exc + g_lat)


def centered_sigmoid_relu(delta: np.ndarray, beta: float) -> np.ndarray:
    """ReLU(2 * sigmoid(beta * delta) - 1)."""
    return np.maximum(0.0, 2.0 / (1.0 + np.exp(-beta * delta)) - 1.0)


def main() -> None:
    configure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.4, 4.5))

    # ------------------------------------------------------------------
    # Panel (a): Family of adaptive shunting curves across neighbor activity
    # ------------------------------------------------------------------
    u0 = np.linspace(0.0, 1.65, 350)
    regimes = [
        (
            0.0,
            C_ISO,
            ":",
            1.9,
            "Isolated ($\\bar{y}_{\\mathcal{N}} = 0.0$): 100% drive",
        ),
        (0.3, C_LOW, "-", 2.1, "Light crowd ($\\bar{y}_{\\mathcal{N}} = 0.3$)"),
        (0.7, C_MID, "-", 2.3, "Moderate crowd ($\\bar{y}_{\\mathcal{N}} = 0.7$)"),
        (1.2, C_HIGH, "-", 2.4, "Strong crowd ($\\bar{y}_{\\mathcal{N}} = 1.2$)"),
    ]

    for nbr, color, ls, lw, lbl in regimes:
        y_out = np.maximum(0.0, lateral_gaba_from_u0(u0, nbr, gamma=1.0))
        ax0.plot(
            u0, y_out, color=color, linestyle=ls, linewidth=lw, label=lbl, zorder=4
        )

    # Mark dynamic zero-crossing thresholds on x-axis
    for nbr, color in [(0.3, C_LOW), (0.7, C_MID), (1.2, C_HIGH)]:
        # u_lat = 0 when g_exc = g_lat = nbr  =>  u0_thr = 2*nbr / (1 + nbr)
        u0_thr = (2.0 * nbr) / (1.0 + nbr)
        ax0.scatter(
            [u0_thr],
            [0.0],
            s=42,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=6,
        )

    ax0.annotate(
        "Adaptive threshold slides right\nwith crowd activity ($u_{0,\\mathrm{thr}} = \\frac{2\\gamma\\bar{y}}{1+\\gamma\\bar{y}}$)",
        xy=(2.0 * 0.7 / 1.7, 0.03),
        xytext=(0.44, 0.88),
        ha="center",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.28", "fc": "#F0F7FC", "ec": C_MID, "lw": 0.8},
        arrowprops={
            "arrowstyle": "->",
            "color": C_MID,
            "lw": 1.0,
            "connectionstyle": "arc3,rad=0.22",
        },
        zorder=7,
    )

    ax0.set_title("(a) Context-Dependent Threshold & Shunting (Eq. 22)", pad=8)
    ax0.set_xlabel("Pre-Lateral Membrane Potential $u_0$")
    ax0.set_ylabel("Post-Lateral Firing Output $y_j = \\mathrm{ReLU}(u_j)$")
    ax0.set_xlim(0.0, 1.65)
    ax0.set_ylim(-0.04, 1.70)
    ax0.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#CCCCCC")

    # ------------------------------------------------------------------
    # Panel (b): Spatial contrast sharpening of a blurry 1D stimulus bump
    # ------------------------------------------------------------------
    pos = np.arange(15, dtype=np.float64)
    center = 7.0
    # Broad pre-lateral bump (e.g., overlapping RFs in L_sm or V1_3)
    u0_bump = 1.30 * np.exp(-0.5 * ((pos - center) / 2.3) ** 2) + 0.12
    # Local neighborhood mean (radius 3 excluding self, matching 2D L_sm mask)
    nbr_bump = np.zeros_like(u0_bump)
    for i in range(len(pos)):
        mask = (np.abs(pos - i) <= 3.0) & (pos != i)
        nbr_bump[i] = u0_bump[mask].mean()

    u_lat_bump = lateral_gaba_from_u0(u0_bump, nbr_bump, gamma=1.0)
    y_gaba_bump = np.maximum(0.0, u_lat_bump)
    y_sig_bump = centered_sigmoid_relu(u0_bump - nbr_bump, beta=4.0)

    ax1.fill_between(pos, 0.0, u0_bump, color=C_RAW, alpha=0.22, zorder=1)
    ax1.plot(
        pos,
        u0_bump,
        color=C_RAW,
        linestyle=":",
        linewidth=2.0,
        marker="o",
        markersize=3.5,
        label="Pre-lateral drive $u_0$ (broad, 15/15 active)",
        zorder=3,
    )
    ax1.fill_between(pos, 0.0, y_gaba_bump, color=C_MID, alpha=0.20, zorder=2)
    ax1.plot(
        pos,
        y_gaba_bump,
        color=C_MID,
        linewidth=2.5,
        marker="s",
        markersize=4.5,
        label=f"Eq. (22) Lateral $\\mathrm{{GABA}}_A$ ({int((y_gaba_bump > 0).sum())}/15 active)",
        zorder=5,
    )
    ax1.plot(
        pos,
        y_sig_bump,
        color=C_SIG,
        linestyle="--",
        linewidth=2.0,
        marker="^",
        markersize=4.0,
        label=f"$\\mathrm{{ReLU}}(2\\sigma(4(u_0 - \\bar{{y}}_{{\\mathcal{{N}}}})) - 1)$ ({int((y_sig_bump > 0).sum())}/15 active)",
        zorder=4,
    )

    ax1.annotate(
        "Broad input collapses to\na sparse winner peak;\nsurround silenced to 0",
        xy=(7.0, float(y_gaba_bump[7])),
        xytext=(11.3, 1.02),
        ha="center",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.28", "fc": "#F0F7FC", "ec": C_MID, "lw": 0.8},
        arrowprops={
            "arrowstyle": "->",
            "color": C_MID,
            "lw": 1.0,
            "connectionstyle": "arc3,rad=-0.16",
        },
        zorder=7,
    )

    ax1.set_title("(b) Spatial Contrast Sharpening Across a 1D Sheet", pad=8)
    ax1.set_xlabel("Neuron Position in Topographic Sheet ($L_{\\mathrm{sm}}$ Motif)")
    ax1.set_ylabel("Firing Output $y_j$")
    ax1.set_xticks(pos[::2])
    ax1.set_xlim(-0.3, 14.3)
    ax1.set_ylim(-0.04, 1.92)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#CCCCCC")

    fig.suptitle(
        "Emergent Winner-Take-All via Hyperpolarizing Lateral $\\mathrm{GABA}_A$ Conductance (Eq. 22)",
        fontsize=11.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()

    for ext in ("pdf", "png"):
        out_path = OUT_DIR / f"lateral_gaba_vs_softmax.{ext}"
        kwargs = {"bbox_inches": "tight", "facecolor": "white"}
        if ext == "png":
            kwargs["dpi"] = 300
        fig.savefig(out_path, **kwargs)
    plt.close(fig)
    print(f"Saved redesigned lateral_gaba_vs_softmax.pdf and .png in {OUT_DIR}")


if __name__ == "__main__":
    main()
