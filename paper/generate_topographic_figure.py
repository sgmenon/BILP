"""Generate a 2D topographic sparse connectivity diagram with lateral GABA_A neighborhood."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

OUT_DIR = Path(__file__).resolve().parent / "figures"

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GABA = "#8E2468"  # deep magenta/purple for inhibitory lateral GABA_A
C_GRID = "#C8CFD6"
C_NODE = "#9AA5B1"

# Orthographic 3D -> 2D camera projection matrix from explicit azimuth & elevation angles
AZIMUTH_DEG = 24.0
ELEVATION_DEG = 17.0
_AZ = np.deg2rad(AZIMUTH_DEG)
_EL = np.deg2rad(ELEVATION_DEG)
PROJ_MATRIX = np.array(
    [
        [np.cos(_AZ), np.sin(_AZ), 0.0],
        [-np.sin(_EL) * np.sin(_AZ), np.sin(_EL) * np.cos(_AZ), np.cos(_EL)],
    ],
    dtype=np.float64,
)


def iso_project(
    gx: np.ndarray | float, gy: np.ndarray | float, z: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D grid coordinates (gx, gy, z) onto 2D screen space via PROJ_MATRIX."""
    gx_a, gy_a, z_a = np.broadcast_arrays(
        np.asarray(gx, dtype=np.float64),
        np.asarray(gy, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
    )
    pts = np.stack([gx_a.ravel(), gy_a.ravel(), z_a.ravel()], axis=0)
    xy = PROJ_MATRIX @ pts
    return xy[0].reshape(gx_a.shape), xy[1].reshape(gx_a.shape)


def draw_projected_circle(
    ax: plt.Axes,
    cx: float,
    cy: float,
    radius: float,
    z: float,
    *,
    color: str,
    alpha_fill: float = 0.14,
    linestyle: str = "--",
    linewidth: float = 1.0,
    zorder: int = 2,
) -> None:
    """Draw a true circle in 3D grid coordinates projected through PROJ_MATRIX."""
    theta = np.linspace(0.0, 2.0 * np.pi, 96)
    px, py = iso_project(cx + radius * np.cos(theta), cy + radius * np.sin(theta), z)
    poly = Polygon(
        np.column_stack([px, py]),
        closed=True,
        facecolor=color,
        edgecolor=color,
        linestyle=linestyle,
        linewidth=linewidth,
        alpha=alpha_fill,
        zorder=zorder,
    )
    ax.add_patch(poly)
    ax.plot(
        px,
        py,
        color=color,
        linestyle=linestyle,
        linewidth=linewidth,
        alpha=0.75,
        zorder=zorder + 1,
    )


def draw_sheet(
    ax: plt.Axes,
    side: int,
    z: float,
    *,
    face_color: str,
    edge_color: str,
    label: str,
    label_offset_y: float = 0.0,
) -> None:
    pad = 0.55
    corners_g = [
        (-pad, -pad),
        (side - 1 + pad, -pad),
        (side - 1 + pad, side - 1 + pad),
        (-pad, side - 1 + pad),
    ]
    corners_xy = [
        tuple(float(v) for v in iso_project(cx, cy, z)) for cx, cy in corners_g
    ]
    poly = Polygon(
        corners_xy,
        closed=True,
        facecolor=face_color,
        edgecolor=edge_color,
        linewidth=1.1,
        alpha=0.88,
        zorder=1,
    )
    ax.add_patch(poly)

    for i in range(side):
        x0, y0 = iso_project(i, 0, z)
        x1, y1 = iso_project(i, side - 1, z)
        ax.plot([x0, x1], [y0, y1], color=C_GRID, linewidth=0.55, alpha=0.7, zorder=2)
        x0, y0 = iso_project(0, i, z)
        x1, y1 = iso_project(side - 1, i, z)
        ax.plot([x0, x1], [y0, y1], color=C_GRID, linewidth=0.55, alpha=0.7, zorder=2)

    gx, gy = np.meshgrid(np.arange(side), np.arange(side))
    px, py = iso_project(gx.ravel(), gy.ravel(), z)
    ax.scatter(px, py, s=26, color="white", edgecolor=C_NODE, linewidth=0.9, zorder=3)

    lx, ly = iso_project(side - 0.3, (side - 1) * 0.55, z)
    ax.text(
        float(lx) + 0.55,
        float(ly) + label_offset_y,
        label,
        fontsize=9.5,
        fontweight="bold",
        color="#222222",
        va="center",
        ha="left",
    )


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    side = 7
    z_prev = 0.0
    z_curr = 3.25

    fig, ax = plt.subplots(figsize=(9.6, 5.5))
    ax.set_aspect("equal")
    ax.axis("off")

    draw_sheet(
        ax,
        side,
        z_prev,
        face_color="#F5F7FA",
        edge_color="#8C99A6",
        label="Previous Layer $\\ell - 1$\n(2D Topographic Input)",
        label_offset_y=-0.1,
    )
    draw_sheet(
        ax,
        side,
        z_curr,
        face_color="#F0F6FB",
        edge_color="#5B7C99",
        label="Current Layer $\\ell$\n(Unshared Microcolumns\n+ Lateral $\\mathrm{GABA}_A$)",
        label_offset_y=0.05,
    )

    rng = np.random.default_rng(7)
    gx_all, gy_all = np.meshgrid(np.arange(side), np.arange(side))
    coords = np.stack([gx_all.ravel(), gy_all.ravel()], axis=1)

    targets = [
        (
            (2, 2),
            C_BLUE,
            "Target neuron $j_1$\n(sparse local RF + lateral $\\mathrm{GABA}_A$)",
        ),
        ((4, 4), C_ORANGE, "Target neuron $j_2$\n(overlapping RF, unshared weights)"),
    ]

    for (tx, ty), color, lbl in targets:
        dist2 = (coords[:, 0] - tx) ** 2 + (coords[:, 1] - ty) ** 2
        probs = np.exp(-dist2 / (2.0 * 1.25**2))
        local_idx = np.where(dist2 <= 4.5)[0]
        weights = probs[local_idx] / probs[local_idx].sum()
        chosen = rng.choice(
            local_idx, size=min(9, len(local_idx)), replace=False, p=weights
        )
        center_idx = int(np.where((coords[:, 0] == tx) & (coords[:, 1] == ty))[0][0])
        if center_idx not in chosen:
            chosen = np.append(chosen[:-1], center_idx)

        # Projected circular Gaussian RF footprint on previous layer
        draw_projected_circle(
            ax, tx, ty, radius=1.85, z=z_prev, color=color, alpha_fill=0.14, zorder=2
        )

        # Feedforward sparse edges from layer l-1 -> target neuron on layer l
        cx_t, cy_t = iso_project(tx, ty, z_curr)
        for idx_s in chosen:
            sx, sy = coords[idx_s]
            px, py = iso_project(sx, sy, z_prev)
            d = np.hypot(sx - tx, sy - ty)
            lw = max(0.8, 2.2 - 0.55 * d)
            alpha = max(0.38, 0.90 - 0.22 * d)
            ax.plot(
                [float(px), float(cx_t)],
                [float(py), float(cy_t)],
                color=color,
                linewidth=lw,
                alpha=alpha,
                zorder=4,
            )
            ax.scatter(
                [float(px)],
                [float(py)],
                s=44,
                color=color,
                edgecolor="white",
                linewidth=0.8,
                zorder=5,
            )

        # Draw intra-layer lateral GABA_A inhibitory neighborhood N(j_1) on Layer l
        if (tx, ty) == (2, 2):
            draw_projected_circle(
                ax,
                tx,
                ty,
                radius=1.52,
                z=z_curr,
                color=C_GABA,
                alpha_fill=0.14,
                linestyle="-",
                linewidth=1.1,
                zorder=4,
            )
            nbr_mask = (dist2 > 0) & (dist2 <= 2.1)
            for idx_n in np.where(nbr_mask)[0]:
                nx, ny = coords[idx_n]
                npx, npy = iso_project(nx, ny, z_curr)
                # Slightly arched intra-layer inhibitory connection from neighbor -> j_1
                mid_x = 0.5 * (float(npx) + float(cx_t))
                mid_y = 0.5 * (float(npy) + float(cy_t)) + 0.14
                t_arc = np.linspace(0.0, 1.0, 20)
                arc_x = (
                    (1 - t_arc) ** 2 * float(npx)
                    + 2 * (1 - t_arc) * t_arc * mid_x
                    + t_arc**2 * float(cx_t)
                )
                arc_y = (
                    (1 - t_arc) ** 2 * float(npy)
                    + 2 * (1 - t_arc) * t_arc * mid_y
                    + t_arc**2 * float(cy_t)
                )
                ax.plot(
                    arc_x,
                    arc_y,
                    color=C_GABA,
                    linestyle="--",
                    linewidth=1.25,
                    alpha=0.88,
                    zorder=6,
                )
                ax.scatter(
                    [float(npx)],
                    [float(npy)],
                    s=46,
                    color=C_GABA,
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=6,
                )

            # Callout for lateral GABA_A neighborhood
            nx_ref, ny_ref = iso_project(1.0, 3.0, z_curr)
            ax.annotate(
                "Lateral $\\mathrm{GABA}_A$ neighborhood $\\mathcal{N}(j_1)$\n(fixed inhibitory shunting, Eq. 22)",
                xy=(float(nx_ref), float(ny_ref) + 0.08),
                xytext=(0.15, 5.15),
                ha="center",
                fontsize=8.1,
                bbox={
                    "boxstyle": "round,pad=0.3",
                    "fc": "#FAF0F6",
                    "ec": C_GABA,
                    "lw": 0.9,
                },
                arrowprops={
                    "arrowstyle": "->",
                    "color": C_GABA,
                    "lw": 1.1,
                    "connectionstyle": "arc3,rad=0.14",
                },
                zorder=9,
            )

        # Highlight target neuron on top sheet
        ax.scatter(
            [float(cx_t)],
            [float(cy_t)],
            s=120,
            color=color,
            edgecolor="#111111",
            linewidth=1.25,
            zorder=8,
        )

        if color == C_BLUE:
            ax.annotate(
                "Target neuron $j_1$\n(feedforward RF + lateral inhibition)",
                xy=(float(cx_t), float(cy_t) + 0.14),
                xytext=(4.35, 5.35),
                ha="center",
                fontsize=8.1,
                bbox={
                    "boxstyle": "round,pad=0.28",
                    "fc": "#F0F7FC",
                    "ec": color,
                    "lw": 0.9,
                },
                arrowprops={
                    "arrowstyle": "->",
                    "color": color,
                    "lw": 1.1,
                    "connectionstyle": "arc3,rad=-0.12",
                },
                zorder=9,
            )
        else:
            ax.annotate(
                lbl,
                xy=(float(cx_t), float(cy_t) + 0.14),
                xytext=(8.35, 5.15),
                ha="center",
                fontsize=8.1,
                bbox={
                    "boxstyle": "round,pad=0.28",
                    "fc": "#FFF5EE",
                    "ec": color,
                    "lw": 0.9,
                },
                arrowprops={
                    "arrowstyle": "->",
                    "color": color,
                    "lw": 1.1,
                    "connectionstyle": "arc3,rad=-0.10",
                },
                zorder=9,
            )

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=C_BLUE,
            lw=2.0,
            label="Feedforward sparse RF ($\\ell - 1 \\to \\ell$, unshared)",
        ),
        Line2D(
            [0],
            [0],
            color=C_GABA,
            lw=1.5,
            ls="--",
            label="Lateral $\\mathrm{GABA}_A$ shunting ($\\mathcal{N}(j) \\to j$ in layer $\\ell$)",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, -0.02),
        ncol=2,
        fontsize=8.2,
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
    )

    ax.set_xlim(-1.8, 12.6)
    ax.set_ylim(-1.65, 6.05)
    ax.set_title(
        "2D Topographic Feedforward Receptive Fields and Lateral $\\mathrm{GABA}_A$ Neighborhood",
        fontsize=11.3,
        fontweight="bold",
        pad=6,
    )
    fig.tight_layout()

    for ext in ("pdf", "png"):
        out_path = OUT_DIR / f"topographic_2d_connectivity.{ext}"
        kwargs = {"bbox_inches": "tight", "facecolor": "white"}
        if ext == "png":
            kwargs["dpi"] = 300
        fig.savefig(out_path, **kwargs)
    plt.close(fig)
    print(f"Saved updated topographic_2d_connectivity.pdf and .png in {OUT_DIR}")


if __name__ == "__main__":
    main()
