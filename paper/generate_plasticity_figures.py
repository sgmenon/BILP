"""Generate publication-grade Matplotlib charts for continual plasticity (P1-P4)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "artifacts" / "continual_plasticity"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "figures"

GROUPS = {
    "P1": [
        "p1_slip35_seed42.json|p1_slip35.json",
        "p1_slip35_seed43.json",
        "p1_slip35_seed44.json",
    ],
    "P2": [
        "p2_speed2_seed42.json|p2_speed2.json",
        "p2_speed2_seed43.json",
        "p2_speed2_seed44.json",
    ],
    "P3": [
        "p3_joint_sawtooth_seed42.json|p3_joint_sawtooth.json",
        "p3_joint_sawtooth_seed43.json",
        "p3_joint_sawtooth_seed44.json",
    ],
    "P4": [
        "p4_scratch_joint_seed42.json|p4_scratch_joint.json",
        "p4_scratch_joint_seed43.json",
        "p4_scratch_joint_seed44.json",
    ],
}

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "P1": "#0072B2",  # blue
    "P2": "#009E73",  # bluish green
    "P3": "#D55E00",  # vermilion
    "P4": "#4D4D4D",  # dark gray
    "blue_light": "#56B4E9",
    "purple": "#CC79A7",
    "amber": "#E69F00",
}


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
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.25,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_all_runs(data_dir: Path) -> dict[str, list[dict]]:
    data: dict[str, list[dict]] = {}
    for key, candidates in GROUPS.items():
        runs = []
        for spec in candidates:
            path = None
            for fn in spec.split("|"):
                cand = data_dir / fn
                if cand.exists():
                    path = cand
                    break
            if path is None:
                raise FileNotFoundError(
                    f"Missing plasticity JSON for {key}: none of {spec.split('|')} found in {data_dir}"
                )
            with path.open("r", encoding="utf-8") as f:
                runs.append(json.load(f))
        data[key] = runs
    return data


def save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out_path = out_dir / f"{stem}.{ext}"
        kwargs = {"bbox_inches": "tight", "facecolor": "white"}
        if ext == "png":
            kwargs["dpi"] = 300
        fig.savefig(out_path, **kwargs)
    plt.close(fig)


def phase_series(
    runs: list[dict], phase_idx: int, field: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (phase_step_k, mean, std_ddof0) filtering steps where any seed is None."""
    per_seed = []
    for run in runs:
        recs = [r for r in run["records"] if r["phase_idx"] == phase_idx]
        per_seed.append(recs)

    steps: list[float] = []
    vals: list[list[float]] = []
    n_pts = len(per_seed[0])
    for i in range(n_pts):
        row = [per_seed[s][i].get(field) for s in range(len(runs))]
        if any(v is None for v in row):
            continue
        steps.append(per_seed[0][i]["phase_step"] / 1000.0)
        vals.append([float(v) for v in row])

    arr = np.asarray(vals, dtype=np.float64)
    return (
        np.asarray(steps, dtype=np.float64),
        arr.mean(axis=1),
        arr.std(axis=1, ddof=0),
    )


def plot_convergence_speed(
    data: dict[str, list[dict]], out_dir: Path, paddle_width: int
) -> None:
    phases = [
        ("P1", 0, "P1\nSlip 35%"),
        ("P2", 0, "P2\nSpeed 2x"),
        ("P3", 0, "P3 Ph1\nSpeed 2x\n+ Slip 30%"),
        ("P3", 1, "P3 Ph2\nReturn\n(1x, 0%)"),
        ("P4", 0, "P4 Scratch\nSpeed 2x\n+ Slip 30%"),
    ]
    labels = [p[2] for p in phases]
    x = np.arange(len(phases), dtype=np.float64)
    width = 0.34
    jitters = np.array([-0.055, 0.0, 0.055])

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), sharey=True)
    panels = [
        (
            axes[0],
            "(a) Visual Prediction Re-Convergence Speed",
            "steps_to_80pct_peak_intmse",
            "steps_to_90pct_peak_intmse",
        ),
        (
            axes[1],
            "(b) Motor Control Re-Convergence Speed",
            "steps_to_80pct_peak_hit",
            "steps_to_90pct_peak_hit",
        ),
    ]

    for ax, title, f80, f90 in panels:
        vals80 = np.array(
            [
                [run["phase_summaries"][pidx][f80] / 1000.0 for run in data[g]]
                for g, pidx, _ in phases
            ],
            dtype=np.float64,
        )
        vals90 = np.array(
            [
                [run["phase_summaries"][pidx][f90] / 1000.0 for run in data[g]]
                for g, pidx, _ in phases
            ],
            dtype=np.float64,
        )

        m80, s80 = vals80.mean(axis=1), vals80.std(axis=1, ddof=0)
        m90, s90 = vals90.mean(axis=1), vals90.std(axis=1, ddof=0)

        ax.bar(
            x - width / 2,
            m80,
            width,
            yerr=[np.minimum(m80, s80), s80],
            capsize=3,
            color=PALETTE["P1"],
            alpha=0.88,
            edgecolor="#222222",
            linewidth=0.6,
            label="80% of Peak",
            error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
            zorder=3,
        )
        ax.bar(
            x + width / 2,
            m90,
            width,
            yerr=[np.minimum(m90, s90), s90],
            capsize=3,
            color=PALETTE["P3"],
            alpha=0.88,
            edgecolor="#222222",
            linewidth=0.6,
            label="90% of Peak",
            error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
            zorder=3,
        )

        for i in range(len(phases)):
            ax.scatter(
                np.full(3, x[i] - width / 2) + jitters,
                vals80[i],
                s=18,
                color="white",
                edgecolor="#111111",
                linewidth=0.8,
                zorder=5,
            )
            ax.scatter(
                np.full(3, x[i] + width / 2) + jitters,
                vals90[i],
                s=18,
                color="white",
                edgecolor="#111111",
                linewidth=0.8,
                zorder=5,
            )

            top80 = max(m80[i] + s80[i], float(vals80[i].max()))
            top90 = max(m90[i] + s90[i], float(vals90[i].max()))
            ax.text(
                x[i] - width / 2,
                top80 + 0.38,
                f"{m80[i]:.2f}k",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#1A1A1A",
            )
            ax.text(
                x[i] + width / 2,
                top90 + 0.38,
                f"{m90[i]:.2f}k",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#1A1A1A",
            )

        ax.set_title(title, pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 17.5)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Steps to Target (k, lower is faster)")
    axes[0].legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    # Forward-transfer speedup callout in Panel (b)
    p3_80 = float(
        np.mean(
            [run["phase_summaries"][0]["steps_to_80pct_peak_hit"] for run in data["P3"]]
        )
    )
    p4_80 = float(
        np.mean(
            [run["phase_summaries"][0]["steps_to_80pct_peak_hit"] for run in data["P4"]]
        )
    )
    speedup = p4_80 / max(p3_80, 1.0)
    axes[1].annotate(
        f"Pre-trained P3 Ph1 reaches 80% peak\n{speedup:.1f}x faster than Scratch P4 ({p3_80/1000:.2f}k vs {p4_80/1000:.2f}k)",
        xy=(x[2] - width / 2, p3_80 / 1000.0 + 0.8),
        xytext=(1.75, 13.6),
        ha="center",
        va="center",
        fontsize=8.0,
        bbox={
            "boxstyle": "round,pad=0.35",
            "fc": "#FFF8F0",
            "ec": PALETTE["P3"],
            "lw": 0.9,
        },
        arrowprops={
            "arrowstyle": "->",
            "color": PALETTE["P3"],
            "lw": 1.1,
            "connectionstyle": "arc3,rad=0.18",
        },
        zorder=6,
    )

    fig.suptitle(
        f"Continual Plasticity Re-Convergence Speed (16x16 Pong, PadW={paddle_width}, n = 3 seeds, Mean +/- Std)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_both(fig, out_dir, "plasticity_convergence_speed")


def plot_forward_transfer(
    data: dict[str, list[dict]], out_dir: Path, paddle_width: int
) -> None:
    base_hit = float(np.mean([r["baseline_step0"]["eval_hit_pct"] for r in data["P1"]]))
    base_mse = float(np.mean([r["baseline_step0"]["int_mse_pct"] for r in data["P1"]]))

    curves = [
        ("P1", 0, "P1: Slip 35% (1x, 0.35)", PALETTE["P1"], "-", 2.0),
        ("P2", 0, "P2: Speed 2x (2x, 0.00)", PALETTE["P2"], "-", 2.0),
        ("P3", 0, "P3 Ph1: Combined (2x, 30% slip)", PALETTE["P3"], "-", 2.2),
        ("P4", 0, "P4: Scratch (2x, 30% slip)", PALETTE["P4"], "--", 2.0),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
    specs = [
        (
            axes[0, 0],
            "int_mse_pct",
            "(a) Interior Visual Prediction (IntMSE %)",
            "IntMSE Gain (%)",
            base_mse,
            (0, 92),
        ),
        (
            axes[0, 1],
            "eval_hit_pct",
            "(b) Held-Out Evaluation Hit Rate (40 ep)",
            "Eval Hit (%)",
            base_hit,
            (10, max(78.0, base_hit + 10.0)),
        ),
        (
            axes[1, 0],
            "cum_train_hit_pct",
            "(c) Cumulative Online Train Hit Rate",
            "Cum Train Hit (%)",
            None,
            (10, 74),
        ),
        (
            axes[1, 1],
            "action_match_pct",
            "(d) Motor Action Match Rate",
            "Action Match (%)",
            None,
            (5, 58),
        ),
    ]

    legend_handles = []
    legend_labels = []

    for idx, (ax, field, title, ylabel, ref_val, ylim) in enumerate(specs):
        for g, pidx, label, color, ls, lw in curves:
            steps, mean, std = phase_series(data[g], pidx, field)
            (line,) = ax.plot(
                steps,
                mean,
                color=color,
                linestyle=ls,
                linewidth=lw,
                label=label,
                zorder=4,
            )
            ax.fill_between(
                steps, mean - std, mean + std, color=color, alpha=0.16, zorder=2
            )
            if idx == 0:
                legend_handles.append(line)
                legend_labels.append(label)

        if ref_val is not None:
            ref_line = ax.axhline(
                ref_val,
                color="#777777",
                linestyle=":",
                linewidth=1.2,
                zorder=1,
            )
            ax.text(
                14.8,
                ref_val + 1.5,
                f"Step-0 Baseline ({ref_val:.1f}%)",
                ha="right",
                va="bottom",
                fontsize=7.8,
                color="#555555",
            )
            if idx == 0:
                _ = ref_line

        ax.set_title(title, pad=6)
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 15.2)
        if field == "cum_train_hit_pct":
            y_hi = max(
                60.0,
                float(
                    np.max(
                        [
                            phase_series(data[g], 0, field)[1].max()
                            + phase_series(data[g], 0, field)[2].max()
                            for g, _, _, _, _, _ in curves
                        ]
                    )
                )
                + 4.0,
            )
            ax.set_ylim(ylim[0], y_hi)
        else:
            ax.set_ylim(*ylim)
        if idx >= 2:
            ax.set_xlabel("Phase Step (k)")

    # Concise forward-transfer callout in Panel (d)
    _, p3_am, _ = phase_series(data["P3"], 0, "action_match_pct")
    _, p4_am, _ = phase_series(data["P4"], 0, "action_match_pct")
    gap_am = float(p3_am[-1] - p4_am[-1])
    axes[1, 1].annotate(
        f"+{gap_am:.1f} pt final\nforward transfer",
        xy=(15.0, float(p3_am[-1])),
        xytext=(11.6, 54.0),
        ha="center",
        va="center",
        fontsize=8.0,
        bbox={
            "boxstyle": "round,pad=0.3",
            "fc": "#FFF8F0",
            "ec": PALETTE["P3"],
            "lw": 0.9,
        },
        arrowprops={"arrowstyle": "->", "color": PALETTE["P3"], "lw": 1.0},
    )

    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=4,
        frameon=False,
    )
    fig.suptitle(
        f"Forward Transfer Under Non-Stationary Shifts (16x16 Pong, PadW={paddle_width}, n = 3, Mean +/- 1 Std)",
        fontsize=11.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    save_both(fig, out_dir, "plasticity_forward_transfer")


def _p3_segment(
    runs: list[dict], phase_idx: int, field: str, offset_k: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    steps, mean, std = phase_series(runs, phase_idx, field)
    return steps + offset_k, mean, std


def plot_sawtooth_dynamics(
    data: dict[str, list[dict]], out_dir: Path, paddle_width: int
) -> None:
    p3 = data["P3"]
    base_hit = float(np.mean([r["baseline_step0"]["eval_hit_pct"] for r in p3]))
    base_mse = float(np.mean([r["baseline_step0"]["int_mse_pct"] for r in p3]))

    fig, axes = plt.subplots(3, 1, figsize=(9.5, 7.6), sharex=True)

    for ax in axes:
        ax.axvspan(0, 15, color="#FFF3E8", alpha=0.55, zorder=0)
        ax.axvspan(15, 25, color="#EEF7F2", alpha=0.55, zorder=0)
        ax.axvline(15, color="#333333", linestyle="--", linewidth=1.1, zorder=2)

    # Phase banner annotations on top axis
    axes[0].text(
        7.5,
        98.0,
        "Phase 1: Combined Shift (max_speed=2, slip=0.30)",
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color="#9C4200",
    )
    axes[0].text(
        20.0,
        98.0,
        "Phase 2: Return (1, 0.00)",
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color="#006B4F",
    )

    # Panel (a): IntMSE% & Eval Hit%
    ax0 = axes[0]
    for offset, pidx, label_suffix in [(0.0, 0, True), (15.0, 1, False)]:
        x_m, m_m, s_m = _p3_segment(p3, pidx, "int_mse_pct", offset)
        x_h, m_h, s_h = _p3_segment(p3, pidx, "eval_hit_pct", offset)
        ax0.plot(
            x_m,
            m_m,
            color=PALETTE["P1"],
            linewidth=2.1,
            label="IntMSE %" if label_suffix else None,
            zorder=4,
        )
        ax0.fill_between(
            x_m, m_m - s_m, m_m + s_m, color=PALETTE["P1"], alpha=0.16, zorder=2
        )
        ax0.plot(
            x_h,
            m_h,
            color=PALETTE["P3"],
            linewidth=2.1,
            label="Eval Hit %" if label_suffix else None,
            zorder=4,
        )
        ax0.fill_between(
            x_h, m_h - s_h, m_h + s_h, color=PALETTE["P3"], alpha=0.16, zorder=2
        )

    # Retention probes during Phase 1
    xb_m, mb_m, sb_m = _p3_segment(p3, 0, "base_int_mse_pct", 0.0)
    xb_h, mb_h, sb_h = _p3_segment(p3, 0, "base_eval_hit_pct", 0.0)
    ax0.errorbar(
        xb_m,
        mb_m,
        yerr=sb_m,
        fmt="D",
        markersize=5.0,
        capsize=3,
        color="#004C78",
        ecolor="#004C78",
        elinewidth=1.0,
        label="Baseline Retain IntMSE %",
        zorder=6,
    )
    ax0.errorbar(
        xb_h,
        mb_h,
        yerr=sb_h,
        fmt="s",
        markersize=4.8,
        capsize=3,
        color="#8F3B00",
        ecolor="#8F3B00",
        elinewidth=1.0,
        label="Baseline Retain Hit %",
        zorder=6,
    )
    ax0.axhline(
        base_mse,
        color=PALETTE["P1"],
        linestyle=":",
        linewidth=1.1,
        alpha=0.85,
        label=f"Step-0 IntMSE ({base_mse:.1f}%)",
    )
    ax0.axhline(
        base_hit,
        color=PALETTE["P3"],
        linestyle=":",
        linewidth=1.1,
        alpha=0.85,
        label=f"Step-0 Eval Hit ({base_hit:.1f}%)",
    )
    ax0.set_title("(a) Sawtooth Performance Recovery and Baseline Retention", pad=6)
    ax0.set_ylabel("Score / Gain (%)")
    ax0.set_ylim(0, 105)
    ax0.legend(
        loc="lower left", ncol=3, fontsize=7.6, framealpha=0.94, edgecolor="#CCCCCC"
    )

    # Panel (b): Adaptive Kp,w wake-up switch
    ax1 = axes[1]
    peak_km_val = 0.0
    peak_km_x = 12.0
    end_km_val = 0.0
    base_km_val = 0.0
    for offset, pidx, show_lbl in [(0.0, 0, True), (15.0, 1, False)]:
        x_km, m_km, s_km = _p3_segment(p3, pidx, "mean_kpw_l_motor", offset)
        x_ks, m_ks, s_ks = _p3_segment(p3, pidx, "mean_kpw_l_sm", offset)
        if pidx == 0:
            base_km_val = float(m_km[0])
            idx_pk = int(np.argmax(m_km))
            peak_km_val = float(m_km[idx_pk])
            peak_km_x = float(x_km[idx_pk])
        else:
            end_km_val = float(m_km[-1])
        ax1.plot(
            x_km,
            m_km,
            color=PALETTE["P3"],
            linewidth=2.2,
            label="mean Kp,w (L_motor)" if show_lbl else None,
            zorder=4,
        )
        ax1.fill_between(
            x_km, m_km - s_km, m_km + s_km, color=PALETTE["P3"], alpha=0.16, zorder=2
        )
        ax1.plot(
            x_ks,
            m_ks,
            color=PALETTE["P1"],
            linewidth=2.0,
            label="mean Kp,w (L_sm)" if show_lbl else None,
            zorder=4,
        )
        ax1.fill_between(
            x_ks, m_ks - s_ks, m_ks + s_ks, color=PALETTE["P1"], alpha=0.16, zorder=2
        )

    ratio_km = peak_km_val / max(base_km_val, 1e-8)
    ax1.annotate(
        f"~{ratio_km:.0f}x shock wake-up\n({base_km_val:.4f} -> {peak_km_val:.4f})",
        xy=(peak_km_x, peak_km_val),
        xytext=(max(4.5, peak_km_x - 3.0), 0.105),
        ha="center",
        fontsize=8.0,
        bbox={
            "boxstyle": "round,pad=0.28",
            "fc": "white",
            "ec": PALETTE["P3"],
            "lw": 0.8,
        },
        arrowprops={
            "arrowstyle": "->",
            "color": PALETTE["P3"],
            "lw": 1.0,
            "connectionstyle": "arc3,rad=0.15",
        },
        zorder=6,
    )
    ax1.annotate(
        f"Relaxes back to {end_km_val:.4f}",
        xy=(23.8, end_km_val + 0.002),
        xytext=(21.0, 0.068),
        ha="center",
        fontsize=8.0,
        bbox={
            "boxstyle": "round,pad=0.28",
            "fc": "white",
            "ec": PALETTE["P2"],
            "lw": 0.8,
        },
        arrowprops={"arrowstyle": "->", "color": PALETTE["P2"], "lw": 1.0},
        zorder=6,
    )
    ax1.set_title(
        "(b) Adaptive Persistence Gain Kp,w Automatic Wake-Up and Relaxation", pad=6
    )
    ax1.set_ylabel("Mean Kp,w")
    ax1.set_ylim(-0.008, 0.228)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC")

    # Panel (c): Mean weight & dormant units
    ax2 = axes[2]
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)

    h_left, l_left = [], []
    h_right, l_right = [], []
    dorm_max = 0.0
    for offset, pidx, show_lbl in [(0.0, 0, True), (15.0, 1, False)]:
        x_w, m_w, s_w = _p3_segment(p3, pidx, "mean_w_overall", offset)
        x_dv, m_dv, s_dv = _p3_segment(p3, pidx, "dormant_pct_v1_2", offset)
        x_ds, m_ds, s_ds = _p3_segment(p3, pidx, "dormant_pct_l_sm", offset)
        dorm_max = max(dorm_max, float((m_dv + s_dv).max()), float((m_ds + s_ds).max()))

        (hw,) = ax2.plot(
            x_w,
            m_w,
            color=PALETTE["P2"],
            linewidth=2.1,
            label="Mean Weight (mean_w, left)" if show_lbl else None,
            zorder=4,
        )
        ax2.fill_between(
            x_w, m_w - s_w, m_w + s_w, color=PALETTE["P2"], alpha=0.16, zorder=2
        )

        (hdv,) = ax2_r.plot(
            x_dv,
            m_dv,
            color=PALETTE["P4"],
            linestyle="--",
            linewidth=1.8,
            label="Dormant V1_2 % (right)" if show_lbl else None,
            zorder=3,
        )
        (hds,) = ax2_r.plot(
            x_ds,
            m_ds,
            color=PALETTE["purple"],
            linestyle="-.",
            linewidth=1.9,
            label="Dormant L_sm % (right)" if show_lbl else None,
            zorder=3,
        )
        ax2_r.fill_between(
            x_ds,
            np.maximum(0.0, m_ds - s_ds),
            m_ds + s_ds,
            color=PALETTE["purple"],
            alpha=0.14,
            zorder=1,
        )
        if show_lbl:
            h_left.append(hw)
            l_left.append("Mean Weight (left axis)")
            h_right.extend([hdv, hds])
            l_right.extend(["Dormant V1_2 % (right)", "Dormant L_sm % (right)"])

    ax2.set_title("(c) Bounded Weights and Zero Plasticity Collapse", pad=6)
    ax2.set_ylabel("Mean Weight (w)")
    ax2.set_ylim(0.10, 0.165)
    ax2_r.set_ylabel("Dormant Units (%)")
    ax2_r.set_ylim(-0.3, max(6.2, dorm_max * 1.12))
    ax2.set_xlabel("Global Step Across A -> B -> A Regime Shifts (k)")
    ax2.set_xlim(0, 25.0)
    ax2.legend(
        h_left + h_right,
        l_left + l_right,
        loc="upper left",
        ncol=3,
        fontsize=7.8,
        framealpha=0.94,
        edgecolor="#CCCCCC",
    )

    fig.suptitle(
        f"P3 Sawtooth Regime Shift Dynamics: A -> B -> A (16x16 Pong, PadW={paddle_width}, n = 3, Mean +/- 1 Std)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    save_both(fig, out_dir, "plasticity_sawtooth_dynamics")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Matplotlib figures for continual plasticity Pong runs"
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--paddle-width", type=int, default=None)
    args = parser.parse_args()

    configure_style()
    data = load_all_runs(args.data_dir)
    pw = (
        args.paddle_width
        if args.paddle_width is not None
        else int(data["P1"][0].get("config", {}).get("paddle_width", 3))
    )
    plot_convergence_speed(data, args.out_dir, pw)
    plot_forward_transfer(data, args.out_dir, pw)
    plot_sawtooth_dynamics(data, args.out_dir, pw)
    print(f"Generated PadW={pw} figures in {args.out_dir}")


if __name__ == "__main__":
    main()
