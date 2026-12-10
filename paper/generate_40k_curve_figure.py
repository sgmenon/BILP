#!/usr/bin/env python3
"""Plot 0->40k MSE and Hit Rate learning curves for D2_v59_40k (PadW=3, 5 seeds).

Reads:  artifacts/paper1_ablations/v59_40k_trajectories.json
Writes: paper/figures/pong_40k_learning_curve.{pdf,png}
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TRAJ_PATH = ROOT / "artifacts" / "paper1_ablations" / "v59_40k_trajectories.json"
OUT_DIR = ROOT / "paper" / "figures"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "mathtext.fontset": "dejavusans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    setup_style()
    data = json.loads(TRAJ_PATH.read_text())
    runs = data["runs"]

    # Common eval grid: 0, 500 (calib exit), 4000, 8000, ..., 40000
    eval_steps = [0, 500] + list(range(4000, 40_001, 4000))
    # Also include 1000 if all seeds have it or interpolate calibration exit
    mse_mat = []
    eval_hit_mat = []
    play_starts = []
    for r in runs:
        play_starts.append(r["play_start_step"])
        by_step = {int(p["step"]): p for p in r["eval_points"]}
        mse_mat.append([by_step[s]["int_mse_gain_pct"] for s in eval_steps])
        eval_hit_mat.append([by_step[s]["eval_hit_pct"] for s in eval_steps])

    mse_arr = np.asarray(mse_mat, dtype=float)
    eval_hit_arr = np.asarray(eval_hit_mat, dtype=float)
    eval_k = np.asarray(eval_steps, dtype=float) / 1000.0

    # Online train points every 1,000 steps (start from max play_start_step so rolling window is active)
    train_steps = list(range(1000, 40_001, 1000))
    roll_mat = []
    cum_mat = []
    for r in runs:
        by_step = {int(p["step"]): p for p in r["train_points"]}
        roll_mat.append([by_step[s]["rolling100_train_hit_pct"] for s in train_steps])
        cum_mat.append([by_step[s]["cum_train_hit_pct"] for s in train_steps])
    roll_arr = np.asarray(roll_mat, dtype=float)
    np.asarray(cum_mat, dtype=float)
    train_k = np.asarray(train_steps, dtype=float) / 1000.0

    mean_play_start_k = float(np.mean(play_starts)) / 1000.0

    fig, (ax_mse, ax_hit) = plt.subplots(1, 2, figsize=(10.4, 4.1))

    # --- Panel (a): Interior Playfield IntMSE % ---
    c_mse = "#1F6FA8"
    mse_mean = mse_arr.mean(axis=0)
    mse_std = mse_arr.std(axis=0, ddof=0)

    ax_mse.axvspan(
        0,
        mean_play_start_k,
        color="#E8EDF2",
        alpha=0.75,
        zorder=0,
        label="Open-loop calibration",
    )
    for row in mse_arr:
        ax_mse.plot(eval_k, row, color=c_mse, alpha=0.22, lw=1.0, zorder=2)
    ax_mse.fill_between(
        eval_k,
        mse_mean - mse_std,
        mse_mean + mse_std,
        color=c_mse,
        alpha=0.20,
        zorder=3,
    )
    ax_mse.plot(
        eval_k,
        mse_mean,
        color=c_mse,
        lw=2.3,
        marker="o",
        ms=4.5,
        zorder=4,
        label="Playfield IntMSE (Mean ± 1 Std)",
    )
    ax_mse.axhline(15.0, color="#8C96A0", ls=":", lw=1.2, zorder=1)
    ax_mse.text(
        2.2, 16.5, "15% calib. exit", fontsize=7.6, color="#66707A", va="bottom"
    )

    ax_mse.annotate(
        f"40k: {mse_mean[-1]:+.1f}% ± {mse_std[-1]:.1f}%",
        xy=(40.0, mse_mean[-1]),
        xytext=(24.5, mse_mean[-1] - 11.0),
        fontsize=8.3,
        fontweight="bold",
        color=c_mse,
        arrowprops=dict(arrowstyle="->", color=c_mse, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=c_mse, alpha=0.92, lw=0.9),
    )

    ax_mse.set_title(
        "(a) Visual Prediction Accuracy (Playfield IntMSE)",
        fontsize=10.0,
        fontweight="bold",
        pad=8,
    )
    ax_mse.set_xlabel("Online Training Steps (×1,000)", fontsize=9.2)
    ax_mse.set_ylabel("Playfield IntMSE Improvement (%)", fontsize=9.2)
    ax_mse.set_xlim(0, 41.2)
    ax_mse.set_ylim(-5, 92)
    ax_mse.legend(
        loc="lower right",
        fontsize=7.8,
        frameon=True,
        facecolor="white",
        edgecolor="#D8DDE3",
    )

    # --- Panel (b): Hit Rate % (Eval + Rolling Online Train) ---
    c_eval = "#2A8C55"
    c_roll = "#D06B1C"

    eval_mean = eval_hit_arr.mean(axis=0)
    eval_std = eval_hit_arr.std(axis=0, ddof=0)
    roll_mean = roll_arr.mean(axis=0)
    roll_std = roll_arr.std(axis=0, ddof=0)
    mask_play = train_k >= max(1.0, mean_play_start_k)

    ax_hit.axvspan(0, mean_play_start_k, color="#E8EDF2", alpha=0.75, zorder=0)

    # Individual eval traces (subtle)
    for row in eval_hit_arr:
        ax_hit.plot(eval_k, row, color=c_eval, alpha=0.18, lw=0.9, zorder=2)

    # Rolling 100-rally online train hit rate
    ax_hit.fill_between(
        train_k[mask_play],
        roll_mean[mask_play] - roll_std[mask_play],
        roll_mean[mask_play] + roll_std[mask_play],
        color=c_roll,
        alpha=0.16,
        zorder=2,
    )
    ax_hit.plot(
        train_k[mask_play],
        roll_mean[mask_play],
        color=c_roll,
        lw=1.9,
        ls="--",
        zorder=3,
        label="Online Train Hit (100-rally window)",
    )

    # Frozen held-out eval hit rate
    ax_hit.fill_between(
        eval_k,
        eval_mean - eval_std,
        eval_mean + eval_std,
        color=c_eval,
        alpha=0.20,
        zorder=3,
    )
    ax_hit.plot(
        eval_k,
        eval_mean,
        color=c_eval,
        lw=2.3,
        marker="s",
        ms=4.3,
        zorder=4,
        label="Frozen Held-Out Eval Hit (Mean ± 1 Std)",
    )

    peak_vals = [r["final"]["peak_eval_hit_pct"] for r in runs]
    peak_mean, peak_std = float(np.mean(peak_vals)), float(np.std(peak_vals, ddof=0))
    ax_hit.annotate(
        f"40k Eval: {eval_mean[-1]:.1f}% ± {eval_std[-1]:.1f}%\nPeak Eval: {peak_mean:.1f}% ± {peak_std:.1f}%",
        xy=(40.0, eval_mean[-1]),
        xytext=(21.5, 34.0),
        fontsize=8.1,
        fontweight="bold",
        color=c_eval,
        arrowprops=dict(arrowstyle="->", color=c_eval, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=c_eval, alpha=0.92, lw=0.9),
    )

    ax_hit.set_title(
        "(b) Closed-Loop Motor Control (Hit Rate)",
        fontsize=10.0,
        fontweight="bold",
        pad=8,
    )
    ax_hit.set_xlabel("Online Training Steps (×1,000)", fontsize=9.2)
    ax_hit.set_ylabel("Paddle Hit Rate (%)", fontsize=9.2)
    ax_hit.set_xlim(0, 41.2)
    ax_hit.set_ylim(0, 104)
    ax_hit.legend(
        loc="lower right",
        fontsize=7.8,
        frameon=True,
        facecolor="white",
        edgecolor="#D8DDE3",
    )

    fig.suptitle(
        "40,000-Step Online Visual Pong Learning Trajectory (BILP, PadW = 3, n = 5 seeds)",
        fontsize=11.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out_path = OUT_DIR / f"pong_40k_learning_curve.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(
        f"Saved 40k learning curve figures to {OUT_DIR}/pong_40k_learning_curve.{{pdf,png}}"
    )


if __name__ == "__main__":
    main()
