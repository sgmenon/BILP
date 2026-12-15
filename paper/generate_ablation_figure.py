"""Generate publication-grade Matplotlib summary figure for Moving Dot & Pong ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "artifacts" / "paper1_ablations"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "figures"

PALETTE = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "gray": "#7A7A7A",
    "amber": "#E69F00",
    "sky": "#56B4E9",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.2,
            "axes.titlesize": 10.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.25,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _mean_std(runs: list[dict], key: str) -> tuple[float, float]:
    vals = np.asarray([float(r[key]) for r in runs], dtype=np.float64)
    return float(vals.mean()), float(vals.std(ddof=0))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate ablation summary figure for Moving Dot and 16x16 Pong"
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    configure_style()
    md = json.loads((args.data_dir / "moving_dot.json").read_text(encoding="utf-8"))[
        "variants"
    ]
    dp = json.loads((args.data_dir / "deep.json").read_text(encoding="utf-8"))[
        "variants"
    ]
    pg = json.loads((args.data_dir / "pong.json").read_text(encoding="utf-8"))[
        "variants"
    ]
    fn = json.loads((args.data_dir / "final_v59.json").read_text(encoding="utf-8"))[
        "variants"
    ]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(12.2, 6.6), gridspec_kw={"width_ratios": [1.0, 1.18]}
    )

    # ------------------------------------------------------------------
    # Panel (a): Moving Dot 1L / 2L / 3L MSE Impr %
    # ------------------------------------------------------------------
    a_items = [
        (md["A1_full_bilp"]["runs"], "1L Full BILP (A1)", True, ""),
        (md["A2_frozen_hidden"]["runs"], "1L Frozen Hidden (A2)", False, ""),
        (md["A6_dense_narrow"]["runs"], "1L Dense Narrow (A6)", False, ""),
        (md["A7_inactive_edges"]["runs"], "1L No Elig. Gate (A7)", False, ""),
        (dp["B1a_2L_conductance"]["runs"], "2L Conductance (B1a)", True, ""),
        (dp["B1b_2L_additive"]["runs"], "2L Additive (B1b)", False, ""),
        (dp["B2a_3L_plasticity_replay"]["runs"], "3L Conductance + dw (B2a)", True, ""),
        (dp["B2b_3L_additive"]["runs"], "3L Additive (B2b)", False, " (collapse)"),
        (
            dp["B2d_3L_frozen_hidden"]["runs"],
            "3L Frozen Hidden (B2d)",
            False,
            "",
        ),
        (dp["B3_3L_net_diff_on_off"]["runs"], "3L Net-Diff [e,-e] (B3)", False, ""),
    ]

    # Add gentle vertical spacing between 1L, 2L, and 3L blocks (top to bottom)
    y_a = np.array([10.5, 9.5, 8.5, 7.5, 5.8, 4.8, 3.1, 2.1, 1.1, 0.1])
    means_a, stds_a, labels_a, colors_a, notes_a = [], [], [], [], []
    for runs, lbl, is_base, note in a_items:
        m, s = _mean_std(runs, "mse_impr_pct")
        means_a.append(m)
        stds_a.append(s)
        labels_a.append(lbl)
        colors_a.append(PALETTE["blue"] if is_base else PALETTE["amber"])
        notes_a.append(note)

    m_arr = np.asarray(means_a)
    s_arr = np.asarray(stds_a)
    ax_a.barh(
        y_a,
        m_arr,
        height=0.68,
        xerr=[np.minimum(m_arr, s_arr), s_arr],
        capsize=2.5,
        color=colors_a,
        alpha=0.88,
        edgecolor="#222222",
        linewidth=0.6,
        error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
        zorder=3,
    )
    for yv, mv, sv, note in zip(y_a, m_arr, s_arr, notes_a, strict=False):
        ax_a.text(
            mv + sv + 1.5,
            yv,
            f"{mv:.1f}%{note}",
            va="center",
            ha="left",
            fontsize=7.8,
            color="#1A1A1A",
        )

    ax_a.axhline(6.65, color="#CCCCCC", linestyle="-", linewidth=0.8, zorder=1)
    ax_a.axhline(3.95, color="#CCCCCC", linestyle="-", linewidth=0.8, zorder=1)
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels(labels_a)
    ax_a.set_xlim(0, 108)
    ax_a.set_ylim(-0.6, 11.2)
    ax_a.set_xlabel("Persistence-Relative MSE Improvement (%)")
    ax_a.set_title("(a) Multi-Layer Predictive Scaling (Moving Dot 1L-3L)", pad=8)
    ax_a.set_axisbelow(True)

    # ------------------------------------------------------------------
    # Panel (b): 16x16 Pong Mechanistic Ablations (IntMSE % vs Eval Hit %)
    # ------------------------------------------------------------------
    b_items = [
        ("C1_full_bilp", "Full BILP (C1, Base)"),
        ("C7a_stellate_softmax", "Masked Softmax WTA (C7a)"),
        ("C7b_hard_argmax_wta", "Hard Argmax WTA (C7b)"),
        ("C7d_lateral_gaba_05", "Weak GABA_A g=0.5 (C7d)"),
        ("C7c_no_wta", "No Lateral WTA (C7c)"),
        ("C6_net_diff_on_off", "Net-Diff [e,-e] V1 (C6)"),
        ("C5_no_synaptic_bias", "No Synaptic Bias (C5)"),
        ("C3_additive", "Additive Integ. (C3)"),
        ("C3b_additive_lmotor_softmax", "Add. + Softmax Mot. (C3b)"),
        ("C4_unlocked_gaba", "Unlocked GABA Bias (C4)"),
        ("C8_non_tonic_lmotor", "Non-Tonic Motor (C8)"),
        ("C9_no_kd", "No Deriv. K_D=0 (C9)"),
        ("C10a_cosine_kp", "Cosine K_P (C10a)"),
        ("C10b_fixed_kp", "No DA Capture (C10b)"),
        ("C11_no_ki", "No Elastic K_I (C11)"),
    ]
    n_b = len(b_items)
    y_b = np.arange(n_b - 1, -1, -1, dtype=np.float64) * 1.15
    bar_h = 0.42

    mse_m, mse_s, hit_m, hit_s, labels_b = [], [], [], [], []
    for vid, lbl in b_items:
        runs = pg[vid]["runs"]
        mm, ms = _mean_std(runs, "int_mse_gain_pct")
        hm, hs = _mean_std(runs, "eval_hit_pct")
        mse_m.append(mm)
        mse_s.append(ms)
        hit_m.append(hm)
        hit_s.append(hs)
        labels_b.append(lbl)

    mse_m_a = np.asarray(mse_m)
    mse_s_a = np.asarray(mse_s)
    hit_m_a = np.asarray(hit_m)
    hit_s_a = np.asarray(hit_s)

    ax_b.barh(
        y_b + bar_h / 2,
        mse_m_a,
        height=bar_h,
        xerr=[np.minimum(mse_m_a, mse_s_a), mse_s_a],
        capsize=2.0,
        color=PALETTE["blue"],
        alpha=0.88,
        edgecolor="#222222",
        linewidth=0.5,
        label="Playfield IntMSE % (15k)",
        error_kw={"elinewidth": 0.8, "ecolor": "#222222"},
        zorder=3,
    )
    ax_b.barh(
        y_b - bar_h / 2,
        hit_m_a,
        height=bar_h,
        xerr=[np.minimum(hit_m_a, hit_s_a), hit_s_a],
        capsize=2.0,
        color=PALETTE["vermilion"],
        alpha=0.88,
        edgecolor="#222222",
        linewidth=0.5,
        label="50-Ep Eval Hit % (15k)",
        error_kw={"elinewidth": 0.8, "ecolor": "#222222"},
        zorder=3,
    )

    # Reference lines: 40k V59 and Online Backprop CNNs
    v59_40k_mse, _ = _mean_std(fn["D2_v59_40k"]["runs"], "int_mse_gain_pct")
    cnn_sgd_mse, _ = _mean_std(pg["C2a_online_cnn_sgd"]["runs"], "int_mse_gain_pct")
    cnn_adam_mse, _ = _mean_std(pg["C2b_online_cnn_adam"]["runs"], "int_mse_gain_pct")

    ax_b.axvline(
        v59_40k_mse, color=PALETTE["green"], linestyle="--", linewidth=1.4, zorder=4
    )
    ax_b.axvline(
        cnn_sgd_mse, color=PALETTE["gray"], linestyle=":", linewidth=1.2, zorder=2
    )
    ax_b.axvline(cnn_adam_mse, color="#333333", linestyle="-.", linewidth=1.2, zorder=2)

    y_top_low = y_b[0] + 0.72
    y_top_hi = y_b[0] + 1.48
    ax_b.text(
        v59_40k_mse - 1.0,
        y_top_low,
        f"BILP 40k\n{v59_40k_mse:.1f}%",
        ha="right",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
        color=PALETTE["green"],
    )
    ax_b.text(
        cnn_sgd_mse - 1.0,
        y_top_hi,
        f"CNN SGD {cnn_sgd_mse:.1f}%",
        ha="right",
        va="bottom",
        fontsize=7.1,
        color="#555555",
    )
    ax_b.text(
        cnn_adam_mse + 1.0,
        y_top_low,
        f"CNN Adam\n{cnn_adam_mse:.1f}%",
        ha="left",
        va="bottom",
        fontsize=7.1,
        color="#222222",
    )

    ax_b.axhline(y_b[0] - 0.58, color="#CCCCCC", linestyle="-", linewidth=0.8, zorder=1)
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(labels_b)
    ax_b.set_xlim(0, 118)
    ax_b.set_ylim(-0.65, y_b[0] + 2.35)
    ax_b.set_xlabel("Score / Prediction Improvement (%)")
    ax_b.set_title(
        "(b) Closed-Loop 16x16 Pong Mechanistic Ablations (15k) vs. 40k & CNN", pad=8
    )
    ax_b.legend(
        loc="upper left",
        ncol=1,
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
    )
    ax_b.set_axisbelow(True)

    fig.suptitle(
        "Architectural and Local Plasticity Ablations (n = 3 seeds, Mean +/- 1 Std)",
        fontsize=11.4,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out_path = args.out_dir / f"ablation_summary.{ext}"
        kwargs = {"bbox_inches": "tight", "facecolor": "white"}
        if ext == "png":
            kwargs["dpi"] = 300
        fig.savefig(out_path, **kwargs)
    plt.close(fig)
    print(f"Generated ablation_summary figures in {args.out_dir}")


if __name__ == "__main__":
    main()
