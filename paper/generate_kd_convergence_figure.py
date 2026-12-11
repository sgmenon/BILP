#!/usr/bin/env python3
"""Generate 0->15k convergence curves comparing C1 (K_D=0.25) vs C9 (K_D=0) on Pong.

Writes:
  artifacts/paper1_ablations/kd_15k_trajectories.json
  paper/figures/kd_convergence.{pdf,png}
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRAJ_PATH = ROOT / "artifacts" / "paper1_ablations" / "kd_15k_trajectories.json"
OUT_DIR = ROOT / "paper" / "figures"

SEEDS = [42, 43, 44]
KDS = [0.25, 0.0]


def run_single_trajectory(task: tuple[float, int]) -> dict[str, Any]:
    kd, seed = task
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import torch
    from torch import Tensor

    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    torch.manual_seed(seed)

    from experiments.paper1_ablations import _interior_mse_and_rms_gain
    from experiments.pong.env import Pong16x16
    from experiments.pong.network import DirectFeedbackV1CerebellarPong
    from experiments.pong.train_pong import evaluate_pong

    observations = 15_000
    paddle_width = 3
    eval_seed_offset = 999

    model = DirectFeedbackV1CerebellarPong(
        grid_size=16,
        v1_orientations=8,
        v1_2_channels=8,
        v1_2_mode="local",
        v1_mask_mode="lines",
        sm_side=16,
        sm_channels=2,
        sm_connectivity=0.08,
        sm_sigma=0.16,
        sm_layout="2d",
        use_cerebellum=False,
        bias_integral_gain=1.5e-4,
        seed=seed,
    )
    model.derivative_gain = kd

    calib_env = Pong16x16(
        paddle_width=paddle_width, max_speed=1, physics=False, seed=seed + 10
    )
    calib_frames: list[Tensor] = []
    for i in range(120):
        step_act = (
            0
            if i % 2 == 0
            else int(torch.randint(-1, 2, (1,), generator=calib_env.generator).item())
        )
        calib_frames.append(calib_env.step(step_act).frame)

    t0 = time.perf_counter()
    model.calibrate(calib_frames)

    eval_points: list[dict[str, float]] = []
    train_points: list[dict[str, float]] = []

    def eval_50(step: int) -> None:
        saved_int = model._integrals_advanced
        m = evaluate_pong(
            model,
            episodes=50,
            paddle_width=paddle_width,
            max_speed=1,
            physics=False,
            seed=seed + eval_seed_offset,
        )
        model._integrals_advanced = saved_int
        int_mse, int_rms = _interior_mse_and_rms_gain(m)
        eval_points.append(
            {
                "step": float(step),
                "eval_hit_pct": float(m.hit_rate),
                "int_mse_gain_pct": float(int_mse),
                "int_rms_gain_pct": float(int_rms),
                "abs_lat_err": float(m.mean_abs_lateral_err),
            }
        )

    eval_50(0)

    train_env = Pong16x16(
        paddle_width=paddle_width, max_speed=1, physics=False, seed=seed + 1
    )
    info = train_env.reset(randomize=True)
    model.reset_state()

    calib_steps = 2000
    in_calibration = True
    play_start_step = 0
    play_hits = 0
    play_misses = 0
    recent_outcomes: deque[int] = deque(maxlen=100)

    for step in range(1, observations + 1):
        if in_calibration:
            action = int(
                torch.randint(-1, 2, (1,), generator=train_env.generator).item()
            )
            rec = model.forward(info.frame)
            model.correct(rec)
            model.apply_motor_efference(action)
            info = train_env.step(action)
            if info.miss:
                model.reset_state()
            if step % 500 == 0 or step >= calib_steps:
                cal_m = evaluate_pong(
                    model,
                    episodes=24,
                    paddle_width=paddle_width,
                    max_speed=1,
                    physics=False,
                    seed=seed + eval_seed_offset,
                )
                cal_int, _ = _interior_mse_and_rms_gain(cal_m)
                if cal_int >= 15.0 or step >= calib_steps:
                    in_calibration = False
                    play_start_step = step
                    model.reset_state()
                    info = train_env.reset(randomize=True)
        else:
            play_steps = max(0, step - play_start_step)
            progress = min(1.0, play_steps / 8000.0)
            motor_noise = 0.08 * (1.0 - progress) + 0.015 * progress
            rec = model.forward(
                info.frame,
                motor_noise_std=motor_noise,
                generator=train_env.generator,
            )
            model.correct(rec)
            action = model.select_action(rec.motor_out)
            info = train_env.step(action)
            if info.hit or info.miss:
                model.correct_impact(
                    rec,
                    hit=info.hit,
                    miss=info.miss,
                    impact_error=info.impact_error,
                )
                if info.hit:
                    play_hits += 1
                    recent_outcomes.append(1)
                else:
                    play_misses += 1
                    recent_outcomes.append(0)
                    model.reset_state()

        if step % 1000 == 0:
            eval_50(step)
            cum_hit = 100.0 * play_hits / max(play_hits + play_misses, 1)
            roll_hit = (
                100.0 * sum(recent_outcomes) / len(recent_outcomes)
                if recent_outcomes
                else 0.0
            )
            train_points.append(
                {
                    "step": float(step),
                    "cum_train_hit_pct": float(cum_hit),
                    "rolling100_train_hit_pct": float(roll_hit),
                    "play_hits": float(play_hits),
                    "play_misses": float(play_misses),
                }
            )

    return {
        "kd": kd,
        "seed": seed,
        "play_start_step": play_start_step,
        "runtime_s": time.perf_counter() - t0,
        "eval_points": eval_points,
        "train_points": train_points,
    }


def collect_trajectories() -> dict[str, Any]:
    tasks = [(kd, s) for kd in KDS for s in SEEDS]
    runs: list[dict[str, Any]] = []
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=6, mp_context=ctx) as ex:
        futs = {ex.submit(run_single_trajectory, t): t for t in tasks}
        for fut in as_completed(futs):
            res = fut.result()
            runs.append(res)
            p10 = next(p for p in res["eval_points"] if int(p["step"]) == 10_000)
            p15 = next(p for p in res["eval_points"] if int(p["step"]) == 15_000)
            t15 = next(p for p in res["train_points"] if int(p["step"]) == 15_000)
            print(
                f"K_D={res['kd']:.2f} seed={res['seed']} | "
                f"10k Eval={p10['eval_hit_pct']:.1f}% | "
                f"15k Eval={p15['eval_hit_pct']:.1f}% Train={t15['cum_train_hit_pct']:.1f}% "
                f"IntMSE={p15['int_mse_gain_pct']:+.1f}% ({res['runtime_s']:.1f}s)",
                flush=True,
            )

    runs.sort(key=lambda r: (-r["kd"], r["seed"]))
    payload = {"runs": runs}
    TRAJ_PATH.parent.mkdir(parents=True, exist_ok=True)
    TRAJ_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved trajectories to {TRAJ_PATH}", flush=True)
    return payload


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


def plot_curves(data: dict[str, Any]) -> None:
    setup_style()
    runs = data["runs"]

    eval_steps = [0] + list(range(1000, 15_001, 1000))
    eval_k = np.asarray(eval_steps, dtype=float) / 1000.0
    train_steps = list(range(1000, 15_001, 1000))
    train_k = np.asarray(train_steps, dtype=float) / 1000.0

    by_kd: dict[float, list[dict[str, Any]]] = {kd: [] for kd in KDS}
    for r in runs:
        by_kd[float(r["kd"])].append(r)

    mean_play_start_k = float(np.mean([r["play_start_step"] for r in runs])) / 1000.0

    # Print summary verification for 10k and 15k
    for kd in KDS:
        e10 = [
            next(
                p["eval_hit_pct"] for p in r["eval_points"] if int(p["step"]) == 10_000
            )
            for r in by_kd[kd]
        ]
        e15 = [
            next(
                p["eval_hit_pct"] for p in r["eval_points"] if int(p["step"]) == 15_000
            )
            for r in by_kd[kd]
        ]
        t15 = [
            next(
                p["cum_train_hit_pct"]
                for p in r["train_points"]
                if int(p["step"]) == 15_000
            )
            for r in by_kd[kd]
        ]
        m15 = [
            next(
                p["int_mse_gain_pct"]
                for p in r["eval_points"]
                if int(p["step"]) == 15_000
            )
            for r in by_kd[kd]
        ]
        print(
            f"[Summary K_D={kd:.2f}] 10k Eval={np.mean(e10):.1f}+/-{np.std(e10, ddof=0):.1f}% | "
            f"15k Eval={np.mean(e15):.1f}+/-{np.std(e15, ddof=0):.1f}% | "
            f"15k Train={np.mean(t15):.1f}+/-{np.std(t15, ddof=0):.1f}% | "
            f"15k IntMSE={np.mean(m15):+.1f}+/-{np.std(m15, ddof=0):.1f}%",
            flush=True,
        )

    styles = {
        0.25: {
            "color": "#0072B2",
            "ls": "-",
            "lw": 2.3,
            "marker": "o",
            "ms": 4.2,
            "alpha_fill": 0.18,
            "label": r"$\mathrm{C1}$ ($K_D = 0.25$, Full BILP)",
        },
        0.0: {
            "color": "#D55E00",
            "ls": "--",
            "lw": 2.2,
            "marker": "s",
            "ms": 4.0,
            "alpha_fill": 0.16,
            "label": r"$\mathrm{C9}$ ($K_D = 0$, No derivative)",
        },
    }

    fig, (ax_eval, ax_train) = plt.subplots(1, 2, figsize=(10.6, 4.1))

    # --- Panel (a): Frozen 50-Ep Eval Hit Rate ---
    ax_eval.axvspan(
        0,
        mean_play_start_k,
        color="#E8EDF2",
        alpha=0.80,
        zorder=0,
        label="Open-loop calibration",
    )
    eval_means: dict[float, np.ndarray] = {}
    for kd in KDS:
        st = styles[kd]
        mat = np.asarray(
            [
                [
                    next(
                        p["eval_hit_pct"]
                        for p in r["eval_points"]
                        if int(p["step"]) == s
                    )
                    for s in eval_steps
                ]
                for r in by_kd[kd]
            ],
            dtype=float,
        )
        m = mat.mean(axis=0)
        sd = mat.std(axis=0, ddof=0)
        eval_means[kd] = m
        for row in mat:
            ax_eval.plot(eval_k, row, color=st["color"], alpha=0.16, lw=0.9, zorder=2)
        ax_eval.fill_between(
            eval_k, m - sd, m + sd, color=st["color"], alpha=st["alpha_fill"], zorder=3
        )
        ax_eval.plot(
            eval_k,
            m,
            color=st["color"],
            ls=st["ls"],
            lw=st["lw"],
            marker=st["marker"],
            ms=st["ms"],
            zorder=4,
            label=st["label"],
        )

    idx_10k = eval_steps.index(10_000)
    y_hi = float(eval_means[0.25][idx_10k])
    y_lo = float(eval_means[0.0][idx_10k])
    ax_eval.annotate(
        "",
        xy=(10.0, y_hi),
        xytext=(10.0, y_lo),
        arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.2),
        zorder=5,
    )
    ax_eval.annotate(
        f"10k: {y_hi:.1f}% vs. {y_lo:.1f}%\n({y_hi - y_lo:+.1f} pts)",
        xy=(10.0, 0.5 * (y_hi + y_lo)),
        xytext=(5.2, 22.0),
        fontsize=8.0,
        fontweight="bold",
        color="#222222",
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
        bbox=dict(
            boxstyle="round,pad=0.25", fc="white", ec="#888888", alpha=0.94, lw=0.8
        ),
        zorder=6,
    )
    ax_eval.annotate(
        f"15k: {eval_means[0.25][-1]:.1f}% vs. {eval_means[0.0][-1]:.1f}%",
        xy=(15.0, float(eval_means[0.0][-1])),
        xytext=(10.6, 86.0),
        fontsize=7.9,
        color="#333333",
        arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9),
        bbox=dict(
            boxstyle="round,pad=0.22", fc="white", ec="#BBBBBB", alpha=0.94, lw=0.8
        ),
        zorder=6,
    )

    ax_eval.set_title(
        "(a) Frozen Held-Out Motor Convergence (50-Ep Eval)",
        fontsize=9.9,
        fontweight="bold",
        pad=8,
    )
    ax_eval.set_xlabel("Online Training Steps (×1,000)", fontsize=9.2)
    ax_eval.set_ylabel("50-Episode Eval Hit Rate (%)", fontsize=9.2)
    ax_eval.set_xlim(0, 15.5)
    ax_eval.set_ylim(0, 96)
    ax_eval.legend(
        loc="lower right",
        fontsize=7.7,
        frameon=True,
        facecolor="white",
        edgecolor="#D8DDE3",
    )

    # --- Panel (b): Cumulative Online Training Hit Rate ---
    ax_train.axvspan(0, mean_play_start_k, color="#E8EDF2", alpha=0.80, zorder=0)
    train_means: dict[float, np.ndarray] = {}
    for kd in KDS:
        st = styles[kd]
        mat = np.asarray(
            [
                [
                    next(
                        p["cum_train_hit_pct"]
                        for p in r["train_points"]
                        if int(p["step"]) == s
                    )
                    for s in train_steps
                ]
                for r in by_kd[kd]
            ],
            dtype=float,
        )
        m = mat.mean(axis=0)
        sd = mat.std(axis=0, ddof=0)
        train_means[kd] = m
        for row in mat:
            ax_train.plot(train_k, row, color=st["color"], alpha=0.16, lw=0.9, zorder=2)
        ax_train.fill_between(
            train_k, m - sd, m + sd, color=st["color"], alpha=st["alpha_fill"], zorder=3
        )
        ax_train.plot(
            train_k,
            m,
            color=st["color"],
            ls=st["ls"],
            lw=st["lw"],
            marker=st["marker"],
            ms=st["ms"],
            zorder=4,
            label=st["label"],
        )

    t15_hi = float(train_means[0.25][-1])
    t15_lo = float(train_means[0.0][-1])
    ax_train.annotate(
        f"15k: {t15_hi:.1f}% vs. {t15_lo:.1f}%\n({t15_hi - t15_lo:+.1f} pts)",
        xy=(15.0, 0.5 * (t15_hi + t15_lo)),
        xytext=(9.4, 29.0),
        fontsize=8.0,
        fontweight="bold",
        color="#222222",
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
        bbox=dict(
            boxstyle="round,pad=0.25", fc="white", ec="#888888", alpha=0.94, lw=0.8
        ),
        zorder=6,
    )

    ax_train.set_title(
        "(b) Cumulative Online Training Hit Rate",
        fontsize=9.9,
        fontweight="bold",
        pad=8,
    )
    ax_train.set_xlabel("Online Training Steps (×1,000)", fontsize=9.2)
    ax_train.set_ylabel("Cumulative Online Train Hit Rate (%)", fontsize=9.2)
    ax_train.set_xlim(0, 15.5)
    ax_train.set_ylim(0, 75)
    ax_train.legend(
        loc="lower right",
        fontsize=7.7,
        frameon=True,
        facecolor="white",
        edgecolor="#D8DDE3",
    )

    fig.suptitle(
        "Filtered Derivative Damping ($K_D$) Speeds Early Closed-Loop Pong Convergence (n = 3 seeds)",
        fontsize=10.8,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out_path = OUT_DIR / f"kd_convergence.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figures to {OUT_DIR}/kd_convergence.{{pdf,png}}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate K_D convergence figure.")
    parser.add_argument("--recompute", action="store_true", help="Re-run trajectories.")
    args = parser.parse_args()

    if args.recompute or not TRAJ_PATH.exists():
        data = collect_trajectories()
    else:
        data = json.loads(TRAJ_PATH.read_text(encoding="utf-8"))
    plot_curves(data)


if __name__ == "__main__":
    main()
