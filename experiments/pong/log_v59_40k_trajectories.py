#!/usr/bin/env python3
"""Record exact D2_v59_40k (PadW=3, 5 seeds 42-46) learning trajectories.

Preserves the exact RNG stream and reset cadence of `D2_v59_40k` in
`experiments/paper1_ablations.py` so final metrics match Table 4 bit-for-bit,
while recording:
  - Frozen held-out Eval Hit %, IntMSE %, and IntRMS % at step 0, calibration
    exit, every 4,000 steps (4k..36k), and 40k (100-ep final eval).
  - Online rolling (last 100 rallies) and cumulative Train Hit % every 1,000 steps.
"""

from __future__ import annotations

import json
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch import Tensor

from experiments.paper1_ablations import _interior_mse_and_rms_gain
from experiments.pong.env import Pong16x16
from experiments.pong.network import DirectFeedbackV1CerebellarPong
from experiments.pong.train_pong import evaluate_pong


def run_single_seed(
    seed: int, observations: int = 40_000, paddle_width: int = 3
) -> dict:
    torch.manual_seed(seed)
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)

    model = DirectFeedbackV1CerebellarPong(
        grid_size=16,
        v1_orientations=8,
        v1_2_channels=16,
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
    model.derivative_gain = 0.25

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

    eval_seed_offset = 10_000
    eval_points: list[dict[str, float]] = []
    train_points: list[dict[str, float]] = []

    # Step 0 baseline before training starts (model.reset_state() is called right after anyway)
    m0 = evaluate_pong(
        model,
        episodes=24,
        paddle_width=paddle_width,
        max_speed=1,
        physics=False,
        seed=seed + eval_seed_offset,
    )
    int_mse0, int_rms0 = _interior_mse_and_rms_gain(m0)
    eval_points.append(
        {
            "step": 0,
            "int_mse_gain_pct": float(int_mse0),
            "int_rms_gain_pct": float(int_rms0),
            "eval_hit_pct": float(m0.hit_rate),
            "abs_lat_err": float(m0.mean_abs_lateral_err),
        }
    )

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
    peak_eval_hit = 0.0
    eval_interval = 4000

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
                cal_int, cal_rms = _interior_mse_and_rms_gain(cal_m)
                eval_points.append(
                    {
                        "step": step,
                        "int_mse_gain_pct": float(cal_int),
                        "int_rms_gain_pct": float(cal_rms),
                        "eval_hit_pct": float(cal_m.hit_rate),
                        "abs_lat_err": float(cal_m.mean_abs_lateral_err),
                    }
                )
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
            cum_hit = 100.0 * play_hits / max(play_hits + play_misses, 1)
            roll_hit = (
                100.0 * sum(recent_outcomes) / len(recent_outcomes)
                if recent_outcomes
                else 0.0
            )
            train_points.append(
                {
                    "step": step,
                    "cum_train_hit_pct": float(cum_hit),
                    "rolling100_train_hit_pct": float(roll_hit),
                    "play_hits": float(play_hits),
                    "play_misses": float(play_misses),
                }
            )

        if (step % eval_interval == 0) and (step < observations):
            mid_m = evaluate_pong(
                model,
                episodes=24,
                paddle_width=paddle_width,
                max_speed=1,
                physics=False,
                seed=seed + eval_seed_offset,
            )
            mid_mse, mid_rms = _interior_mse_and_rms_gain(mid_m)
            peak_eval_hit = max(peak_eval_hit, mid_m.hit_rate)
            eval_points.append(
                {
                    "step": step,
                    "int_mse_gain_pct": float(mid_mse),
                    "int_rms_gain_pct": float(mid_rms),
                    "eval_hit_pct": float(mid_m.hit_rate),
                    "abs_lat_err": float(mid_m.mean_abs_lateral_err),
                }
            )

    final_m = evaluate_pong(
        model,
        episodes=100,
        paddle_width=paddle_width,
        max_speed=1,
        physics=False,
        seed=seed + eval_seed_offset,
    )
    final_mse, final_rms = _interior_mse_and_rms_gain(final_m)
    peak_eval_hit = max(peak_eval_hit, final_m.hit_rate)
    eval_points.append(
        {
            "step": observations,
            "int_mse_gain_pct": float(final_mse),
            "int_rms_gain_pct": float(final_rms),
            "eval_hit_pct": float(final_m.hit_rate),
            "abs_lat_err": float(final_m.mean_abs_lateral_err),
        }
    )

    elapsed = time.perf_counter() - t0
    train_hit_pct = 100.0 * play_hits / max(play_hits + play_misses, 1)
    print(
        f"[seed={seed}] done in {elapsed:.1f}s | play_start={play_start_step} | "
        f"TrainHit={train_hit_pct:.1f}% | PeakEval={peak_eval_hit:.1f}% | "
        f"FinalEval={final_m.hit_rate:.1f}% | IntMSE={final_mse:+.1f}%",
        flush=True,
    )
    return {
        "seed": seed,
        "paddle_width": paddle_width,
        "observations": observations,
        "play_start_step": play_start_step,
        "runtime_s": elapsed,
        "final": {
            "int_mse_gain_pct": float(final_mse),
            "int_rms_gain_pct": float(final_rms),
            "train_hit_pct": float(train_hit_pct),
            "eval_hit_pct": float(final_m.hit_rate),
            "peak_eval_hit_pct": float(peak_eval_hit),
            "abs_lat_err": float(final_m.mean_abs_lateral_err),
        },
        "eval_points": eval_points,
        "train_points": train_points,
    }


def main() -> None:
    seeds = [42, 43, 44, 45, 46]
    out_path = ROOT / "artifacts" / "paper1_ablations" / "v59_40k_trajectories.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"Running 5 seeds {seeds} in parallel (40,000 steps each, PadW=3)...",
        flush=True,
    )
    t_all = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=len(seeds)) as ex:
        futs = {ex.submit(run_single_seed, s): s for s in seeds}
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r["seed"])
    payload = {
        "variant": "D2_v59_40k",
        "paddle_width": 3,
        "observations": 40_000,
        "seeds": seeds,
        "wall_time_s": time.perf_counter() - t_all,
        "runs": results,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"Saved trajectories to {out_path} in {payload['wall_time_s']:.1f}s", flush=True
    )


if __name__ == "__main__":
    main()
