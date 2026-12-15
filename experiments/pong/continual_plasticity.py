"""Continual-plasticity regime-shift benchmark for 16x16 Pong (V59 / BILP)."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor

from experiments.pong.env import Pong16x16
from experiments.pong.network import DirectFeedbackV1CerebellarPong
from experiments.pong.train_pong import (
    PongEvalMetrics,
    _interior_mse_and_rms_gain,
    evaluate_pong,
)


@dataclass(frozen=True)
class PhaseSpec:
    """One stationary or shifted regime phase in a continual-plasticity run."""

    name: str
    steps: int
    max_speed: int
    paddle_slip: float


def parse_phases(spec: str) -> list[PhaseSpec]:
    """Parse comma-separated 'name:steps:max_speed:paddle_slip' specifications."""
    phases: list[PhaseSpec] = []
    for raw in spec.split(","):
        part = raw.strip()
        if not part:
            continue
        fields = [x.strip() for x in part.split(":")]
        if len(fields) != 4:
            raise ValueError(
                f"Expected 'name:steps:max_speed:paddle_slip', got {part!r}"
            )
        name, steps_s, speed_s, slip_s = fields
        steps = int(steps_s)
        max_speed = int(speed_s)
        paddle_slip = float(slip_s)
        if steps <= 0:
            raise ValueError(f"Phase steps must be positive, got {steps}")
        phases.append(
            PhaseSpec(
                name=name,
                steps=steps,
                max_speed=max_speed,
                paddle_slip=paddle_slip,
            )
        )
    if not phases:
        raise ValueError("At least one phase is required")
    return phases


def _eval_schedule(
    total_steps: int,
    *,
    early_interval: int,
    steady_interval: int,
    early_cutoff: int = 3000,
) -> set[int]:
    """Build fine-grained eval step set (more frequent early after each regime shift)."""
    steps: set[int] = {0, total_steps}
    s = 0
    while s < total_steps:
        step_inc = early_interval if s < early_cutoff else steady_interval
        s = min(total_steps, s + step_inc)
        steps.add(s)
    return steps


def _mean_valid_weight(layer) -> float:
    w = layer.weight.detach()
    if getattr(layer, "valid_mask", None) is not None:
        w = w[layer.valid_mask]
    return float(w.abs().mean().item()) if w.numel() > 0 else 0.0


def _collect_plasticity_diagnostics(
    model: DirectFeedbackV1CerebellarPong,
) -> dict[str, float]:
    """Snapshot weight magnitudes, adaptive persistence K_P,w, and dormant neurons."""
    layer_map = {
        "v1_2": 1,
        "v1_pred": 2,
        "v1_3": model.v1_3_idx,
        "l_sm": model.sm_idx,
        "l_motor": model.motor_idx,
    }
    diag: dict[str, float] = {}
    all_w_means: list[float] = []
    max_w = 0.0
    for name, idx in layer_map.items():
        layer = model.layers[idx]
        wm = _mean_valid_weight(layer)
        all_w_means.append(wm)
        diag[f"mean_w_{name}"] = wm
        w_raw = layer.weight.detach()
        if getattr(layer, "valid_mask", None) is not None:
            w_raw = w_raw[layer.valid_mask]
        if w_raw.numel() > 0:
            max_w = max(max_w, float(w_raw.abs().max().item()))
        if idx < len(model.neuron_kp_w):
            diag[f"mean_kpw_{name}"] = float(
                model.neuron_kp_w[idx].detach().mean().item()
            )

    diag["mean_w_overall"] = sum(all_w_means) / max(len(all_w_means), 1)
    diag["max_w_overall"] = max_w
    diag["dormant_pct_v1_2"] = (
        float(
            (model.recent_squared_activity[1].detach() < 1e-6)
            .to(torch.float32)
            .mean()
            .item()
        )
        * 100.0
    )
    diag["dormant_pct_l_sm"] = (
        float(
            (model.recent_squared_activity[model.sm_idx].detach() < 1e-6)
            .to(torch.float32)
            .mean()
            .item()
        )
        * 100.0
    )
    diag["l_motor_bias_mean"] = float(model.l_motor.bias.detach().mean().item())
    return diag


def _metrics_dict(
    m: PongEvalMetrics,
) -> dict[str, float]:
    int_mse, int_rms = _interior_mse_and_rms_gain(m)
    return {
        "eval_hit_pct": m.hit_rate,
        "action_match_pct": m.action_match_rate,
        "mean_abs_lat_err": m.mean_abs_lateral_err,
        "pred_mse_gain_pct": m.pred_mse_gain_pct,
        "int_mse_pct": int_mse,
        "int_rms_pct": int_rms,
        "interior_pred_mse": m.interior_pred_mse,
        "interior_persist_mse": m.interior_persist_mse,
        "sm_active_pct": m.lp_active_pct,
        "both_one_pct": m.both_one_pct,
    }


def _first_step_reaching(
    records: list[dict[str, float]], key: str, threshold: float
) -> int | None:
    for r in records:
        if r[key] >= threshold:
            return int(r["phase_step"])
    return None


def run_continual_plasticity(
    *,
    checkpoint: str | None,
    phases: list[PhaseSpec],
    paddle_width: int = 3,
    eval_episodes: int = 40,
    early_eval_interval: int = 500,
    eval_interval: int = 1000,
    motor_noise: float = 0.015,
    calib_steps: int = 2000,
    calib_intmse_threshold: float = 15.0,
    fixed_kp: bool = False,
    vis_err_ema_decay: float | None = None,
    vis_da_min: float | None = None,
    seed: int = 42,
    save_json: str | None = None,
) -> dict:
    """Execute sequential regime-shift phases without resetting learned plasticity state."""
    torch.set_grad_enabled(False)
    t_start = time.perf_counter()

    if checkpoint:
        model = DirectFeedbackV1CerebellarPong.load(checkpoint)
        from_scratch = False
    else:
        from_scratch = True
        model = DirectFeedbackV1CerebellarPong(
            grid_size=16,
            v1_2_channels=16,
            sm_channels=2,
            seed=seed,
        )
        calib_env = Pong16x16(
            paddle_width=paddle_width,
            max_speed=phases[0].max_speed,
            paddle_slip=phases[0].paddle_slip,
            seed=seed + 10,
        )
        calib_frames: list[Tensor] = []
        for i in range(120):
            act = (
                0
                if i % 2 == 0
                else int(
                    torch.randint(-1, 2, (1,), generator=calib_env.generator).item()
                )
            )
            calib_frames.append(calib_env.step(act).frame)
        model.calibrate(calib_frames)

    if vis_err_ema_decay is not None:
        model.vis_err_ema_decay = float(vis_err_ema_decay)
    if vis_da_min is not None:
        model.vis_da_min = float(vis_da_min)
    if fixed_kp:
        for kp_w in model.neuron_kp_w:
            kp_w.fill_(model.weight_learning_rate)
        for kp_b in model.neuron_kp_b:
            kp_b.fill_(model.bias_proportional_gain)
        model._modulate_kp_from_dopamine = lambda *a, **kw: None  # type: ignore[method-assign]
        model.correction_gain_adaptation_rate = 0.0

    baseline_step0 = _metrics_dict(
        evaluate_pong(
            model,
            episodes=eval_episodes,
            paddle_width=paddle_width,
            max_speed=1,
            paddle_slip=0.0,
            seed=seed + 999,
        )
    )
    baseline_diag0 = _collect_plasticity_diagnostics(model)
    print(
        f"[Baseline Step 0 | PadW={paddle_width}, max_speed=1, paddle_slip=0.0] "
        f"EvalHit={baseline_step0['eval_hit_pct']:.1f}% | "
        f"IntMSE={baseline_step0['int_mse_pct']:+.1f}% | "
        f"IntRMS={baseline_step0['int_rms_pct']:+.1f}% | "
        f"ActMatch={baseline_step0['action_match_pct']:.1f}% | "
        f"mean_w={baseline_diag0['mean_w_overall']:.4f} | "
        f"dormant_sm={baseline_diag0['dormant_pct_l_sm']:.1f}%"
    )

    global_step = 0
    phase_summaries: list[dict] = []
    all_records: list[dict] = []

    train_env = Pong16x16(
        paddle_width=paddle_width,
        max_speed=phases[0].max_speed,
        paddle_slip=phases[0].paddle_slip,
        seed=seed + 1,
    )

    for phase_idx, phase in enumerate(phases):
        train_env.max_speed = phase.max_speed
        train_env.paddle_slip = phase.paddle_slip
        info = train_env.reset(randomize=True)
        model.reset_state()

        sched = _eval_schedule(
            phase.steps,
            early_interval=early_eval_interval,
            steady_interval=eval_interval,
        )
        sorted_sched = sorted(sched)
        midpoint_step = min(sorted_sched, key=lambda s: abs(s - phase.steps // 2))
        retention_steps = {0, midpoint_step, phase.steps}

        print("=" * 124)
        print(
            f"PHASE {phase_idx + 1}: {phase.name} | steps={phase.steps} | "
            f"PadW={paddle_width} | max_speed={phase.max_speed} | paddle_slip={phase.paddle_slip:.2f}"
        )
        print(
            "  PhStep | GlobStep | TrainWin% | EvalHit% | ActMtch% | IntMSE% | IntRMS% | "
            "SM%  | both>95 | mean_w | kpw_sm | kpw_mot | DormV12% | DormSM% | BaseHit%"
        )
        print("-" * 124)

        phase_records: list[dict[str, float]] = []
        win_hits = 0
        win_misses = 0
        cum_hits = 0
        cum_misses = 0
        in_calib = from_scratch and phase_idx == 0 and calib_steps > 0
        calib_done_step: int | None = None

        def _record_eval(phase_step: int) -> None:
            nonlocal win_hits, win_misses
            m_phase = evaluate_pong(
                model,
                episodes=eval_episodes,
                paddle_width=paddle_width,
                max_speed=phase.max_speed,
                paddle_slip=phase.paddle_slip,
                seed=seed + 999,
            )
            md = _metrics_dict(m_phase)
            diag = _collect_plasticity_diagnostics(model)

            ret_dict: dict[str, float] = {}
            base_hit_str = "   --  "
            if phase_step in retention_steps:
                m_base = evaluate_pong(
                    model,
                    episodes=eval_episodes,
                    paddle_width=paddle_width,
                    max_speed=1,
                    paddle_slip=0.0,
                    seed=seed + 999,
                )
                mb = _metrics_dict(m_base)
                ret_dict = {
                    "base_eval_hit_pct": mb["eval_hit_pct"],
                    "base_int_mse_pct": mb["int_mse_pct"],
                    "base_int_rms_pct": mb["int_rms_pct"],
                    "base_action_match_pct": mb["action_match_pct"],
                }
                base_hit_str = f"{mb['eval_hit_pct']:6.1f}%"

            win_tot = win_hits + win_misses
            win_train_hit = (
                (100.0 * win_hits / win_tot) if win_tot > 0 else float("nan")
            )
            cum_tot = cum_hits + cum_misses
            cum_train_hit = (
                (100.0 * cum_hits / cum_tot) if cum_tot > 0 else float("nan")
            )

            rec_entry = {
                "phase_idx": phase_idx,
                "phase_name": phase.name,
                "max_speed": phase.max_speed,
                "paddle_slip": phase.paddle_slip,
                "phase_step": phase_step,
                "global_step": global_step,
                "window_hits": win_hits,
                "window_misses": win_misses,
                "window_train_hit_pct": None if win_tot == 0 else win_train_hit,
                "cum_train_hit_pct": None if cum_tot == 0 else cum_train_hit,
                "elapsed_s": time.perf_counter() - t_start,
                **md,
                **diag,
                **ret_dict,
            }
            phase_records.append(rec_entry)
            all_records.append(rec_entry)

            wt_str = f"{win_train_hit:7.1f}%" if win_tot > 0 else "     -- "
            print(
                f"{phase_step:8d} | {global_step:8d} | {wt_str} | "
                f"{md['eval_hit_pct']:7.1f}% | {md['action_match_pct']:7.1f}% | "
                f"{md['int_mse_pct']:+6.1f}% | {md['int_rms_pct']:+6.1f}% | "
                f"{md['sm_active_pct']:4.1f} | {md['both_one_pct']:6.1f}% | "
                f"{diag['mean_w_overall']:.4f} | {diag['mean_kpw_l_sm']:.4f} | "
                f"{diag['mean_kpw_l_motor']:.4f} | {diag['dormant_pct_v1_2']:7.1f}% | "
                f"{diag['dormant_pct_l_sm']:6.1f}% | {base_hit_str}"
            )
            win_hits = 0
            win_misses = 0

        _record_eval(0)

        for phase_step in range(1, phase.steps + 1):
            global_step += 1
            if in_calib:
                action = int(
                    torch.randint(-1, 2, (1,), generator=train_env.generator).item()
                )
                rec = model.forward(info.frame)
                model.correct(rec)
                model.apply_motor_efference(action)
                info = train_env.step(action)
                if info.miss:
                    model.reset_state()
                if phase_step % 500 == 0 or phase_step >= calib_steps:
                    cal_m = evaluate_pong(
                        model,
                        episodes=eval_episodes,
                        paddle_width=paddle_width,
                        max_speed=phase.max_speed,
                        paddle_slip=phase.paddle_slip,
                        seed=seed + 999,
                    )
                    cal_ig, _ = _interior_mse_and_rms_gain(cal_m)
                    if cal_ig >= calib_intmse_threshold or phase_step >= calib_steps:
                        print(
                            f"[Frontal Validator] Scratch calibration complete at step {phase_step} "
                            f"(IntMSE={cal_ig:+.1f}%) -> entering Goal Play"
                        )
                        in_calib = False
                        calib_done_step = phase_step
                        model.reset_state()
                        info = train_env.reset(randomize=True)
            else:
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
                        win_hits += 1
                        cum_hits += 1
                    else:
                        win_misses += 1
                        cum_misses += 1
                        model.reset_state()

            if phase_step in sched:
                _record_eval(phase_step)

        step0_rec = phase_records[0]
        final_rec = phase_records[-1]
        peak_hit_rec = max(phase_records, key=lambda r: r["eval_hit_pct"])
        peak_mse_rec = max(phase_records, key=lambda r: r["int_mse_pct"])

        post_recs = phase_records[1:] if len(phase_records) > 1 else phase_records
        peak_post_hit_rec = max(post_recs, key=lambda r: r["eval_hit_pct"])
        peak_post_mse_rec = max(post_recs, key=lambda r: r["int_mse_pct"])

        summary = {
            "phase_idx": phase_idx,
            "phase": asdict(phase),
            "calib_done_step": calib_done_step,
            "cum_hits": cum_hits,
            "cum_misses": cum_misses,
            "cum_train_hit_pct": (100.0 * cum_hits / max(cum_hits + cum_misses, 1)),
            "zero_shot_hit_pct": step0_rec["eval_hit_pct"],
            "zero_shot_int_mse_pct": step0_rec["int_mse_pct"],
            "zero_shot_int_rms_pct": step0_rec["int_rms_pct"],
            "peak_hit_pct": peak_hit_rec["eval_hit_pct"],
            "peak_hit_step": int(peak_hit_rec["phase_step"]),
            "peak_post0_hit_pct": peak_post_hit_rec["eval_hit_pct"],
            "peak_post0_hit_step": int(peak_post_hit_rec["phase_step"]),
            "peak_int_mse_pct": peak_mse_rec["int_mse_pct"],
            "peak_int_mse_step": int(peak_mse_rec["phase_step"]),
            "final_hit_pct": final_rec["eval_hit_pct"],
            "final_int_mse_pct": final_rec["int_mse_pct"],
            "final_int_rms_pct": final_rec["int_rms_pct"],
            "steps_to_80pct_peak_hit": _first_step_reaching(
                phase_records, "eval_hit_pct", 0.8 * peak_hit_rec["eval_hit_pct"]
            ),
            "steps_to_90pct_peak_hit": _first_step_reaching(
                phase_records, "eval_hit_pct", 0.9 * peak_hit_rec["eval_hit_pct"]
            ),
            "steps_to_80pct_post0_hit": _first_step_reaching(
                post_recs, "eval_hit_pct", 0.8 * peak_post_hit_rec["eval_hit_pct"]
            ),
            "steps_to_90pct_post0_hit": _first_step_reaching(
                post_recs, "eval_hit_pct", 0.9 * peak_post_hit_rec["eval_hit_pct"]
            ),
            "steps_to_80pct_peak_intmse": _first_step_reaching(
                phase_records, "int_mse_pct", 0.8 * peak_mse_rec["int_mse_pct"]
            ),
            "steps_to_90pct_peak_intmse": _first_step_reaching(
                phase_records, "int_mse_pct", 0.9 * peak_mse_rec["int_mse_pct"]
            ),
            "steps_to_80pct_post0_intmse": _first_step_reaching(
                post_recs, "int_mse_pct", 0.8 * peak_post_mse_rec["int_mse_pct"]
            ),
            "steps_to_90pct_post0_intmse": _first_step_reaching(
                post_recs, "int_mse_pct", 0.9 * peak_post_mse_rec["int_mse_pct"]
            ),
            "baseline_retention_end": {
                "eval_hit_pct": final_rec.get("base_eval_hit_pct"),
                "int_mse_pct": final_rec.get("base_int_mse_pct"),
                "int_rms_pct": final_rec.get("base_int_rms_pct"),
            },
        }
        phase_summaries.append(summary)
        print("-" * 124)
        print(
            f"[Phase {phase_idx + 1} Summary: {phase.name}] "
            f"ZeroShot={summary['zero_shot_hit_pct']:.1f}% ({summary['zero_shot_int_mse_pct']:+.1f}% IntMSE) | "
            f"Peak={summary['peak_hit_pct']:.1f}% @{summary['peak_hit_step']} "
            f"(IntMSE={summary['peak_int_mse_pct']:+.1f}% @{summary['peak_int_mse_step']}) | "
            f"Final={summary['final_hit_pct']:.1f}% ({summary['final_int_mse_pct']:+.1f}% IntMSE) | "
            f"80%/90% PeakHit={summary['steps_to_80pct_peak_hit']}/{summary['steps_to_90pct_peak_hit']} steps | "
            f"RetainBase={summary['baseline_retention_end']['eval_hit_pct']:.1f}%"
        )

    total_time = time.perf_counter() - t_start
    payload = {
        "config": {
            "checkpoint": checkpoint or "",
            "from_scratch": from_scratch,
            "paddle_width": paddle_width,
            "phases": [asdict(p) for p in phases],
            "eval_episodes": eval_episodes,
            "early_eval_interval": early_eval_interval,
            "eval_interval": eval_interval,
            "motor_noise": motor_noise,
            "calib_steps": calib_steps,
            "calib_intmse_threshold": calib_intmse_threshold,
            "fixed_kp": fixed_kp,
            "vis_err_ema_decay": float(model.vis_err_ema_decay),
            "vis_da_min": float(model.vis_da_min),
            "seed": seed,
            "total_time_s": total_time,
        },
        "baseline_step0": {**baseline_step0, **baseline_diag0},
        "phase_summaries": phase_summaries,
        "records": all_records,
    }

    if save_json:
        out_path = Path(save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Saved continual plasticity JSON to: {out_path} ({total_time:.1f}s)")

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Continual-plasticity regime-shift experiment on 16x16 Pong"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/paper1_ablations/v59_40k_seed42.pt",
        help="Path to pre-trained Pong checkpoint, or empty string for scratch training",
    )
    parser.add_argument(
        "--phases",
        type=str,
        default="slip35:12000:1:0.35",
        help="Comma-separated 'name:steps:max_speed:paddle_slip' phase specs",
    )
    parser.add_argument("--paddle-width", type=int, default=3)
    parser.add_argument("--eval-episodes", type=int, default=40)
    parser.add_argument("--early-eval-interval", type=int, default=500)
    parser.add_argument("--eval-interval", type=int, default=1000)
    parser.add_argument("--motor-noise", type=float, default=0.015)
    parser.add_argument("--calib-steps", type=int, default=2000)
    parser.add_argument("--calib-intmse-threshold", type=float, default=15.0)
    parser.add_argument(
        "--fixed-kp",
        action="store_true",
        help="Reset neuron_kp_w/b to nominal (K_P,w,0, K_P,b,0) and disable Kp adaptation.",
    )
    parser.add_argument(
        "--vis-err-ema-decay",
        type=float,
        default=None,
        help="Override model visual surprise EMA decay (default keeps model default).",
    )
    parser.add_argument(
        "--vis-da-min",
        type=float,
        default=None,
        help="Override model negative visual dopamine clamp (default keeps model default).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--save-json",
        type=str,
        default="artifacts/continual_plasticity/run.json",
    )
    args = parser.parse_args()
    run_continual_plasticity(
        checkpoint=args.checkpoint or None,
        phases=parse_phases(args.phases),
        paddle_width=args.paddle_width,
        eval_episodes=args.eval_episodes,
        early_eval_interval=args.early_eval_interval,
        eval_interval=args.eval_interval,
        motor_noise=args.motor_noise,
        calib_steps=args.calib_steps,
        calib_intmse_threshold=args.calib_intmse_threshold,
        fixed_kp=args.fixed_kp,
        vis_err_ema_decay=args.vis_err_ema_decay,
        vis_da_min=args.vis_da_min,
        seed=args.seed,
        save_json=args.save_json,
    )


if __name__ == "__main__":
    main()
