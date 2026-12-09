"""Training, friction-shift schedule, and evaluation runner for MuJoCo Ant BILP."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from experiments.ant.env import AntEnvWrapper
from experiments.ant.network import AntForwardRecord, ParietalCerebellarAnt


@dataclass(frozen=True)
class AntEvalMetrics:
    """Held-out deterministic Ant evaluation summary."""

    pred_mse: float
    persist_mse: float
    pred_mse_gain_pct: float
    pred_rms_gain_pct: float
    lg_pred_gain_pct: float
    dyn_pred_mse_gain_pct: float
    dyn_lg_pred_gain_pct: float
    mean_surv_steps: float
    mean_fwd_vel: float
    mean_fwd_dist: float
    mean_energy: float
    mean_ant_return: float
    mean_prio_score: float


def parse_friction_schedule(spec: str) -> list[tuple[int, float]]:
    """Parse 'steps:friction,steps:friction' schedule."""
    phases: list[tuple[int, float]] = []
    for raw in spec.split(","):
        part = raw.strip()
        if not part:
            continue
        fields = [x.strip() for x in part.split(":")]
        if len(fields) != 2:
            raise ValueError(f"Expected 'steps:friction', got {part!r}")
        phases.append((int(fields[0]), float(fields[1])))
    if not phases:
        raise ValueError("Empty friction schedule")
    return phases


def _diagnostics(model: ParietalCerebellarAnt) -> dict[str, float]:
    w_means = []
    for l in model.layers:
        w = l.weight.detach()
        if l.valid_mask is not None:
            w = w[l.valid_mask]
        if w.numel() > 0:
            w_means.append(float(w.abs().mean().item()))
    return {
        "mean_w": sum(w_means) / max(len(w_means), 1),
        "dorm_par2_pct": float(
            (model.recent_squared_activity[1].detach() < 1e-6)
            .to(torch.float32)
            .mean()
            .item()
        )
        * 100.0,
        "dorm_lg_pct": float(
            (model.recent_squared_activity[3].detach() < 1e-6)
            .to(torch.float32)
            .mean()
            .item()
        )
        * 100.0,
        "kpw_mot": float(model.neuron_kp_w[5].detach().mean().item()),
        "kpw_par2": float(model.neuron_kp_w[1].detach().mean().item()),
    }


def evaluate_ant(
    model: ParietalCerebellarAnt | None,
    *,
    episodes: int = 8,
    max_steps: int = 300,
    friction: float = 1.0,
    seed: int = 999,
) -> AntEvalMetrics:
    """Evaluate controller (or random policy if model is None) without plasticity."""
    env = AntEnvWrapper(max_episode_steps=max_steps, friction=friction, seed=seed)
    rng = np.random.default_rng(seed)

    saved = None
    if model is not None:
        saved = (
            model.l_par0.previous_feedback.clone(),
            model.prev_motor.clone(),
            model.golgi_state.clone(),
            model.ou_noise.clone(),
            model.motor_elig.clone(),
            model.prev_obs.clone(),
            model._has_prev_step,
        )

    pred_mses: list[float] = []
    persist_mses: list[float] = []
    lg_mses: list[float] = []
    lg_persist_mses: list[float] = []
    dyn_pred_mses: list[float] = []
    dyn_persist_mses: list[float] = []
    dyn_lg_mses: list[float] = []
    dyn_lg_persist_mses: list[float] = []
    ep_steps: list[int] = []
    ep_vels: list[float] = []
    ep_dists: list[float] = []
    ep_energies: list[float] = []
    ep_ant_rets: list[float] = []
    ep_prio_scores: list[float] = []

    try:
        for ep in range(episodes):
            info = env.reset(seed=seed + ep)
            if model is not None:
                model.reset_state()
                prev_rec: AntForwardRecord | None = model.forward(
                    info.obs_encoded, info.obs_unit, explore=False
                )
            else:
                prev_rec = None
            prev_obs = info.obs_encoded
            steps_alive = 0
            vels: list[float] = []
            energies: list[float] = []
            ant_ret = 0.0
            prio_ret = 0.0
            last_x = 0.0

            for _ in range(max_steps):
                if model is not None and prev_rec is not None:
                    act_t = prev_rec.torque_action
                    action_np = act_t.detach().cpu().numpy()
                else:
                    action_np = rng.uniform(-1.0, 1.0, size=8).astype(np.float32)
                    act_t = torch.as_tensor(action_np)

                next_info = env.step(action_np)
                steps_alive += 1
                last_x = next_info.x_position
                ant_ret += next_info.reward
                energies.append(float(act_t.square().mean().item()))
                if not next_info.terminated:
                    vels.append(next_info.x_velocity)
                prio_ret += ParietalCerebellarAnt.prioritized_reward(
                    terminated=next_info.terminated,
                    torso_z=next_info.torso_z,
                    x_velocity=next_info.x_velocity,
                    torque_action=act_t,
                )

                true_delta = next_info.obs_encoded - prev_obs
                persist_mses.append(float(true_delta.square().mean().item()))
                if model is not None and prev_rec is not None:
                    pred_mses.append(
                        float((true_delta - prev_rec.pred_delta).square().mean().item())
                    )
                    rec = model.forward(
                        next_info.obs_encoded, next_info.obs_unit, explore=False
                    )
                    true_lg_delta = rec.par3_out - prev_rec.par3_out
                    lg_mses.append(
                        float(
                            (true_lg_delta - prev_rec.lg_pred_delta)
                            .square()
                            .mean()
                            .item()
                        )
                    )
                    lg_persist_mses.append(float(true_lg_delta.square().mean().item()))
                    prev_rec = rec
                else:
                    pred_mses.append(float(true_delta.square().mean().item()))
                prev_obs = next_info.obs_encoded
                if next_info.done:
                    break

            ep_steps.append(steps_alive)
            ep_vels.append(sum(vels) / max(len(vels), 1))
            ep_dists.append(last_x)
            ep_energies.append(sum(energies) / max(len(energies), 1))
            ep_ant_rets.append(ant_ret)
            ep_prio_scores.append(prio_ret)

        # Held-out deterministic dynamic-action probe (exposes Option A vs B motor lag)
        if model is not None:
            probe_gen = torch.Generator().manual_seed(seed + 5000)
            probe_steps = min(120, max_steps)
            for ep in range(min(3, episodes)):
                p_info = env.reset(seed=seed + 5000 + ep)
                model.reset_state()
                p_prev_rec = model.forward(
                    p_info.obs_encoded,
                    p_info.obs_unit,
                    explore=True,
                    generator=probe_gen,
                )
                p_prev_obs = p_info.obs_encoded
                for _ in range(probe_steps):
                    p_next = env.step(p_prev_rec.torque_action.detach().cpu().numpy())
                    p_delta = p_next.obs_encoded - p_prev_obs
                    dyn_persist_mses.append(float(p_delta.square().mean().item()))
                    dyn_pred_mses.append(
                        float((p_delta - p_prev_rec.pred_delta).square().mean().item())
                    )
                    p_rec = model.forward(
                        p_next.obs_encoded,
                        p_next.obs_unit,
                        explore=True,
                        generator=probe_gen,
                    )
                    p_lg_delta = p_rec.par3_out - p_prev_rec.par3_out
                    dyn_lg_persist_mses.append(float(p_lg_delta.square().mean().item()))
                    dyn_lg_mses.append(
                        float(
                            (p_lg_delta - p_prev_rec.lg_pred_delta)
                            .square()
                            .mean()
                            .item()
                        )
                    )
                    p_prev_rec = p_rec
                    p_prev_obs = p_next.obs_encoded
                    if p_next.done:
                        break
    finally:
        env.close()
        if model is not None and saved is not None:
            (
                model.l_par0.previous_feedback,
                model.prev_motor,
                model.golgi_state,
                model.ou_noise,
                model.motor_elig,
                model.prev_obs,
                model._has_prev_step,
            ) = saved

    p_mse = sum(pred_mses) / max(len(pred_mses), 1)
    b_mse = sum(persist_mses) / max(len(persist_mses), 1)
    ratio = p_mse / max(b_mse, 1e-8)
    mse_gain = 100.0 * (1.0 - ratio)
    rms_gain = 100.0 * (1.0 - math.sqrt(max(0.0, ratio)))
    if lg_mses:
        lg_mse = sum(lg_mses) / len(lg_mses)
        lg_base = sum(lg_persist_mses) / len(lg_persist_mses)
        lg_gain = 100.0 * (1.0 - lg_mse / max(lg_base, 1e-8))
    else:
        lg_gain = 0.0

    if dyn_pred_mses:
        dp_mse = sum(dyn_pred_mses) / len(dyn_pred_mses)
        dp_base = sum(dyn_persist_mses) / len(dyn_persist_mses)
        dyn_pred_gain = 100.0 * (1.0 - dp_mse / max(dp_base, 1e-8))
        dlg_mse = sum(dyn_lg_mses) / len(dyn_lg_mses)
        dlg_base = sum(dyn_lg_persist_mses) / len(dyn_lg_persist_mses)
        dyn_lg_gain = 100.0 * (1.0 - dlg_mse / max(dlg_base, 1e-8))
    else:
        dyn_pred_gain = 0.0
        dyn_lg_gain = 0.0

    return AntEvalMetrics(
        pred_mse=p_mse,
        persist_mse=b_mse,
        pred_mse_gain_pct=mse_gain,
        pred_rms_gain_pct=rms_gain,
        lg_pred_gain_pct=lg_gain,
        dyn_pred_mse_gain_pct=dyn_pred_gain,
        dyn_lg_pred_gain_pct=dyn_lg_gain,
        mean_surv_steps=sum(ep_steps) / max(len(ep_steps), 1),
        mean_fwd_vel=sum(ep_vels) / max(len(ep_vels), 1),
        mean_fwd_dist=sum(ep_dists) / max(len(ep_dists), 1),
        mean_energy=sum(ep_energies) / max(len(ep_energies), 1),
        mean_ant_return=sum(ep_ant_rets) / max(len(ep_ant_rets), 1),
        mean_prio_score=sum(ep_prio_scores) / max(len(ep_prio_scores), 1),
    )


def run_ant_experiment(
    *,
    prediction_mode: str = "option_b",
    steps: int = 30000,
    friction: float = 1.0,
    friction_schedule: str | None = None,
    eval_interval: int = 5000,
    eval_episodes: int = 8,
    eval_max_steps: int = 300,
    seed: int = 42,
    random_baseline: bool = False,
    save_json: str | None = None,
) -> dict:
    """Train and evaluate ParietalCerebellarAnt (or evaluate random baseline)."""
    torch.set_grad_enabled(False)
    t0 = time.perf_counter()

    if random_baseline:
        m = evaluate_ant(
            None,
            episodes=eval_episodes,
            max_steps=eval_max_steps,
            friction=friction,
            seed=seed + 999,
        )
        print(
            f"[Random Ant-v5 Baseline | ep={eval_episodes} | fric={friction:.2f}] "
            f"Surv={m.mean_surv_steps:.1f} | FwdVel={m.mean_fwd_vel:+.3f} | "
            f"FwdDist={m.mean_fwd_dist:+.2f} | Energy={m.mean_energy:.3f} | "
            f"AntRet={m.mean_ant_return:+.1f} | Prio={m.mean_prio_score:+.1f}"
        )
        payload = {
            "config": {
                "random_baseline": True,
                "friction": friction,
                "eval_episodes": eval_episodes,
                "eval_max_steps": eval_max_steps,
                "seed": seed,
            },
            "metrics": asdict(m),
        }
        if save_json:
            p = Path(save_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(payload, indent=2) + "\n")
        return payload

    phases = (
        parse_friction_schedule(friction_schedule)
        if friction_schedule
        else [(steps, friction)]
    )
    total_steps = sum(n for n, _ in phases)

    model = ParietalCerebellarAnt(prediction_mode=prediction_mode, seed=seed)
    calib_env = AntEnvWrapper(
        max_episode_steps=eval_max_steps, friction=phases[0][1], seed=seed + 10
    )
    rng_cal = np.random.default_rng(seed + 10)
    cal_obs: list[Tensor] = []
    cal_units: list[Tensor] = []
    c_info = calib_env.reset(seed=seed + 10)
    cal_obs.append(c_info.obs_encoded)
    cal_units.append(c_info.obs_unit)
    for _ in range(199):
        c_info = calib_env.step(rng_cal.uniform(-1.0, 1.0, size=8))
        cal_obs.append(c_info.obs_encoded)
        cal_units.append(c_info.obs_unit)
        if c_info.done:
            c_info = calib_env.reset()
    calib_env.close()
    model.calibrate(cal_obs, cal_units)

    edge_total = sum(l.edge_count for l in model.layers)
    print("=" * 144)
    print(
        f"ANT-v5 PARIETAL-CEREBELLAR | Mode={prediction_mode} | Steps={total_steps} | "
        f"Phases={phases} | TotalEdges={edge_total:,}"
    )
    print(
        "   Step | Fric | PredMSE% | PredRMS% | LgPred% | DynPred% | DynLg% | SurvSteps | "
        "FwdVel | FwdDist | Energy | AntRet | PrioScore | mean_w | kpw_mot | DormPar2% | DormLg% | Rate"
    )
    print("-" * 144)

    records: list[dict] = []
    train_env = AntEnvWrapper(
        max_episode_steps=1000, friction=phases[0][1], seed=seed + 1
    )

    def _log_eval(step_idx: int, cur_fric: float, elapsed: float) -> None:
        m = evaluate_ant(
            model,
            episodes=eval_episodes,
            max_steps=eval_max_steps,
            friction=cur_fric,
            seed=seed + 999,
        )
        d = _diagnostics(model)
        rate = step_idx / max(elapsed, 1e-6) if step_idx > 0 else 0.0
        print(
            f"{step_idx:7d} | {cur_fric:4.2f} | {m.pred_mse_gain_pct:+7.1f}% | "
            f"{m.pred_rms_gain_pct:+7.1f}% | {m.lg_pred_gain_pct:+6.1f}% | "
            f"{m.dyn_pred_mse_gain_pct:+7.1f}% | {m.dyn_lg_pred_gain_pct:+5.1f}% | "
            f"{m.mean_surv_steps:9.1f} | {m.mean_fwd_vel:+6.3f} | {m.mean_fwd_dist:+7.2f} | "
            f"{m.mean_energy:6.3f} | {m.mean_ant_return:+6.1f} | {m.mean_prio_score:+9.1f} | "
            f"{d['mean_w']:.4f} | {d['kpw_mot']:.4f} | {d['dorm_par2_pct']:8.1f}% | "
            f"{d['dorm_lg_pct']:6.1f}% | {rate:5.1f}/s"
        )
        records.append(
            {
                "step": step_idx,
                "friction": cur_fric,
                "elapsed_s": elapsed,
                "steps_per_sec": rate,
                **asdict(m),
                **d,
            }
        )

    _log_eval(0, phases[0][1], 0.0)

    global_step = 0
    for phase_idx, (phase_steps, mu) in enumerate(phases):
        train_env.set_friction(mu)
        info = train_env.reset(seed=seed + 1 + phase_idx)
        model.reset_state()
        prev_rec = model.forward(info.obs_encoded, info.obs_unit, explore=True)

        for _ in range(phase_steps):
            global_step += 1
            step_info = train_env.step(prev_rec.torque_action)
            rec = model.forward(step_info.obs_encoded, step_info.obs_unit, explore=True)
            model.correct_sensory(rec, prev_rec)
            model.correct_motor(
                rec,
                prev_rec,
                terminated=step_info.terminated,
                torso_z=step_info.torso_z,
                x_velocity=step_info.x_velocity,
            )
            if step_info.done:
                info = train_env.reset()
                model.reset_state()
                prev_rec = model.forward(info.obs_encoded, info.obs_unit, explore=True)
            else:
                prev_rec = rec

            if global_step % eval_interval == 0 or global_step == total_steps:
                if records and records[-1]["step"] == global_step:
                    continue
                _log_eval(global_step, mu, time.perf_counter() - t0)

    train_env.close()
    total_time = time.perf_counter() - t0
    payload = {
        "config": {
            "prediction_mode": prediction_mode,
            "phases": phases,
            "total_steps": total_steps,
            "eval_interval": eval_interval,
            "eval_episodes": eval_episodes,
            "eval_max_steps": eval_max_steps,
            "seed": seed,
            "total_edges": edge_total,
            "total_time_s": total_time,
        },
        "records": records,
    }
    if save_json:
        p = Path(save_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Saved Ant experiment JSON to: {p} ({total_time:.1f}s)")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MuJoCo Ant-v5 Parietal-Cerebellar BILP"
    )
    parser.add_argument(
        "--prediction-mode", choices=("option_a", "option_b"), default="option_b"
    )
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--friction", type=float, default=1.0)
    parser.add_argument("--friction-schedule", type=str, default=None)
    parser.add_argument("--eval-interval", type=int, default=5000)
    parser.add_argument("--eval-episodes", type=int, default=8)
    parser.add_argument("--eval-max-steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-baseline", action="store_true")
    parser.add_argument(
        "--save-json", type=str, default="artifacts/ant_experiments/run.json"
    )
    args = parser.parse_args()
    run_ant_experiment(
        prediction_mode=args.prediction_mode,
        steps=args.steps,
        friction=args.friction,
        friction_schedule=args.friction_schedule,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        eval_max_steps=args.eval_max_steps,
        seed=args.seed,
        random_baseline=args.random_baseline,
        save_json=args.save_json,
    )


if __name__ == "__main__":
    main()
