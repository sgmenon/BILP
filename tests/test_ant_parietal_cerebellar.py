"""Unit and integration tests for Ant-v5 Parietal-Cerebellar BILP controller."""

from __future__ import annotations

import numpy as np
import torch

from experiments.ant.env import (
    AntEnvWrapper,
    encode_ant_proprioception,
    encode_ant_unit,
)
from experiments.ant.network import ParietalCerebellarAnt


def test_ant_proprioception_encoding_is_nonnegative_paired() -> None:
    raw = np.zeros(27, dtype=np.float32)
    raw[0] = 0.75
    raw[5] = 0.6
    raw[13] = -1.2
    enc = encode_ant_proprioception(raw)
    assert enc.shape == (54,)
    assert float(enc.min().item()) >= 0.0
    assert float(enc.max().item()) <= 1.0
    # Mutual exclusivity on each [+, -] pair
    assert float((enc[0::2] * enc[1::2]).max().item()) == 0.0

    neutral = np.zeros(27, dtype=np.float32)
    neutral[0] = 0.55
    unit_neutral = encode_ant_unit(neutral)
    assert unit_neutral.shape == (27,)
    assert torch.allclose(unit_neutral, torch.full((27,), 0.5), atol=1e-6)
    unit = encode_ant_unit(raw)
    assert float(unit.min().item()) >= 0.0
    assert float(unit.max().item()) <= 1.0


def test_ant_env_friction_shift() -> None:
    env = AntEnvWrapper(max_episode_steps=50, friction=1.0, seed=7)
    try:
        info = env.reset(seed=7)
        assert info.obs_encoded.shape == (54,)
        assert info.obs_unit.shape == (27,)
        assert np.isclose(env.env.unwrapped.model.geom_friction[0, 0], 1.0)
        env.set_friction(0.05)
        assert np.isclose(env.env.unwrapped.model.geom_friction[0, 0], 0.05)
    finally:
        env.close()


def test_ant_option_a_and_option_b_online_invariants() -> None:
    torch.set_grad_enabled(False)
    for mode in ("option_a", "option_b"):
        env = AntEnvWrapper(max_episode_steps=100, friction=1.0, seed=11)
        try:
            init_info = env.reset(seed=11)
            cal_obs = [init_info.obs_encoded]
            cal_units = [init_info.obs_unit]
            rng = np.random.default_rng(11)
            for _ in range(29):
                s_info = env.step(rng.uniform(-1.0, 1.0, size=8))
                cal_obs.append(s_info.obs_encoded)
                cal_units.append(s_info.obs_unit)

            model = ParietalCerebellarAnt(prediction_mode=mode, seed=11)
            assert model.l_par1.edge_count == 108 * 128
            assert model.l_par2.edge_count == 128 * 256
            assert model.lg_pred.target_count == 2 * model.par3_size

            model.calibrate(cal_obs, cal_units)
            probe = model.forward(cal_obs[10], cal_units[10], explore=False)
            assert probe.l0_residual.shape == (54,)
            assert float(probe.l0_residual.min().item()) >= 0.0
            assert (
                float((probe.l0_residual[0::2] * probe.l0_residual[1::2]).max().item())
                == 0.0
            )
            assert float(probe.par1_out.max().item()) > 0.05
            assert float(probe.par2_out.max().item()) > 0.01
            assert float(probe.par3_out.max().item()) > 0.01
            assert float(probe.lg_out.max().item()) > 0.01
            assert float(probe.lp_out.max().item()) > 0.01

            info = env.reset(seed=12)
            model.reset_state()
            prev_rec = model.forward(info.obs_encoded, info.obs_unit, explore=True)
            for _ in range(30):
                step_info = env.step(prev_rec.torque_action)
                rec = model.forward(
                    step_info.obs_encoded, step_info.obs_unit, explore=True
                )
                mse = model.correct_sensory(rec, prev_rec)
                r_prio, td = model.correct_motor(
                    rec,
                    prev_rec,
                    terminated=step_info.terminated,
                    torso_z=step_info.torso_z,
                    x_velocity=step_info.x_velocity,
                )
                assert np.isfinite(mse) and np.isfinite(r_prio) and np.isfinite(td)
                assert float(rec.l0_residual.min().item()) >= 0.0
                assert float(rec.par1_out.min().item()) >= 0.0
                assert float(rec.par2_out.min().item()) >= 0.0
                assert float(rec.par3_out.min().item()) >= 0.0
                assert float(rec.lg_out.min().item()) >= 0.0
                assert float(rec.lp_out.min().item()) >= 0.0
                assert float(rec.lg_pred_out.min().item()) >= 0.0
                assert rec.lg_pred_out.shape == (2 * model.par3_size,)
                assert rec.lg_pred_delta.shape == (model.par3_size,)
                assert 0.0 <= float(rec.motor_out.min().item()) <= 1.0
                assert float(rec.motor_out.max().item()) <= 1.0
                assert float(model.l_motor.bias.abs().max().item()) == 0.0
                assert float(model.l_motor.weight.max().item()) <= 1.0 + 1e-6
                if step_info.done:
                    info = env.reset()
                    model.reset_state()
                    prev_rec = model.forward(
                        info.obs_encoded, info.obs_unit, explore=True
                    )
                else:
                    prev_rec = rec
        finally:
            env.close()


def test_ant_prioritized_reward_has_no_standstill_bonus() -> None:
    z = torch.zeros(8)
    assert np.isclose(
        ParietalCerebellarAnt.prioritized_reward(
            terminated=False, torso_z=0.55, x_velocity=0.0, torque_action=z
        ),
        0.0,
    )
    assert (
        ParietalCerebellarAnt.prioritized_reward(
            terminated=False, torso_z=0.55, x_velocity=1.0, torque_action=z
        )
        > 1.5
    )
    assert (
        ParietalCerebellarAnt.prioritized_reward(
            terminated=False, torso_z=0.25, x_velocity=0.0, torque_action=z
        )
        < 0.0
    )
    assert (
        ParietalCerebellarAnt.prioritized_reward(
            terminated=True, torso_z=0.55, x_velocity=2.0, torque_action=z
        )
        <= -3.0
    )
