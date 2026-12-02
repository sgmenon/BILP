"""Unit and integration tests for GABA_A inhibitory bias locking and Eq. 3.1 conductance integration."""

from __future__ import annotations

from pathlib import Path

import torch

from experiments.common.adaptive_correction import PICorrection, backout_sparse_layer
from experiments.common.sparse_connections import (
    SparseConnectionLayer,
    forward_sparse_layer,
    integrate_sparse_layer,
)
from experiments.pong.env import Pong16x16
from experiments.pong.network import DirectFeedbackV1CerebellarPong


def _two_edge_layer() -> SparseConnectionLayer:
    gen = torch.Generator().manual_seed(0)
    layer = SparseConnectionLayer(
        source_count=2,
        target_count=1,
        generator=gen,
        weight_low=0.1,
        weight_high=0.5,
        bias_low=0.0,
        bias_high=0.0,
        connectivity_ratio=1.0,
    )
    layer.weight = torch.tensor([0.5, 0.5], dtype=torch.float32)
    layer.bias = torch.tensor([0.05, 0.0], dtype=torch.float32)
    return layer


def test_lock_inhibitory_bias_prevents_ratchet_and_keeps_weights_plastic() -> None:
    layer = _two_edge_layer()
    ctrl = PICorrection(2, proportional_gain=0.05, integral_gain=0.005)
    source = torch.tensor([1.0, 1.0], dtype=torch.float32)
    source_sign = torch.tensor([1.0, -1.0], dtype=torch.float32)
    kp_b = torch.tensor([0.05])
    kp_w = torch.tensor([0.05])

    # Positive error -> wants more output -> less inhibition; under old rule bias[1] ratchets > 0
    for _ in range(15):
        backout_sparse_layer(
            layer,
            ctrl,
            source,
            torch.tensor([0.5]),
            source_sign=source_sign,
            neuron_dendritic_bias_gain=kp_b,
            neuron_dendritic_weight_gain=kp_w,
            bias_proportional_gain=0.05,
            weight_learning_rate=0.05,
            minimum_weight=1e-4,
            advance_cycle=True,
            lock_inhibitory_bias=True,
        )

    assert float(layer.bias[1].item()) == 0.0
    assert float(ctrl.integral[1].item()) == 0.0
    assert float(layer.bias[0].item()) != 0.05  # excitatory bias still adapts
    depressed_inh_w = float(layer.weight[1].item())
    assert depressed_inh_w < 0.5

    # Negative error -> wants less output -> more inhibition; synapse 1 can recover!
    for _ in range(15):
        backout_sparse_layer(
            layer,
            ctrl,
            source,
            torch.tensor([-0.5]),
            source_sign=source_sign,
            neuron_dendritic_bias_gain=kp_b,
            neuron_dendritic_weight_gain=kp_w,
            bias_proportional_gain=0.05,
            weight_learning_rate=0.05,
            minimum_weight=1e-4,
            advance_cycle=True,
            lock_inhibitory_bias=True,
        )

    assert float(layer.bias[1].item()) == 0.0
    assert float(layer.weight[1].item()) > depressed_inh_w


def test_conductance_mode_exact_algebra_bounds_and_tonic_neuron() -> None:
    layer = _two_edge_layer()
    layer.bias.zero_()
    source = torch.tensor([0.8, 0.4], dtype=torch.float32)
    source_sign = torch.tensor([1.0, -1.0], dtype=torch.float32)

    u_j, g_ij = integrate_sparse_layer(
        layer,
        source,
        source_sign=source_sign,
        conductance_mode=True,
        leak_conductance=1.0,
        resting_potential=0.0,
        excitatory_reversal=2.0,
        inhibitory_reversal=-2.0,
    )
    g0, g1 = 0.5 * 0.8, 0.5 * 0.4
    expected_u = (1.0 * 0.0 + g0 * 2.0 + g1 * (-2.0)) / (1.0 + g0 + g1)
    assert torch.allclose(g_ij, torch.tensor([g0, g1]), atol=1e-6)
    assert torch.allclose(u_j, torch.tensor([expected_u]), atol=1e-6)

    # Bounded strictly within [E_I, E_E] even under huge input drive
    huge_src = torch.tensor([1e4, 0.0], dtype=torch.float32)
    u_huge, _ = integrate_sparse_layer(
        layer,
        huge_src,
        source_sign=source_sign,
        conductance_mode=True,
        leak_conductance=1.0,
        resting_potential=0.0,
        excitatory_reversal=2.0,
        inhibitory_reversal=-2.0,
    )
    assert 0.0 < float(u_huge.item()) <= 2.0

    # Tonic neuron with resting_potential=1.0 and ais_threshold=0.0
    y_rest, _, _ = forward_sparse_layer(
        layer,
        torch.zeros(2),
        ais_threshold=torch.tensor([0.0]),
        source_sign=source_sign,
        conductance_mode=True,
        leak_conductance=1.0,
        resting_potential=1.0,
        excitatory_reversal=2.0,
        inhibitory_reversal=-2.0,
    )
    assert torch.allclose(y_rest, torch.tensor([1.0]), atol=1e-6)

    # Pure inhibitory input suppresses tonic output smoothly toward 0 without negative runaway
    y_inh, _, _ = forward_sparse_layer(
        layer,
        torch.tensor([0.0, 2.0]),
        ais_threshold=torch.tensor([0.0]),
        source_sign=torch.tensor([-1.0, -1.0]),
        conductance_mode=True,
        leak_conductance=1.0,
        resting_potential=1.0,
        excitatory_reversal=2.0,
        inhibitory_reversal=-2.0,
    )
    assert float(y_inh.item()) == 0.0

    # Driving-force backout: target wants higher output (+0.5) -> +ve exc weight, -ve inh weight
    ctrl = PICorrection(2, proportional_gain=0.05, integral_gain=0.005)
    kp_b = torch.tensor([0.05])
    kp_w = torch.tensor([0.05])
    w0_before, w1_before = float(layer.weight[0].item()), float(layer.weight[1].item())
    backout_sparse_layer(
        layer,
        ctrl,
        source,
        torch.tensor([0.5]),
        source_sign=source_sign,
        neuron_dendritic_bias_gain=kp_b,
        neuron_dendritic_weight_gain=kp_w,
        bias_proportional_gain=0.05,
        weight_learning_rate=0.05,
        minimum_weight=1e-4,
        advance_cycle=True,
        lock_inhibitory_bias=True,
        conductance_mode=True,
        leak_conductance=1.0,
        resting_potential=0.0,
        excitatory_reversal=2.0,
        inhibitory_reversal=-2.0,
    )
    assert float(layer.weight[0].item()) > w0_before
    assert float(layer.weight[1].item()) < w1_before
    assert float(layer.bias[1].item()) == 0.0


def test_pong_v45_calibration_correct_and_roundtrip(tmp_path: Path) -> None:
    env = Pong16x16(paddle_width=2, seed=7)
    frames = []
    env.reset(randomize=True)
    for i in range(40):
        frames.append(env.step(1 if i % 2 == 0 else -1).frame)

    for cond_mode in ("motor", "all"):
        model = DirectFeedbackV1CerebellarPong(
            sm_layout="1d",
            sm_channels=4,
            sm_connectivity=0.12,
            sm_sigma=0.22,
            use_cerebellum=True,
            lock_inhibitory_bias=True,
            conductance_mode=cond_mode,
            reversal_scale=2.0,
            leak_conductance=1.0,
            seed=11,
        )
        model.calibrate(frames)
        assert float(model.ais_threshold[model.motor_idx].abs().max().item()) == 0.0
        assert float(model.l_motor.bias.abs().max().item()) == 0.0

        info = env.reset(randomize=True)
        model.reset_state()
        for _ in range(10):
            rec = model.forward(info.frame)
            assert torch.isfinite(rec.motor_out).all()
            model.correct(rec)
            model.correct_impact(rec, hit=False, miss=True, impact_error=2.0)
            info = env.step(model.select_action(rec.motor_out))
        assert float(model.l_motor.bias.abs().max().item()) == 0.0

        ckpt = tmp_path / f"pong_{cond_mode}.pt"
        model.save(ckpt)
        loaded = DirectFeedbackV1CerebellarPong.load(ckpt)
        assert loaded.lock_inhibitory_bias is True
        assert loaded.conductance_mode == cond_mode
        assert loaded.reversal_scale == 2.0
        assert float(loaded.l_motor.bias.abs().max().item()) == 0.0
