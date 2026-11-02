import torch

from experiments.common.temporal import TemporalDifferenceLayer


def test_temporal_difference_is_one_minus_unit_delay() -> None:
    previous = torch.tensor([1.0, 2.0])
    current = torch.tensor([3.0, 1.0])

    output = TemporalDifferenceLayer.forward(current, previous)

    assert torch.equal(output, torch.tensor([2.0, 0.0, 0.0, 1.0]))


def test_temporal_difference_inverse_recovers_current_signal() -> None:
    previous = torch.tensor([1.0, 2.0])
    current = torch.tensor([3.0, 1.0])
    output = TemporalDifferenceLayer.forward(current, previous, gain=2.0)

    recovered = TemporalDifferenceLayer.inverse(output, previous, gain=2.0)

    assert torch.equal(recovered, current)
