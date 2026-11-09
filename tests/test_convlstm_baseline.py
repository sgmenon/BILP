import torch

from experiments.moving_dot.convlstm_baseline import (
    MultiDotConvLSTM,
    parameter_count,
    parameter_matched_model,
    train,
)
from experiments.moving_dot.multi_dot_data import MultiDotEmbeddingSpec


def test_convlstm_outputs_embedding_and_recurrent_state() -> None:
    model = MultiDotConvLSTM(hidden_channels=4, embedding_size=17)
    frames = torch.zeros(2, 1, 16, 16)

    embedding, state = model.forward_step(frames, None)

    assert embedding.shape == (2, 17)
    assert state[0].shape == (2, 4, 16, 16)
    assert state[1].shape == (2, 4, 16, 16)


def test_parameter_matching_selects_nearest_channel_count() -> None:
    model = parameter_matched_model(
        target_parameters=25_000,
        embedding_size=17,
    )
    lower = MultiDotConvLSTM(
        hidden_channels=model.hidden_channels - 1,
        embedding_size=17,
    )
    upper = MultiDotConvLSTM(
        hidden_channels=model.hidden_channels + 1,
        embedding_size=17,
    )

    difference = abs(parameter_count(model) - 25_000)
    assert difference <= abs(parameter_count(lower) - 25_000)
    assert difference <= abs(parameter_count(upper) - 25_000)


def test_convlstm_training_updates_parameters() -> None:
    torch.manual_seed(3)
    spec = MultiDotEmbeddingSpec(max_dots=2, maximum_speed=1, grid_size=8)
    model = MultiDotConvLSTM(hidden_channels=2, embedding_size=spec.output_size)
    before = [parameter.detach().clone() for parameter in model.parameters()]

    completed = train(
        model,
        spec,
        observations=4,
        batch_size=1,
        frame_count=6,
        grid_size=8,
        minimum_dots=2,
        learning_rate=1e-3,
        seed=3,
        device=torch.device("cpu"),
        progress_interval=0,
    )

    assert completed == 4
    assert any(
        not torch.equal(previous, current)
        for previous, current in zip(before, model.parameters())
    )
