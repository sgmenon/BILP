import numpy as np

from experiments.video.physics_embedding import PhysicsEmbeddingSpec
from experiments.video.physion_data import PhysicsSequence


def _sequence() -> PhysicsSequence:
    positions = np.zeros((6, 2, 3), dtype=np.float32)
    positions[:, 0, 0] = np.arange(6)
    positions[:, 1, 1] = -np.arange(6)
    return PhysicsSequence(
        object_ids=np.array([2, 1]),
        positions=positions,
        velocities=np.diff(positions, axis=0, prepend=positions[:1]),
        depths=np.ones((6, 2), dtype=np.float32),
        normals=np.tile(
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            (6, 2, 1),
        ),
        touching=np.zeros((6, 2), dtype=np.bool_),
        target_contacting_zone=np.zeros(6, dtype=np.bool_),
    )


def test_physics_embedding_masks_unavailable_objects_and_future() -> None:
    sequence = _sequence()
    spec = PhysicsEmbeddingSpec.from_sequences(
        [sequence],
        max_objects=3,
        horizons=(2, 4),
    )

    target = spec.target(sequence, 3, contact_outcome=True)

    assert target.values.shape == (spec.output_size,)
    assert target.valid.shape == target.values.shape
    unused = target.valid[2 * spec.object_width : 3 * spec.object_width]
    assert unused[0]
    assert not unused[1:].any()
    first_trajectory = 4 + 12
    assert target.valid[first_trajectory : first_trajectory + 6].all()
    assert not target.valid[first_trajectory + 6 : first_trajectory + 12].any()
    assert target.values[-2:].tolist() == [1.0, 0.0]


def test_physics_embedding_matches_objects_to_unordered_slots() -> None:
    sequence = _sequence()
    spec = PhysicsEmbeddingSpec.from_sequences(
        [sequence],
        max_objects=2,
        horizons=(1,),
    )
    canonical = spec.target(sequence, 1, contact_outcome=False)
    prediction = canonical.values.clone()
    first = prediction[: spec.object_width].clone()
    second = prediction[spec.object_width : 2 * spec.object_width].clone()
    prediction[: spec.object_width] = second
    prediction[spec.object_width : 2 * spec.object_width] = first

    matched = spec.target(
        sequence,
        1,
        contact_outcome=False,
        prediction=prediction,
    )

    assert matched.values[: 2 * spec.object_width].equal(
        prediction[: 2 * spec.object_width]
    )


def test_physics_embedding_group_weights_have_finite_budget() -> None:
    spec = PhysicsEmbeddingSpec.from_sequences(
        [_sequence()],
        max_objects=2,
        horizons=(1,),
    )

    weights = spec.group_weights()

    for indices in spec.group_indices().values():
        assert abs(float(weights[indices].sum()) - 1.0) < 1e-6
