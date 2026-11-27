import numpy as np

from vggrasp.geometry import (
    down_rotation,
    jaw_axis,
    matrix_to_quaternion_xyzw,
    quaternion_to_matrix,
)


def test_down_frame_is_orthonormal_and_points_down():
    for phi in (0.0, 0.4, 1.2, np.pi / 2):
        rotation = down_rotation(phi)
        assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8)
        assert np.allclose(rotation[:, 2], [0.0, 0.0, -1.0])
        assert np.allclose(-rotation[:, 1], jaw_axis(phi))


def test_quaternion_roundtrip():
    rotation = down_rotation(0.7)
    recovered = quaternion_to_matrix(matrix_to_quaternion_xyzw(rotation))
    assert np.allclose(recovered, rotation, atol=1e-8)
