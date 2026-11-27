"""Top-down grasp frames and rigid-transform helpers. NumPy only."""

from __future__ import annotations

import numpy as np


def jaw_axis(phi: float) -> np.ndarray:
    """Unit vector in the xy plane along which the fingers close."""
    return np.array([np.cos(phi), np.sin(phi), 0.0], dtype=np.float64)


def down_rotation(phi: float) -> np.ndarray:
    """Rotation whose columns are the gripper axes in the world.

    Local +Z points straight down (the approach). Local -Y is the jaw axis,
    which is how the Panda hand is built: the fingers sit on ±Y of the
    grasp frame when that frame's Y points along world -Y.
    """
    approach = np.array([0.0, 0.0, -1.0])
    jaw = jaw_axis(phi)
    y_axis = -jaw
    x_axis = np.cross(y_axis, approach)
    # y and approach are orthonormal, so x is already unit length.
    return np.column_stack([x_axis, y_axis, approach])


def matrix_to_quaternion_xyzw(rotation: np.ndarray) -> np.ndarray:
    """Shepperd's method. Returns xyzw, the order PyBullet uses."""
    m = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    quat = np.array([x, y, z, w], dtype=np.float64)
    return quat / np.linalg.norm(quat)


def quaternion_to_matrix(xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = (float(v) for v in xyzw)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def down_quaternion(phi: float) -> np.ndarray:
    return matrix_to_quaternion_xyzw(down_rotation(phi))
