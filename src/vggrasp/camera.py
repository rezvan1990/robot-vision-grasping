"""Pinhole cameras that match PyBullet's OpenGL matrices.

``look_at`` and ``perspective`` agree with ``computeViewMatrix`` and
``computeProjectionMatrixFOV`` to about 1e-7, so a depth buffer rendered
by PyBullet unprojects with the NumPy matrices and the other way around.
No PyBullet import here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraSpec:
    name: str
    eye: tuple[float, float, float]
    target: tuple[float, float, float]
    up: tuple[float, float, float]
    fov_deg: float
    near: float
    far: float


OVERHEAD = CameraSpec(
    name="overhead",
    eye=(0.52, 0.0, 0.98),
    target=(0.52, 0.0, 0.40),
    up=(0.0, 1.0, 0.0),
    fov_deg=55.0,
    near=0.02,
    far=1.8,
)

ANGLED = CameraSpec(
    name="angled",
    eye=(0.22, -0.38, 0.78),
    target=(0.52, 0.0, 0.42),
    up=(0.0, 0.0, 1.0),
    fov_deg=60.0,
    near=0.02,
    far=2.0,
)

CAMERAS = {OVERHEAD.name: OVERHEAD, ANGLED.name: ANGLED}


def look_at(eye, target, up) -> np.ndarray:
    """OpenGL view matrix. World points are column vectors on the right."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    up = up / np.linalg.norm(up)
    side = np.cross(forward, up)
    side = side / np.linalg.norm(side)
    true_up = np.cross(side, forward)
    rotation = np.eye(4)
    rotation[0, :3] = side
    rotation[1, :3] = true_up
    rotation[2, :3] = -forward
    translation = np.eye(4)
    translation[:3, 3] = -eye
    return rotation @ translation


def perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    """OpenGL perspective. ``fov_deg`` is the vertical field of view."""
    f = 1.0 / np.tan(np.deg2rad(fov_deg) / 2.0)
    matrix = np.zeros((4, 4), dtype=np.float64)
    matrix[0, 0] = f / aspect
    matrix[1, 1] = f
    matrix[2, 2] = (far + near) / (near - far)
    matrix[2, 3] = (2.0 * far * near) / (near - far)
    matrix[3, 2] = -1.0
    return matrix


def matrices_for(spec: CameraSpec, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    view = look_at(spec.eye, spec.target, spec.up)
    proj = perspective(spec.fov_deg, width / float(height), spec.near, spec.far)
    return view, proj


def to_pybullet(matrix: np.ndarray) -> list[float]:
    """Column-major 16-list, which is what PyBullet's camera calls take."""
    return np.asarray(matrix, dtype=np.float64).T.reshape(-1).tolist()


def unproject(
    depth_buffer: np.ndarray,
    view: np.ndarray,
    proj: np.ndarray,
) -> np.ndarray:
    """Depth buffer in ``[0, 1]`` to a world point per pixel. Shape ``(H, W, 3)``.

    Pixels on the far plane are still unprojected; callers mask them with
    ``depth_buffer < 0.999``.
    """
    depth = np.asarray(depth_buffer, dtype=np.float64)
    height, width = depth.shape
    ys, xs = np.mgrid[0:height, 0:width]
    x_ndc = (xs + 0.5) / width * 2.0 - 1.0
    y_ndc = 1.0 - (ys + 0.5) / height * 2.0
    z_ndc = depth * 2.0 - 1.0
    clip = np.stack([x_ndc, y_ndc, z_ndc, np.ones_like(z_ndc)], axis=-1)
    world = clip @ np.linalg.inv(proj @ view).T
    return world[..., :3] / world[..., 3:4]


def project(
    points: np.ndarray,
    view: np.ndarray,
    proj: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """World points ``(N, 3)`` to pixel coordinates ``(N, 2)`` as ``(u, v)``."""
    pts = np.asarray(points, dtype=np.float64)
    hom = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    clip = hom @ (proj @ view).T
    ndc = clip[:, :3] / clip[:, 3:4]
    u = (ndc[:, 0] + 1.0) * 0.5 * width - 0.5
    v = (1.0 - ndc[:, 1]) * 0.5 * height - 0.5
    return np.column_stack([u, v])


def perturb_along_rays(
    points: np.ndarray,
    valid: np.ndarray,
    eye,
    sigma_m: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add isotropic range noise, in meters, along each camera ray.

    ``sigma_m == 0`` returns ``points`` unchanged. Invalid pixels are left alone.
    """
    if sigma_m <= 0.0:
        return points
    out = np.array(points, dtype=np.float64, copy=True)
    eye = np.asarray(eye, dtype=np.float64)
    rays = out - eye
    dist = np.linalg.norm(rays, axis=-1)
    ok = valid & (dist > 1e-6)
    noise = rng.normal(0.0, sigma_m, size=int(ok.sum()))
    new_dist = np.maximum(dist[ok] + noise, 1e-4)
    direction = rays[ok] / dist[ok][..., None]
    out[ok] = eye + direction * new_dist[..., None]
    return out
