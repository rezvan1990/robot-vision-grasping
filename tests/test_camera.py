import numpy as np

from vggrasp.camera import OVERHEAD, matrices_for, perturb_along_rays, project, unproject


def test_principal_point_is_the_look_target():
    view, proj = matrices_for(OVERHEAD, 160, 120)
    uv = project(np.array([[0.52, 0.0, 0.40]]), view, proj, 160, 120)
    assert abs(uv[0, 0] - 79.5) < 1.5
    assert abs(uv[0, 1] - 59.5) < 1.5


def test_unproject_project_roundtrip():
    view, proj = matrices_for(OVERHEAD, 80, 60)
    depth = np.full((60, 80), 0.72)
    points = unproject(depth, view, proj)
    uv = project(points.reshape(-1, 3), view, proj, 80, 60).reshape(60, 80, 2)
    ys, xs = np.mgrid[0:60, 0:80]
    assert np.allclose(uv[..., 0], xs, atol=1e-4)
    assert np.allclose(uv[..., 1], ys, atol=1e-4)


def test_zero_noise_does_not_move_points():
    points = np.zeros((4, 4, 3))
    points[..., 2] = 1.0
    valid = np.ones((4, 4), dtype=bool)
    out = perturb_along_rays(points, valid, [0, 0, 0], 0.0, np.random.default_rng(0))
    assert out is points
