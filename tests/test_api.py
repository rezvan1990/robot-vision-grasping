import io
import sys

import numpy as np
from fastapi.testclient import TestClient

from vggrasp.camera import OVERHEAD, matrices_for, unproject


def _synthetic_depth(width=80, height=60):
    view, proj = matrices_for(OVERHEAD, width, height)
    near = unproject(np.full((height, width), 0.45), view, proj)
    far = unproject(np.full((height, width), 0.80), view, proj)
    direction = far - near
    table = near + ((0.40 - near[..., 2]) / direction[..., 2])[..., None] * direction
    box = (
        (table[..., 0] > 0.50)
        & (table[..., 0] < 0.56)
        & (table[..., 1] > -0.01)
        & (table[..., 1] < 0.05)
    )
    raised = near + ((0.48 - near[..., 2]) / direction[..., 2])[..., None] * direction
    world = np.where(box[..., None], raised, table)
    hom = np.concatenate([world, np.ones((*world.shape[:2], 1))], axis=-1)
    clip = hom @ (proj @ view).T
    depth = (clip[..., 2] / clip[..., 3] + 1.0) / 2.0
    return depth.astype(np.float32)


def test_import_does_not_load_pybullet():
    assert "pybullet" not in sys.modules
    import vggrasp.api  # noqa: F401

    assert "pybullet" not in sys.modules


def test_health_and_predict_and_savings():
    from vggrasp.api import app

    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    depth = _synthetic_depth()
    buffer = io.BytesIO()
    np.save(buffer, depth)
    response = client.post(
        "/predict",
        files={"depth": ("depth.npy", buffer.getvalue(), "application/octet-stream")},
        data={"method": "antipodal", "camera": "overhead"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["n_segments"] >= 1
    assert body["grasp"] is not None
    assert abs(body["grasp"]["position_m"][0] - 0.53) < 0.04
    assert abs(body["grasp"]["position_m"][1] - 0.02) < 0.04
    assert body["overlay_png_base64"]
    missing = client.get("/savings")
    assert missing.status_code == 400
    savings = client.get(
        "/savings",
        params={
            "success_rate": 0.5,
            "seconds_per_pick": 0.2,
            "picks_per_shift": 10,
            "shifts_per_year": 10,
            "wage_per_hour": 20,
            "seconds_to_recover": 10,
        },
    )
    assert savings.status_code == 200
    assert savings.json()["not_a_measurement"] is True
