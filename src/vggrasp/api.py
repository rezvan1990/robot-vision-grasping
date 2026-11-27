"""FastAPI service: a depth buffer in, a grasp pose and an overlay out.

The service does not start the simulator. ``/predict`` runs the same
segmentation and grasp scores the benchmark uses.
"""

from __future__ import annotations

import io
import json

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from vggrasp import __version__
from vggrasp.camera import CAMERAS, matrices_for, unproject
from vggrasp.config import repo_root
from vggrasp.cost import estimate_cost
from vggrasp.grasp import build_candidates, select_grasp
from vggrasp.overlay import colorize_depth, overlay_rgb, png_base64
from vggrasp.quality import load_net
from vggrasp.segment import segment_points

app = FastAPI(title="Vision-guided grasp", version=__version__)

_NET = None
_NET_INFO = None


def _weights_path():
    return repo_root() / "checkpoints" / "quality_net.json"


def _load_net():
    global _NET, _NET_INFO
    path = _weights_path()
    if not path.exists():
        _NET = None
        _NET_INFO = None
        return None
    _NET, _NET_INFO = load_net(path)
    return _NET


def _summary() -> dict | None:
    path = repo_root() / "results" / "summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _measured_cell(summary: dict) -> dict | None:
    """Antipodal, 3 objects, overhead, no noise. None if that cell was not run."""
    for cell in summary.get("cells", []):
        if (
            cell["method"] == "antipodal"
            and cell["clutter"] == 3
            and cell["camera"] == "overhead"
            and float(cell["noise_m"]) == 0.0
            and cell["trials"]
        ):
            return cell
    return None


@app.get("/health")
def health() -> dict:
    weights = _weights_path().exists()
    return {
        "status": "ok",
        "service": "vggrasp",
        "version": __version__,
        "learned_weights": weights,
        "cameras": sorted(CAMERAS),
    }


class PredictError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def predict_arrays(buffer: np.ndarray, rgb: np.ndarray | None, method: str, camera: str) -> dict:
    """Grasp from a depth buffer. ``rgb`` is HxWx3 or None."""
    if camera not in CAMERAS:
        raise PredictError(400, f"camera must be one of {sorted(CAMERAS)}")
    if method not in {"centroid", "antipodal", "learned"}:
        raise PredictError(400, "method must be centroid, antipodal, or learned")
    net = None
    if method == "learned":
        net = _NET if _NET is not None else _load_net()
        if net is None:
            raise PredictError(503, "checkpoints/quality_net.json is not in the repo")
    buffer = np.asarray(buffer, dtype=np.float64)
    if buffer.ndim != 2:
        raise PredictError(400, "depth must be a 2D array")
    height, width = buffer.shape
    spec = CAMERAS[camera]
    view, proj = matrices_for(spec, width, height)
    points = unproject(buffer, view, proj)
    segmentation = segment_points(points, buffer)
    candidates = build_candidates(segmentation, points)
    grasp = select_grasp(method, segmentation, candidates, net)
    if rgb is None:
        image_rgb = colorize_depth(buffer)
    else:
        image_rgb = np.asarray(rgb)
        if image_rgb.shape[:2] != buffer.shape:
            raise PredictError(400, "rgb and depth shapes differ")
    overlay = overlay_rgb(image_rgb, segmentation.labels, grasp, view, proj)
    return {
        "method": method,
        "camera": camera,
        "table_z_m": segmentation.table_z,
        "table_z_source": segmentation.table_z_source,
        "n_segments": len(segmentation.clusters),
        "grasp": None if grasp is None else grasp.as_dict(),
        "overlay_png_base64": png_base64(overlay),
    }


@app.post("/predict")
async def predict(
    depth: UploadFile = File(...),
    rgb: UploadFile | None = File(default=None),
    method: str = Form("antipodal"),
    camera: str = Form("overhead"),
) -> dict:
    try:
        buffer = _read_depth(await depth.read(), depth.filename or "")
    except (ValueError, OSError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=f"could not read depth: {exc}") from exc
    image = None if rgb is None else _open_rgb(await rgb.read())
    try:
        return predict_arrays(buffer, image, method, camera)
    except PredictError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail) from exc


def _open_rgb(raw: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))


def _read_depth(raw: bytes, filename: str) -> np.ndarray:
    if filename.endswith(".npz"):
        with np.load(io.BytesIO(raw)) as data:
            if "depth" not in data:
                raise ValueError("npz has no 'depth' array")
            array = np.asarray(data["depth"], dtype=np.float64)
    else:
        array = np.asarray(np.load(io.BytesIO(raw)), dtype=np.float64)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    return array


@app.get("/savings")
def savings(
    success_rate: float | None = None,
    seconds_per_pick: float | None = None,
    picks_per_shift: float = 200,
    shifts_per_year: float = 250,
    wage_per_hour: float = 25,
    seconds_to_recover: float = 30,
    use_measured: bool = False,
) -> dict:
    """Project hours and labor. The result is not a measurement.

    Economic arguments default to example values. A success rate is never
    invented: pass ``success_rate``, or set ``use_measured`` to read the
    antipodal 3-object cell from ``results/summary.json``.
    """
    source = "request"
    summary = _summary()
    measured = _measured_cell(summary) if summary else None
    if success_rate is None or seconds_per_pick is None:
        if not use_measured:
            raise HTTPException(
                status_code=400,
                detail="pass success_rate and seconds_per_pick, or use_measured=true with results/summary.json",
            )
        if measured is None:
            raise HTTPException(
                status_code=400,
                detail="results/summary.json has no antipodal clutter-3 overhead cell",
            )
        if success_rate is None:
            success_rate = measured["rate"]
            source = "results/summary.json antipodal clutter 3 overhead noise 0"
        if seconds_per_pick is None:
            seconds_per_pick = measured["mean_seconds"]
            source = "results/summary.json antipodal clutter 3 overhead noise 0"
    try:
        estimate = estimate_cost(
            success_rate=success_rate,
            seconds_per_pick=seconds_per_pick,
            picks_per_shift=picks_per_shift,
            shifts_per_year=shifts_per_year,
            wage_per_hour=wage_per_hour,
            seconds_to_recover=seconds_to_recover,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    estimate["success_rate_source"] = source
    estimate["economic_inputs"] = "examples_unless_overridden"
    return estimate
