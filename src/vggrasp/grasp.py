"""Top-down grasp candidates from a segmented point cloud.

Two scores share one candidate list:

* ``antipodal`` measures jaw opening, contact on both sides, and collisions.
* ``learned`` asks a small conv net for a quality, trained elsewhere.

``centroid`` does not search angles. It puts a fixed jaw on the tallest cluster.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vggrasp.config import (
    GRASP_ABOVE_TABLE_M,
    GRASP_BELOW_TOP_M,
    GRIPPER_FIT_WIDTH_M,
    GRIPPER_MAX_WIDTH_M,
    GRIPPER_MIN_WIDTH_M,
    N_JAW_ANGLES,
)
from vggrasp.geometry import jaw_axis
from vggrasp.segment import Cluster, Segmentation


@dataclass
class Candidate:
    position: np.ndarray  # (3,) world, fingertip target
    jaw_angle: float
    width: float
    pixel_uv: tuple[int, int]
    cluster_label: int
    points: np.ndarray
    crop: np.ndarray  # (16, 16) jaw-aligned height thumbnail


@dataclass
class Grasp:
    position: list[float]
    jaw_angle: float
    width: float
    quality: float
    pixel_uv: list[int]
    cluster_label: int
    method: str
    quaternion_xyzw: list[float]

    def as_dict(self) -> dict:
        return {
            "position_m": [round(float(v), 5) for v in self.position],
            "quaternion_xyzw": [round(float(v), 6) for v in self.quaternion_xyzw],
            "jaw_angle_rad": round(float(self.jaw_angle), 5),
            "width_m": round(float(self.width), 5),
            "quality": round(float(self.quality), 5),
            "pixel_uv": [int(self.pixel_uv[0]), int(self.pixel_uv[1])],
            "cluster_label": int(self.cluster_label),
            "method": self.method,
        }


def grasp_height(top_z: float, table_z: float) -> float:
    return max(table_z + GRASP_ABOVE_TABLE_M, top_z - GRASP_BELOW_TOP_M)


def _width_along(points: np.ndarray, center_xy: np.ndarray, phi: float) -> float:
    axis = jaw_axis(phi)[:2]
    proj = (points[:, :2] - center_xy) @ axis
    if proj.size < 4:
        return float(proj.max() - proj.min()) if proj.size else 0.0
    return float(np.percentile(proj, 95) - np.percentile(proj, 5))


def jaw_aligned_crop(
    points: np.ndarray,
    center_xy: np.ndarray,
    phi: float,
    table_z: float,
    size_m: float = 0.08,
    bins: int = 16,
) -> np.ndarray:
    """Max height in a window rotated so the jaw closes along +x.

    Empty bins stay 0, which is the table. Heights are divided by 8 cm.
    """
    if len(points) == 0:
        return np.zeros((bins, bins), dtype=np.float64)
    rel = points[:, :2] - center_xy
    c = np.cos(-phi)
    s = np.sin(-phi)
    # Row-vector form of R(-phi). Jaw axis (cos phi, sin phi) lands on +x.
    rotation_t = np.array([[c, -s], [s, c]], dtype=np.float64)
    local = rel @ rotation_t
    half = size_m / 2.0
    keep = (np.abs(local[:, 0]) < half) & (np.abs(local[:, 1]) < half)
    grid = np.zeros((bins, bins), dtype=np.float64)
    if not np.any(keep):
        return grid
    local = local[keep]
    height = np.clip((points[keep, 2] - table_z) / 0.08, 0.0, 1.5)
    ix = np.clip(((local[:, 0] + half) / size_m * bins).astype(np.int32), 0, bins - 1)
    iy = np.clip(((local[:, 1] + half) / size_m * bins).astype(np.int32), 0, bins - 1)
    for x, y, h in zip(ix, iy, height, strict=False):
        if h > grid[y, x]:
            grid[y, x] = h
    return grid


def _pixel_of(cluster: Cluster, xy: np.ndarray) -> tuple[int, int]:
    d = np.linalg.norm(cluster.points[:, :2] - xy, axis=1)
    i = int(np.argmin(d))
    u, v = cluster.pixels[i]
    return int(u), int(v)


def build_candidates(seg: Segmentation, cloud: np.ndarray) -> list[Candidate]:
    """Eight jaw angles on the median of every cluster. Shared by both scores."""
    del cloud  # the crop is taken from the cluster, not the whole cloud
    found: list[Candidate] = []
    for cluster in seg.clusters:
        center = cluster.median_xy
        z = grasp_height(cluster.top_z, seg.table_z)
        position_xy = np.array([center[0], center[1]], dtype=np.float64)
        pixel = _pixel_of(cluster, position_xy)
        for k in range(N_JAW_ANGLES):
            phi = k * np.pi / N_JAW_ANGLES
            width = _width_along(cluster.points, position_xy, phi)
            crop = jaw_aligned_crop(cluster.points, position_xy, phi, seg.table_z)
            found.append(
                Candidate(
                    position=np.array([center[0], center[1], z], dtype=np.float64),
                    jaw_angle=float(phi),
                    width=float(width),
                    pixel_uv=pixel,
                    cluster_label=cluster.label,
                    points=cluster.points,
                    crop=crop,
                )
            )
    return found


def antipodal_score(candidate: Candidate, seg: Segmentation) -> float:
    """Higher is better. A jaw that cannot close around the object scores -1.

    Contact: both ends of the jaw axis must actually contain points, so a
    jaw aimed at a corner of an L is worse than a jaw across a flat side.
    Other clusters inside the finger rectangle are a collision penalty.
    """
    width = candidate.width
    if width < GRIPPER_MIN_WIDTH_M or width > GRIPPER_FIT_WIDTH_M:
        return -1.0
    axis = jaw_axis(candidate.jaw_angle)[:2]
    center = candidate.position[:2]
    proj = (candidate.points[:, :2] - center) @ axis
    lo = np.percentile(proj, 5)
    hi = np.percentile(proj, 95)
    band = 0.006
    left = float(np.mean(proj <= lo + band))
    right = float(np.mean(proj >= hi - band))
    support = min(left, right)
    if support < 0.02:
        return -1.0
    # Finger rectangle: along the jaw, a bit wider than the object; along the
    # fingers, about the length of the pad.
    tangent = np.array([-axis[1], axis[0]])
    collisions = 0.0
    for other in seg.clusters:
        if other.label == candidate.cluster_label:
            continue
        rel = other.points[:, :2] - center
        along = rel @ axis
        across = rel @ tangent
        inside = (
            (np.abs(along) < width / 2.0 + 0.012)
            & (np.abs(across) < 0.025)
        )
        collisions += float(np.mean(inside))
    height = candidate.position[2] - seg.table_z
    return float(4.0 * support + 3.0 * height - 8.0 * collisions - 2.0 * max(0.0, width - 0.04))


def choose_antipodal(candidates: list[Candidate], seg: Segmentation) -> tuple[Candidate, float] | None:
    if not candidates:
        return None
    scored = [(antipodal_score(c, seg), c) for c in candidates]
    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best = scored[0]
    if best_score < 0.0:
        # Every jaw is illegal (too wide, or no contact). Still attempt the
        # opening closest to 4 cm so the trial is a real miss, not a skip.
        best = min(candidates, key=lambda c: abs(c.width - 0.04))
        best_score = antipodal_score(best, seg)
    return best, float(best_score)


def choose_centroid(seg: Segmentation) -> Candidate | None:
    """Tallest cluster, jaw fixed along world +Y, no width test."""
    if not seg.clusters:
        return None
    cluster = seg.clusters[0]
    center = cluster.median_xy
    phi = float(np.pi / 2.0)
    xy = np.array([center[0], center[1]], dtype=np.float64)
    width = _width_along(cluster.points, xy, phi)
    # The baseline closes to a fixed opening. The measured width is recorded
    # so a later failure can be traced to an object that does not fit.
    return Candidate(
        position=np.array(
            [center[0], center[1], grasp_height(cluster.top_z, seg.table_z)],
            dtype=np.float64,
        ),
        jaw_angle=phi,
        width=float(width if width > 0 else 0.06),
        pixel_uv=_pixel_of(cluster, xy),
        cluster_label=cluster.label,
        points=cluster.points,
        crop=jaw_aligned_crop(cluster.points, xy, phi, seg.table_z),
    )


def crop_batch(candidates: list[Candidate]) -> np.ndarray:
    if not candidates:
        return np.zeros((0, 1, 16, 16), dtype=np.float64)
    return np.stack([c.crop for c in candidates], axis=0)[:, None, :, :]


def choose_learned(candidates: list[Candidate], net) -> tuple[Candidate, float] | None:
    """Highest predicted probability. The net sees only the jaw-aligned crop."""
    if not candidates:
        return None
    from vggrasp.quality import QualityNet

    if not isinstance(net, QualityNet):
        raise TypeError("learned selection needs a QualityNet")
    probabilities = net.predict_proba(crop_batch(candidates))
    index = int(np.argmax(probabilities))
    return candidates[index], float(probabilities[index])


def select_grasp(method: str, seg: Segmentation, candidates: list[Candidate], net=None) -> Grasp | None:
    if method == "centroid":
        candidate = choose_centroid(seg)
        if candidate is None:
            return None
        quality = float(candidate.position[2] - seg.table_z)
        return grasp_from_candidate(candidate, quality, method)
    if method == "antipodal":
        picked = choose_antipodal(candidates, seg)
        if picked is None:
            return None
        candidate, score = picked
        return grasp_from_candidate(candidate, score, method)
    if method == "learned":
        picked = choose_learned(candidates, net)
        if picked is None:
            return None
        candidate, probability = picked
        return grasp_from_candidate(candidate, probability, method)
    raise ValueError(f"unknown method {method}")


def grasp_from_candidate(candidate: Candidate, quality: float, method: str) -> Grasp:
    from vggrasp.geometry import down_quaternion

    quat = down_quaternion(candidate.jaw_angle)
    width = float(np.clip(candidate.width, 0.0, GRIPPER_MAX_WIDTH_M))
    return Grasp(
        position=[float(v) for v in candidate.position],
        jaw_angle=float(candidate.jaw_angle),
        width=width,
        quality=float(quality),
        pixel_uv=[int(candidate.pixel_uv[0]), int(candidate.pixel_uv[1])],
        cluster_label=int(candidate.cluster_label),
        method=method,
        quaternion_xyzw=[float(v) for v in quat],
    )
