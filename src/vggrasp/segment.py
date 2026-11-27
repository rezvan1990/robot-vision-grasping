"""Table plane and connected components from an organized point cloud."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vggrasp.config import (
    MIN_COMPONENT_PIXELS,
    OBJECT_MAX_HEIGHT_M,
    OBJECT_MIN_HEIGHT_M,
    TABLE_Z_FALLBACK_RANGE,
    TABLE_Z_PRIOR_M,
    WORKSPACE_X,
    WORKSPACE_Y,
)


@dataclass
class Cluster:
    points: np.ndarray  # (N, 3) world
    pixels: np.ndarray  # (N, 2) int, (u, v) = (x, y)
    label: int

    @property
    def top_z(self) -> float:
        return float(self.points[:, 2].max())

    @property
    def median_xy(self) -> np.ndarray:
        return np.median(self.points[:, :2], axis=0)


@dataclass
class Segmentation:
    table_z: float
    table_z_source: str
    labels: np.ndarray  # (H, W) int, 0 is background
    clusters: list[Cluster]
    valid: np.ndarray


def _workspace(points: np.ndarray, valid: np.ndarray) -> np.ndarray:
    x = points[..., 0]
    y = points[..., 1]
    return (
        valid
        & (x >= WORKSPACE_X[0])
        & (x <= WORKSPACE_X[1])
        & (y >= WORKSPACE_Y[0])
        & (y <= WORKSPACE_Y[1])
    )


def estimate_table_z(points: np.ndarray, valid: np.ndarray) -> tuple[float, str]:
    """Mode of z inside the workspace. The table is the largest surface there."""
    region = _workspace(points, valid)
    z = points[..., 2][region]
    z = z[np.isfinite(z)]
    if z.size < 40:
        return TABLE_Z_PRIOR_M, "prior"
    lo, hi = 0.15, 0.70
    z = z[(z > lo) & (z < hi)]
    if z.size < 40:
        return TABLE_Z_PRIOR_M, "prior"
    bins = np.arange(lo, hi + 0.005, 0.005)
    hist, edges = np.histogram(z, bins=bins)
    peak = int(np.argmax(hist))
    estimate = float(0.5 * (edges[peak] + edges[peak + 1]))
    if not (TABLE_Z_FALLBACK_RANGE[0] <= estimate <= TABLE_Z_FALLBACK_RANGE[1]):
        return TABLE_Z_PRIOR_M, "prior"
    return estimate, "mode"


def label_components(mask: np.ndarray) -> np.ndarray:
    """4-connected components. Labels are positive ints; background is 0."""
    height, width = mask.shape
    labels = np.zeros((height, width), dtype=np.int32)
    parent = [0]

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    n = 0
    for y in range(height):
        row = mask[y]
        for x in range(width):
            if not row[x]:
                continue
            left = int(labels[y, x - 1]) if x else 0
            up = int(labels[y - 1, x]) if y else 0
            if left and up:
                labels[y, x] = left
                a, b = find(left), find(up)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            elif left or up:
                labels[y, x] = left or up
            else:
                n += 1
                parent.append(n)
                labels[y, x] = n
    if n == 0:
        return labels
    remap = np.zeros(n + 1, dtype=np.int32)
    next_id = 1
    for y in range(height):
        for x in range(width):
            lab = int(labels[y, x])
            if lab == 0:
                continue
            root = find(lab)
            if remap[root] == 0:
                remap[root] = next_id
                next_id += 1
            labels[y, x] = remap[root]
    return labels


def segment_points(
    points: np.ndarray,
    depth_buffer: np.ndarray,
) -> Segmentation:
    """Cluster pixels that stand above the table inside the workspace."""
    finite = np.isfinite(points).all(axis=-1)
    valid = finite & (np.asarray(depth_buffer) < 0.999)
    table_z, source = estimate_table_z(points, valid)
    height = points[..., 2] - table_z
    region = _workspace(points, valid)
    objects = (
        region
        & (height > OBJECT_MIN_HEIGHT_M)
        & (height < OBJECT_MAX_HEIGHT_M)
    )
    labels = label_components(objects)
    clusters: list[Cluster] = []
    n = int(labels.max()) if labels.size else 0
    for lab in range(1, n + 1):
        ys, xs = np.nonzero(labels == lab)
        if ys.size < MIN_COMPONENT_PIXELS:
            labels[ys, xs] = 0
            continue
        clusters.append(
            Cluster(
                points=points[ys, xs],
                pixels=np.column_stack([xs, ys]).astype(np.int32),
                label=lab,
            )
        )
    clusters.sort(key=lambda c: c.top_z, reverse=True)
    return Segmentation(
        table_z=table_z,
        table_z_source=source,
        labels=labels,
        clusters=clusters,
        valid=valid,
    )
