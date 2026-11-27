"""PIL overlays of a segmentation and a top-down grasp. No Matplotlib."""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image, ImageDraw

from vggrasp.camera import project
from vggrasp.geometry import jaw_axis

# Distinct, colorblind-friendlier tints. Index 0 is unused (background).
TINTS = np.array(
    [
        [180, 40, 40],
        [30, 110, 180],
        [40, 140, 70],
        [200, 120, 20],
        [120, 60, 160],
        [20, 140, 150],
    ],
    dtype=np.float64,
)


def colorize_depth(depth_buffer: np.ndarray) -> np.ndarray:
    """Nearer pixels are light, the far plane is dark blue. Shape ``(H, W, 3)``."""
    depth = np.asarray(depth_buffer, dtype=np.float64)
    valid = depth < 0.999
    image = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if not np.any(valid):
        return image
    lo, hi = np.percentile(depth[valid], [2, 98])
    span = max(float(hi - lo), 1e-6)
    t = np.clip((depth - lo) / span, 0.0, 1.0)
    image[..., 0] = (40 + 180 * (1.0 - t)).astype(np.uint8)
    image[..., 1] = (60 + 140 * (1.0 - t)).astype(np.uint8)
    image[..., 2] = (120 + 80 * t).astype(np.uint8)
    image[~valid] = 12
    return image


def overlay_rgb(
    rgb: np.ndarray,
    labels: np.ndarray,
    grasp,
    view: np.ndarray,
    proj: np.ndarray,
) -> Image.Image:
    """Tint each component and draw the jaw as a line through the grasp point."""
    base = np.asarray(rgb, dtype=np.float64).copy()
    if base.ndim != 3:
        raise ValueError("rgb must be HxWx3")
    tinted = base.copy()
    for lab in np.unique(labels):
        if lab == 0:
            continue
        color = TINTS[(int(lab) - 1) % len(TINTS)]
        mask = labels == lab
        tinted[mask] = 0.55 * base[mask] + 0.45 * color
    image = Image.fromarray(np.clip(tinted, 0, 255).astype(np.uint8), mode="RGB")
    if grasp is None:
        return image
    height, width = labels.shape
    origin = np.asarray(grasp.position, dtype=np.float64)
    axis = jaw_axis(grasp.jaw_angle) * (0.5 * max(float(grasp.width), 0.02))
    pixels = project(np.vstack([origin - axis, origin + axis]), view, proj, width, height)
    draw = ImageDraw.Draw(image)
    u0, v0 = (float(pixels[0, 0]), float(pixels[0, 1]))
    u1, v1 = (float(pixels[1, 0]), float(pixels[1, 1]))
    draw.line([(u0, v0), (u1, v1)], fill=(255, 255, 0), width=2)
    mid_u, mid_v = (u0 + u1) / 2.0, (v0 + v1) / 2.0
    r = 3
    draw.ellipse([mid_u - r, mid_v - r, mid_u + r, mid_v + r], outline=(255, 255, 0))
    return image


def png_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")
